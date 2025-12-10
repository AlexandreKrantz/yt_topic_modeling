import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np
import os
import re
import config # Import our new config file

try:
    import pyLDAvis
    import pyLDAvis.sklearn
    VIS_AVAILABLE = True
except ImportError:
    VIS_AVAILABLE = False
    print("Warning: pyLDAvis not installed. Visualization will be skipped.")

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    # Simple cleaning: lowercase, remove non-alphanumeric (keep spaces)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print(f"Loading data from {config.INPUT_FILE}...")
    try:
        df = pd.read_parquet(config.INPUT_FILE)
    except FileNotFoundError:
        print(f"Error: Could not find input file at {config.INPUT_FILE}")
        return
    
    # Check if 'transcript' column exists, if not try to find it
    if 'transcript' not in df.columns:
        print(f"Columns found: {df.columns}")
        # fallback for common names
        possible_cols = [c for c in df.columns if 'transcript' in c.lower() or 'text' in c.lower()]
        if possible_cols:
            transcript_col = possible_cols[0]
            print(f"Using column '{transcript_col}' as transcript.")
        else:
            raise ValueError("Could not find transcript column.")
    else:
        transcript_col = 'transcript'

    print("Preprocessing text...")
    df['processed_text'] = df[transcript_col].apply(preprocess_text)

    print("Vectorizing text...")
    # Combine default 'english' stop words with custom ones from config
    all_stop_words = list(ENGLISH_STOP_WORDS) + config.CUSTOM_STOP_WORDS

    # Select Vectorizer based on config
    if config.USE_TFIDF:
        print("Using TfidfVectorizer...")
        tf_vectorizer = TfidfVectorizer(
            max_df=config.MAX_DF, 
            min_df=config.MIN_DF, 
            stop_words=all_stop_words
        )
    else:
        print("Using CountVectorizer...")
        tf_vectorizer = CountVectorizer(
            max_df=config.MAX_DF, 
            min_df=config.MIN_DF, 
            stop_words=all_stop_words
        )
        
    dtm = tf_vectorizer.fit_transform(df['processed_text'])
    
    print(f"Running LDA with {config.N_TOPICS} topics...")
    lda_model = LatentDirichletAllocation(
        n_components=config.N_TOPICS, 
        max_iter=10, 
        learning_method='online', 
        random_state=42, 
        n_jobs=-1
    )
    lda_output = lda_model.fit_transform(dtm)

    # Prepare results dataframe (save later after adding labels)
    # Add dominant topic
    df['dominant_topic'] = np.argmax(lda_output, axis=1)
    
    # Add topic probabilities
    topic_cols = [f'topic_{i}_prob' for i in range(config.N_TOPICS)]
    topic_df = pd.DataFrame(lda_output, columns=topic_cols, index=df.index)
    result_df = pd.concat([df, topic_df], axis=1)

    # 2. Prepare Topic Summary
    print("Extracting topic words...")
    feature_names = tf_vectorizer.get_feature_names_out()
    topic_summaries = []
    topic_labels = {} # Map topic_id -> "word1_word2_word3"
    
    for topic_idx, topic in enumerate(lda_model.components_):
        top_features_ind = topic.argsort()[:-16:-1] # Top 15 words
        top_features = [feature_names[i] for i in top_features_ind]
        
        # Create label from top 3 words
        label = "_".join(top_features[:3])
        topic_labels[topic_idx] = label
        
        topic_summaries.append({
            'Topic ID': topic_idx,
            'Topic Label': label,
            'Top Words': ", ".join(top_features)
        })
    
    summary_df = pd.DataFrame(topic_summaries)
    print(f"Saving topic summary to {config.TOPICS_FILE}...")
    summary_df.to_parquet(config.TOPICS_FILE)
    
    # Add labels to main result
    result_df['topic_label'] = result_df['dominant_topic'].map(topic_labels)
    print(f"Saving main results to {config.RESULTS_FILE}...")
    result_df.to_parquet(config.RESULTS_FILE)

    # 3. Create Visualization
    if VIS_AVAILABLE:
        print(f"Creating visualization at {config.VIS_FILE}...")
        try:
            panel = pyLDAvis.sklearn.prepare(lda_model, dtm, tf_vectorizer, mds='tsne')
            pyLDAvis.save_html(panel, config.VIS_FILE)
        except Exception as e:
            print(f"Warning: Could not create visualization. Error: {e}")
    else:
        print("Skipping visualization because pyLDAvis is not available.")

    print("Done!")

if __name__ == "__main__":
    main()
