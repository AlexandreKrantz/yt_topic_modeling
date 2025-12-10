import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np
import os

def main():
    # File paths
    input_file = os.path.join(os.path.dirname(__file__), '../1_get_transcripts/video_transcripts.parquet')
    output_file = os.path.join(os.path.dirname(__file__), 'lda_results.parquet')

    print(f"Loading data from {input_file}...")
    try:
        df = pd.read_parquet(input_file)
    except FileNotFoundError:
        print(f"Error: File not found at {input_file}")
        return

    # Check if 'transcript' column exists
    if 'transcript' not in df.columns:
        print("Error: 'transcript' column not found in the input DataFrame.")
        return

    # Handle missing values in transcripts
    print("Preprocessing data...")
    df['transcript'] = df['transcript'].fillna('')
    
    # Filter out empty transcripts if any
    df = df[df['transcript'].str.strip().astype(bool)]
    
    if df.empty:
        print("No valid transcripts found to process.")
        return

    # Vectorization
    print("Vectorizing transcripts...")
    
    # Custom stop words for conversational transcripts
    custom_stop_words = [
        'like', 'know', 'just', 'think', 'people', 'going', 'don', 'really', 
        'say', 'said', 'time', 'way', 'make', 'good', 'want', 'thing', 'things', 
        'right', 'yeah', 'uh', 'um', 'lot', 'got', 'did', 'actually'
    ]
    
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop_words = list(ENGLISH_STOP_WORDS) + custom_stop_words

    # Using CountVectorizer as LDA works on term frequency
    vectorizer = CountVectorizer(max_df=0.95, min_df=2, stop_words=stop_words, max_features=1000)
    dtm = vectorizer.fit_transform(df['transcript'])

    # LDA Model
    n_components = 5
    print(f"Running LDA with {n_components} topics...")
    lda = LatentDirichletAllocation(n_components=n_components, random_state=42)
    lda.fit(dtm)

    # Extract topics
    print("Extracting topics...")
    feature_names = vectorizer.get_feature_names_out()
    
    topic_keywords = []
    for topic_idx, topic in enumerate(lda.components_):
        top_features_ind = topic.argsort()[:-11:-1]
        top_features = [feature_names[i] for i in top_features_ind]
        topic_keywords.append(", ".join(top_features))

    # Assign dominant topic to each document
    topic_results = lda.transform(dtm)
    
    df['dominant_topic'] = topic_results.argmax(axis=1)
    df['topic_score'] = topic_results.max(axis=1)
    
    # Map topic keywords to the dataframe
    df['topic_keywords'] = df['dominant_topic'].apply(lambda x: topic_keywords[x])

    # Select columns for output
    output_columns = ['video_id', 'transcript', 'dominant_topic', 'topic_score', 'topic_keywords']
    # Keep other columns if they exist, but ensure these are present
    final_df = df[output_columns]

    print(f"Saving results to {output_file}...")
    final_df.to_parquet(output_file, index=False)
    print("Done.")

    # Print topics for quick verification
    print("\nIdentified Topics:")
    for i, keywords in enumerate(topic_keywords):
        print(f"Topic {i}: {keywords}")

if __name__ == "__main__":
    main()
