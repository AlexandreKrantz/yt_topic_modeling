import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation
import os
import re
import config # Import config

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print(f"Loading data from {config.INPUT_FILE}...")
    try:
        df = pd.read_parquet(config.INPUT_FILE)
    except FileNotFoundError:
        print(f"Error: Could not find input file.")
        return
    
    # Locate transcript col
    possible_cols = [c for c in df.columns if 'transcript' in c.lower() or 'text' in c.lower()]
    transcript_col = possible_cols[0] if possible_cols else 'transcript'
    
    print("Preprocessing...")
    df['processed_text'] = df[transcript_col].apply(preprocess_text)
    
    print("Vectorizing...")
    # Combine default 'english' stop words with custom ones from config
    all_stop_words = list(ENGLISH_STOP_WORDS) + config.CUSTOM_STOP_WORDS
    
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
    
    # Grid Search Loop
    results = []
    # Use range from config
    k_range = range(config.OPTIMAL_K_RANGE[0], config.OPTIMAL_K_RANGE[1])
    
    print(f"Testing K from {k_range[0]} to {k_range[-1]}...")
    
    for k in k_range:
        print(f"  Training LDA with K={k}...")
        lda = LatentDirichletAllocation(n_components=k, max_iter=10, learning_method='online', random_state=42, n_jobs=-1)
        lda.fit(dtm)
        
        score = lda.score(dtm)
        perplexity = lda.perplexity(dtm)
        
        print(f"    Log Likelihood: {score:.2f}")
        print(f"    Perplexity: {perplexity:.2f}")
        
        results.append({'k': k, 'log_likelihood': score, 'perplexity': perplexity})

    # Save
    pd.DataFrame(results).to_csv(config.OPTIMIZATION_FILE, index=False)
    print(f"Optimization complete. Results saved to {config.OPTIMIZATION_FILE}")

if __name__ == "__main__":
    main()
