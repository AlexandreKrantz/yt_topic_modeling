import os

# =============================================================================
# PATHS
# =============================================================================
# Get the directory where this config file is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Input Data
INPUT_FILE = os.path.join(BASE_DIR, 'video_transcripts.parquet')

# Output Files
OUTPUT_DIR = BASE_DIR
RESULTS_FILE = os.path.join(OUTPUT_DIR, 'lda_results.parquet')
TOPICS_FILE = os.path.join(OUTPUT_DIR, 'topics_summary.parquet')
VIS_FILE = os.path.join(OUTPUT_DIR, 'lda_visualization.html')
OPTIMIZATION_FILE = os.path.join(OUTPUT_DIR, 'optimization_results.csv')

# =============================================================================
# LDA MODEL SETTINGS
# =============================================================================
# Number of topics to find
N_TOPICS = 3

# Range of K to test in find_optimal_k.py
OPTIMAL_K_RANGE = (2, 16) # Test K from 2 to 15

# =============================================================================
# TEXT PROCESSING SETTINGS (CountVectorizer / TfidfVectorizer)
# =============================================================================

# Use TF-IDF?
# - True: Use TfidfVectorizer (Downweights common words, emphasizes unique ones).
# - False: Use CountVectorizer (Raw counts).
USE_TFIDF = False

# max_df (Float 0.0-1.0 or Int): "Maximum Document Frequency"
# - If 0.95: Ignore words that appear in more than 95% of the videos.
# - Why? Words that appear everywhere (like "the", "video", "subscribe") don't help distinguish topics.
MAX_DF = 0.95

# min_df (Float 0.0-1.0 or Int): "Minimum Document Frequency"
# - If 2: Ignore words that appear in fewer than 2 videos.
# - Why? Unique typos or extremely rare words add noise and increase computation without adding value.
MIN_DF = 2

# Custom Stop Words
# Words to explicitly ignore/filter out from the analysis
CUSTOM_STOP_WORDS = [
    'like', 'think', 'know', 'just', 'thats', 'right', 'uh', 'yeah', 
    'really', 'dont', 'um', 'im', 'going', 'actually', 'theres', 'mean', 
    'quote', 'end', 'story', 'people', 'year', 'years', 'video'
]

