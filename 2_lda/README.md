# LDA Topic Modeling Methodology

This folder contains scripts for performing **Latent Dirichlet Allocation (LDA)** topic modeling on video transcripts. The goal is to discover hidden topics within the transcripts and classify each video into one of these topics.

## Overview of Scripts

- **`config.py`**: Central configuration file for all parameters (paths, model settings, text processing).
- **`find_optimal_k.py`**: A script to help determine the optimal number of topics (K) by testing a range of values.
- **`lda_analysis_v2.py`**: The main script that runs the final LDA model, generates results, and creates visualizations.

## Detailed Methodology

### 1. Data Loading & Preprocessing
**Scripts:** `find_optimal_k.py`, `lda_analysis_v2.py`

The pipeline expects an input file (defined in `config.INPUT_FILE`, default: `video_transcripts.parquet`) containing a `transcript` column.

**Preprocessing Logic:**
1.  **Lowercasing**: All text is converted to lowercase.
2.  **Noise Removal**: Removes non-alphanumeric characters (numbers, punctuation) using Regex (`[^a-zA-Z\s]`), while preserving spaces.
3.  **Whitespace Cleanup**: Multiple whitespace characters are collapsed into a single space.
4.  **Stop Words**: Removes common stop words to focus on meaningful content.
    *   Uses standard **English stop words** from `sklearn`.
    *   Adds **Custom stop words** defined in `config.CUSTOM_STOP_WORDS` (e.g., "like", "video", "subscribe", filler words).

### 2. Text Vectorization
**Scripts:** `find_optimal_k.py`, `lda_analysis_v2.py`

The preprocessed text is converted into a numerical format (Document-Term Matrix). The method is configurable in `config.py`:

*   **CountVectorizer (Default)**: Counts the frequency of each word in each document. Better for standard LDA.
*   **TfidfVectorizer**: Uses Term Frequency-Inverse Document Frequency. (Optional via `config.USE_TFIDF = True`).

**Vocabulary Filtering:**
*   **`MAX_DF` (0.95)**: Ignores words appearing in >95% of documents (too common to be discriminative).
*   **`MIN_DF` (2)**: Ignores words appearing in <2 documents (too rare/noise).

### 3. Finding Optimal Number of Topics (K)
**Script:** `find_optimal_k.py`

Before running the final model, this script runs a Grid Search over a range of K values (defined in `config.OPTIMAL_K_RANGE`, e.g., 2 to 15).

**Metrics Calculated:**
*   **Log Likelihood**: Higher is better. Measures how well the model fits the data.
*   **Perplexity**: Lower is better. Measures how "surprised" the model is by new data.

**Output:** `optimization_results.csv` containing scores for each K. Users should inspect this to choose the best `N_TOPICS` in `config.py`.

### 4. LDA Modeling
**Script:** `lda_analysis_v2.py`

Runs the **Latent Dirichlet Allocation** model using `sklearn.decomposition.LatentDirichletAllocation` with the chosen `N_TOPICS` from `config.py`.

**Parameters:**
*   `learning_method='online'`: Faster for large datasets.
*   `max_iter=10`: Number of training iterations.
*   `random_state=42`: Ensures reproducibility.

### 5. Post-Processing & Output
**Script:** `lda_analysis_v2.py`

After training, the script generates:

1.  **Dominant Topic**: Assigns the topic with the highest probability to each video.
2.  **Topic Labels**: Automatically generates labels by joining the top 3 most frequent words in that topic (e.g., "climate_change_energy").
3.  **Topic Probabilities**: Stores the probability score of each video belonging to each topic.

**Output Files:**
*   **`lda_results.parquet`**: The original data enriched with `dominant_topic`, `topic_label`, and probabilities.
*   **`topics_summary.parquet`**: A summary table showing the top words for each topic.
*   `lda_visualization.html`: An interactive **pyLDAvis** visualization to explore topic separation and meaningfulness.
