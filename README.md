# YouTube Climate Topic Modeling (tm_v1)

This repository contains tools for processing YouTube video transcripts and performing topic modeling using various techniques: LDA, BERTopic, and LLM-based extraction (Gemini).

## Project Structure

The project is organized into sequential steps, each in its own directory:

- `1_get_transcripts/`: Scripts to download audio from YouTube videos and generate transcripts using Google's Gemini API.
- `2_lda/`: Latent Dirichlet Allocation (LDA) topic modeling on the transcripts.
- `3_bertopic/`: BERTopic modeling implementation.
- `4_llm/`: Direct topic extraction using the Gemini LLM.

## Prerequisites

### System Dependencies
- **FFmpeg**: Required for `yt-dlp` to extract audio. Ensure `ffmpeg` is installed and in your system PATH.

### Python Dependencies
Install the required packages using pip:

```bash
pip install pandas yt-dlp google-generativeai scikit-learn bertopic numpy pyarrow
```

*Note: `pyarrow` is required for reading/writing Parquet files.*


## Topic Modeling Methodology

### Latent Dirichlet Allocation (LDA)
We use LDA to discover latent topics in the video transcripts.
- **Input**: Raw text transcripts.
- **Preprocessing**: Removal of stop words (standard English + custom list), tokenization.
- **Output**: A distribution of topics for each video and a distribution of words for each topic.

### Determining the Optimal Number of Topics
To find the "best" number of topics ($K$), we use the **Elbow Method** with **Log-Likelihood**:
1.  **Metric**: Log-Likelihood measures how well the model fits the data. Higher scores are better.
2.  **Process**: We train the model multiple times with different values of $K$ (e.g., 2 to 15).
3.  **Selection**: We plot the Log-Likelihood scores against $K$.
    - **Too Few Topics**: Low score (model is too simple).
    - **Too Many Topics**: High score but diminishing returns (overfitting).
    - **Optimal $K$**: The point where the curve starts to flatten out (the "elbow"). This represents the best balance between model fit and interpretability.

## Setup

### API Key Configuration
This project uses Google's Gemini API for transcript generation and LLM-based topic modeling. You need to configure your API key.

1.  Obtain a Gemini API key from Google AI Studio.
2.  Create a file named `private.py` in the directories where you plan to run scripts (e.g., `1_get_transcripts/` and `4_llm/`).
3.  Add the following line to `private.py`:

    ```python
    GEMINI_API_KEY = "YOUR_ACTUAL_API_KEY_HERE"
    ```

**Important**: Ensure `private.py` is listed in your `.gitignore` to prevent accidentally committing your API key.

## Usage Guide

### Step 1: Video Transcript Extraction
Use this step to build your dataset of transcripts.

1.  Navigate to `1_get_transcripts/`.
2.  Ensure you have a `video_list_enhanced.csv` file with a `video_link` and `video_id` column.
3.  Run the script:
    ```bash
    python get_transcripts.py
    ```
4.  **Output**: `video_transcripts.parquet` (contains original data + `transcript` column).

### Step 2: LDA Topic Modeling
Perform traditional topic modeling using Latent Dirichlet Allocation.

1.  Navigate to `2_lda/`.
2.  The script expects `video_transcripts.parquet` in the `1_get_transcripts/` directory (it looks one level up).
3.  Run the script:
    ```bash
    python lda.py
    ```
4.  **Output**: `lda_results.parquet` (includes dominant topics and keywords).

### Step 3: BERTopic Modeling
Perform advanced topic modeling using BERTopic.

1.  Navigate to `3_bertopic/`.
2.  Place a copy of `video_transcripts.parquet` in this directory (or update the script to point to the file).
3.  Run the script:
    ```bash
    python run_bertopic.py
    ```
4.  **Output**: `bertopic_results.parquet`.

### Step 4: LLM Topic Extraction
Extract topics directly using a Large Language Model (Gemini).

1.  Navigate to `4_llm/`.
2.  Ensure `video_transcripts.parquet` is in this directory.
3.  Run the script:
    ```bash
    python llm.py
    ```
4.  **Output**: `gemini_topics.parquet`.

## Output Files
- **video_transcripts.parquet**: The master dataset containing video metadata and full text transcripts. Is optimized for size and speed.
- **lda_results.parquet**: Results from LDA, showing probability scores and keywords for each video.
- **bertopic_results.parquet**: Results from BERTopic, grouping similar videos.
- **gemini_topics.parquet**: High-level topics extracted directly by the LLM for each video.
