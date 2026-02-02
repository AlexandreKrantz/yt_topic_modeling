# LLM Topic Extraction Methodology

This folder contains scripts for performing **Topic Extraction** on video transcripts using a Large Language Model (LLM), specifically **Google's Gemini 2.5 Flash**. The goal is to leverage the semantic understanding capabilities of an LLM to identify the core themes of each video.

## Overview of Scripts

- **`llm.py`**: The main script that manages the API interactions, parallel processing, and results storage.
- **`private.py`**: A configuration file containing the sensitive `GEMINI_API_KEY`. (This file is not tracked in version control).

## Detailed Methodology

### 1. Data Selection
**Script:** `llm.py`

The script reads the input data from `video_transcripts.parquet` (default), which must contain a `transcript` column. This ensures the workflow flows naturally from the previous data collection steps.

### 2. Prompt Engineering
**Script:** `llm.py`

A specific prompt is constructed to constrain the LLM's output to a strict format for consistent downstream analysis.
*   **Goal**: Extract exactly **3 top topics** per video.
*   **Constraint 1**: Each topic must be a **single word**.
*   **Constraint 2**: Output must be a **comma-separated list** (e.g., "Technology, AI, Future").

### 3. Model Configuration (Gemini 2.5 Flash)
**Script:** `llm.py`

*   **Model**: `gemini-2.5-flash` is used for its balance of speed and reasoning capability, making it efficient for processing large volumes of text.
*   **Temperature**: Set to `1` to allow for creative but relevant topic generation.
*   **Top P**: `0.95` (Nucleus sampling) to ensure high-quality token selection.

### 4. Parallel Processing
**Script:** `llm.py`

To handle the API latency and process multiple videos efficiently, the script uses Python's `concurrent.futures.ThreadPoolExecutor`.
*   **Concurrency**: Runs `5` workers in parallel.
*   **Benefit**: Significantly reduces the total runtime compared to sequential processing.

### 5. Output
**Script:** `llm.py`

The extracted topics are appended as a new column `topics` to the original dataframe.
*   **File**: `gemini_topics.parquet`
*   **Format**: Parquet (for efficient storage and reading).

## Usage

1.  Ensure you have a valid API key in `private.py`:
    ```python
    GEMINI_API_KEY = "your_api_key_here"
    ```
2.  Run the script:
    ```bash
    python llm.py
    ```
