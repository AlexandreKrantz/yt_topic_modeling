import pandas as pd
import google.generativeai as genai
import concurrent.futures
import os
import time
from private import GEMINI_API_KEY

# --- CONFIGURATION ---
# REPLACE THIS WITH YOUR ACTUAL API KEY

# Configure the Gemini API
genai.configure(api_key=GEMINI_API_KEY)

# Model configuration
generation_config = {
  "temperature": 1,
  "top_p": 0.95,
  "top_k": 64,
  "max_output_tokens": 8192,
  "response_mime_type": "text/plain",
}

model = genai.GenerativeModel(
  model_name="gemini-2.5-flash",
  generation_config=generation_config,
)

def get_topics(transcript):
    """
    Extracts top 3 topics from the transcript using Gemini API.
    """
    if not isinstance(transcript, str) or not transcript.strip():
        return "N/A"

    prompt = (
        "Extract the 3 top topics from the following text. "
        "Each topic must be exactly one word. "
        "Return the topics as a comma-separated list, e.g., 'Topic1, Topic2, Topic3'.\n\n"
        f"Text: {transcript}"
    )

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        print(f"Error processing transcript: {e}")
        return "Error"

def main():
    input_file = "video_transcripts.parquet"
    output_file = "gemini_topics.parquet"

    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    print(f"Reading {input_file}...")
    df = pd.read_parquet(input_file)

    if 'transcript' not in df.columns:
        print("Error: 'transcript' column not found in DataFrame.")
        return

    print("Starting topic extraction...")
    
    # Use ThreadPoolExecutor for parallel processing
    # Adjust max_workers based on your rate limits and system capabilities
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(get_topics, df['transcript']))

    df['topics'] = results

    print(f"Saving results to {output_file}...")
    df.to_parquet(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
