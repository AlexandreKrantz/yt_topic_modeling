import pandas as pd
import yt_dlp
import google.generativeai as genai
import os
import tempfile
import time
import concurrent.futures
import threading
from private import GEMINI_API_KEY

# --- CONFIGURATION ---
INPUT_CSV = "video_list_enhanced.csv"
OUTPUT_FILE = "video_transcripts.parquet"
MAX_WORKERS = 10 # Reduced to avoid YouTube rate limits

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)

# Lock for thread-safe file writing
# Note: Parquet writing is not as thread-safe/append-friendly as CSV in simple append modes,
# so we will continue to write the whole dataframe.
file_lock = threading.Lock()

def download_audio(video_url, output_path):
    """Downloads audio from a YouTube video as MP3."""
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'outtmpl': output_path,
        'quiet': True,
        'no_warnings': True,
    }
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_url])
            return output_path + ".mp3" # yt-dlp appends extension
        except Exception as e:
            print(f"Error downloading {video_url} (Attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(5) # Wait before retrying
            else:
                return None

def get_transcript(audio_path):
    """Uploads audio to Gemini and requests a transcript."""
    if not audio_path or not os.path.exists(audio_path):
        return None

    max_retries = 3
    for attempt in range(max_retries):
        try:
            print(f"Uploading {audio_path} to Gemini (Attempt {attempt + 1})...")
            myfile = genai.upload_file(audio_path)
            
            # Wait for processing
            while myfile.state.name == "PROCESSING":
                # print(f"Processing audio for {os.path.basename(audio_path)}...") # Reduce noise
                time.sleep(2)
                myfile = genai.get_file(myfile.name)

            if myfile.state.name == "FAILED":
                print(f"Audio processing failed for {os.path.basename(audio_path)}.")
                return None

            print(f"Generating transcript for {os.path.basename(audio_path)}...")
            model = genai.GenerativeModel("gemini-2.5-flash")
            result = model.generate_content([myfile, "Generate a transcript of the speech in this audio file. Do not include timestamps or speaker labels, just the text."])
            
            # Cleanup remote file
            try:
                myfile.delete()
            except:
                pass
            
            return result.text
        except Exception as e:
            print(f"Error getting transcript for {os.path.basename(audio_path)} (Attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(5) # Wait before retrying
            else:
                return None
    
    # Cleanup local file (moved outside loop to ensure cleanup happens even if all retries fail)
    if os.path.exists(audio_path):
        os.remove(audio_path)

def process_video(index, row, df, temp_dir):
    """Processes a single video: download -> transcript -> save."""
    video_link = row['video_link']
    video_id = row['video_id']
    
    # Skip if transcript already exists
    if pd.notna(row['transcript']) and row['transcript'] != "":
        print(f"Skipping {video_id}, transcript exists.")
        return

    print(f"Starting processing for {video_id}...")
    
    # Download audio
    temp_audio_path = os.path.join(temp_dir, f"{video_id}")
    downloaded_file = download_audio(video_link, temp_audio_path)
    
    if downloaded_file:
        # Get transcript
        transcript = get_transcript(downloaded_file)
        if transcript:
            with file_lock:
                df.at[index, 'transcript'] = transcript
                # Save periodically (thread-safe)
                df.to_parquet(OUTPUT_FILE, index=False)
            print(f"Transcript obtained and saved for {video_id}")
        else:
            print(f"Failed to get transcript for {video_id}")
    else:
        print(f"Failed to download audio for {video_id}")

def main():
    if GEMINI_API_KEY == "YOUR_API_KEY_HERE":
        print("Please set your GEMINI_API_KEY in the script.")
        return

    # Resume from output file if it exists, otherwise start from input
    if os.path.exists(OUTPUT_FILE):
        print(f"Found existing {OUTPUT_FILE}. Resuming from there...")
        df = pd.read_parquet(OUTPUT_FILE)
    elif os.path.exists(INPUT_CSV):
        print(f"Starting fresh from {INPUT_CSV}...")
        df = pd.read_csv(INPUT_CSV)
    else:
        print(f"Input file {INPUT_CSV} not found.")
        return
    
    # Create transcript column if it doesn't exist
    if 'transcript' not in df.columns:
        df['transcript'] = ""

    # Create a temporary directory for downloads
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"Starting parallel processing with {MAX_WORKERS} workers...")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = []
            for index, row in df.iterrows():
                futures.append(executor.submit(process_video, index, row, df, temp_dir))
            
            # Wait for all tasks to complete
            concurrent.futures.wait(futures)

    print(f"Done! All transcripts saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
