import google.generativeai as genai
import yt_dlp
import os
import time
from private import GEMINI_API_KEY

# Use the key from the user's edit
genai.configure(api_key=GEMINI_API_KEY)

VIDEO_URL = "https://www.youtube.com/watch?v=vP4iY1TtS3s" # Julie Nolke video (likely short)
OUTPUT_FILE = "test_audio.mp3"

def download_audio(video_url, output_path):
    print(f"Downloading {video_url}...")
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'outtmpl': output_path.replace(".mp3", ""),
        'quiet': True,
        'no_warnings': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])
    return output_path

def test_transcript():
    if os.path.exists(OUTPUT_FILE):
        os.remove(OUTPUT_FILE)
        
    audio_path = download_audio(VIDEO_URL, OUTPUT_FILE)
    
    print(f"Uploading {audio_path} to Gemini...")
    myfile = genai.upload_file(audio_path)
    
    while myfile.state.name == "PROCESSING":
        print("Processing audio...")
        time.sleep(2)
        myfile = genai.get_file(myfile.name)

    if myfile.state.name == "FAILED":
        print("Audio processing failed.")
        return

    print("Generating transcript with gemini-2.5-flash...")
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        result = model.generate_content([myfile, "Generate a transcript of the speech in this audio file. Do not include timestamps or speaker labels, just the text."])
        print("\n--- TRANSCRIPT START ---")
        print(result.text[:500] + "..." if len(result.text) > 500 else result.text)
        print("--- TRANSCRIPT END ---\n")
        print("Verification SUCCESSFUL.")
    except Exception as e:
        print(f"\nVerification FAILED: {e}")
        print("Try changing the model name back to 'gemini-1.5-flash' if 'gemini-2.5-flash' is invalid.")
    finally:
        myfile.delete()
        if os.path.exists(audio_path):
            os.remove(audio_path)

if __name__ == "__main__":
    test_transcript()
