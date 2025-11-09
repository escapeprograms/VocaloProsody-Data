from elevenlabs.client import ElevenLabs
import os
import json
import re
import argparse
from dotenv import load_dotenv
load_dotenv()


API_KEY = os.environ.get('ELEVENLABS_KEY')
client = ElevenLabs(
  api_key=API_KEY
)

def transcribe_audio(audio_path):
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at {audio_path}")
        exit()

    try:
        with open(audio_path, "rb") as audio_file:
            print(f"Uploading and transcribing {audio_path}...")
            response = client.speech_to_text.convert(
                file=audio_file,
                model_id="scribe_v1"
            )
            print("\n--- Transcription ---")
            print(response.text)
            return response.text
    except Exception as e:
        print(f"An error occurred during transcription: {e}")
        return None


def clean_and_split_text(text: str | None) -> list[str]:
    """
    Cleans transcription text and splits it into a list of words.
    Removes parenthetical (e.g., (singing)) and punctuation.
    
    Args:
        text: The raw transcription string.

    Returns:
        A list of cleaned, lowercase words.
    """
    if not text:
        return []
    
    # --- NEW STEP ---
    # 1. Remove parenthetical phrases like (singing) or (cantado)
    # The (.*?) matches any text inside parentheses non-greedily
    text_no_parens = re.sub(r"\(.*?\)", '', text)

    # 2. Remove remaining punctuation except for apostrophes
    # This regex keeps word characters (\w), whitespace (\s), and apostrophes (')
    cleaned_text = re.sub(r"[^\w\s']", '', text_no_parens)
    
    # 3. Convert to lowercase and split by whitespace
    # .split() naturally handles the extra spaces left by re.sub
    words = cleaned_text.lower().split()
    return words

def transcribe_lyrics_batch(metadata_file_path: str):
    """
    Transcribes all audio files listed in a metadata JSON file
    and updates that file with the transcriptions.

    Args:
        metadata_file_path: Path to the .json metadata file.
    """
    print(f"Starting batch transcription for: {metadata_file_path}")
    
    # Get the directory of the metadata file to find audio files
    # (Assumes .wav files are relative to the .json file's location)
    # base_dir = os.path.dirname(os.path.abspath(metadata_file_path)) <-- REMOVED
    
    # 1. Read the JSON file
    items_processed = 0
    items_skipped = 0
    try:
        with open(metadata_file_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    except FileNotFoundError:
        print(f"Error: Metadata file not found at {metadata_file_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {metadata_file_path}")
        return
    except Exception as e:
        print(f"Error reading {metadata_file_path}: {e}")
        return

    # 2. Iterate and transcribe each item
    for item in metadata:
        item_name = item.get("item_name", "Unknown Item")
        wav_name = item.get("wav_fn")
        
        if not wav_name:
            print(f"Skipping '{item_name}': No 'wav_fn' field found.")
            item["word"] = []  # Add empty list to maintain structure
            items_skipped += 1
            continue

        if item.get("word"):
            print(f"Skipping '{item_name}': 'word' field already populated.")
            items_skipped += 1
            continue

        # Construct the full path to the audio file
        # full_audio_path = os.path.join(base_dir, wav_name) <-- OLD
        full_audio_path = wav_name # <-- NEW: Path is now relative to CWD
        
        # Transcribe the audio
        transcription_text = transcribe_audio(full_audio_path)
        
        # Clean and split the text
        word_list = clean_and_split_text(transcription_text)
        
        # 3. Add the new "word" field to the item
        item["word"] = word_list
        
        if transcription_text:
            print(f"Finished '{item_name}'. Found {len(word_list)} words.")
            items_processed+= 1
        else:
            print(f"Warning: Transcription failed for '{item_name}'. 'word' set to empty list.")
            items_skipped += 1
        

    # 4. Write the updated data back to the original file
    try:
        with open(metadata_file_path, 'w', encoding='utf-8') as f:
            # Use indent=2 for a nicely formatted JSON file
            json.dump(metadata, f, indent=2)
        
        print(f"\nSuccessfully updated {metadata_file_path} with transcriptions.")
    
    except Exception as e:
        print(f"Error writing updates to {metadata_file_path}: {e}")

    print(f"Lyric transcription complete. Processed: {items_processed}, Skipped: {items_skipped}")

if __name__ == "__main__":
    # 2. Set up the argument parser
    parser = argparse.ArgumentParser(
        description="Transcribe audio files in batch based on a JSON metadata file."
    )
    
    # 3. Add the --metadata argument
    parser.add_argument(
        "--metadata",
        type=str,
        required=True,
        help="Path to the .json metadata file to process."
    )
    
    # 4. Parse the arguments
    args = parser.parse_args()
    
    # 5. Call the batch function with the provided file path
    #    (The old hardcoded path is no longer needed)
    transcribe_lyrics_batch(args.metadata)