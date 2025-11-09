import pythonnet
pythonnet.load("coreclr")
import clr
import os
import sys
import time

dependency_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..","API","UtauGenerate","bin","Debug","net9.0","UtauGenerate.dll")
clr.AddReference(dependency_dir)

from UtauGenerate import Player

import json
import subprocess
import os
import sys
from pathlib import Path
from tqdm import tqdm # A nice progress bar: pip install tqdm
from phonemizer import phonemize_batch


# --- CONFIGURATION ---
BASE_DIR = Path(__file__).parent.resolve()
METADATA_PATH = BASE_DIR / "test_input/metadata.json"
TEMP_METADATA_PATH = BASE_DIR / "test_input/_temp_aligner_metadata.json" #a temporary to be created for aligner

OUTPUT_PATH = BASE_DIR / "Datasets/processed"
OUTPUT_METADATA_PATH = OUTPUT_PATH / "output.json"

F0_PATH = OUTPUT_PATH / "f0"

# LYRICS_ENV_NAME = "whisperx"
# LYRICS_WORKER_SCRIPT = "extract_lyrics.py"
LYRICS_ENV_NAME = "elevenlabs"
LYRICS_WORKER_SCRIPT = "extract_lyrics_elevenlabs.py"

STARS_PATH = BASE_DIR / "Tools/STARS"
ALIGNER_ENV_NAME = "vocalo_data1"
ALIGNER_WORKER_SCRIPT = "inference/stars.py"

F0_ENV_NAME = ALIGNER_ENV_NAME
F0_WORKER_SCRIPT = BASE_DIR / "extract_f0.py"

SEQUENCE_ENV_NAME = ALIGNER_ENV_NAME
SEQUENCE_WORKER_SCRIPT = "build_features.py"
# --- END CONFIGURATION ---


def transcribe_lyrics_cmd(metadata_file_path) -> dict:
    """
    Calls the whisperx_worker.py script ONCE to process ALL
    audio files listed in the metadata.
    
    Returns a dictionary: { "item_name": ["word", "list"], ... }
    """
    print(f"\n--- Starting Batch WhisperX Process ---")
    print(f"Environment: {LYRICS_ENV_NAME}")
    print(f"Worker Script: {LYRICS_WORKER_SCRIPT}")
    
    # We use 'conda run' to execute a python script in another environment
    command = [
        "conda", "run",
        "-n", LYRICS_ENV_NAME,
        "python", str(LYRICS_WORKER_SCRIPT),
        "--metadata", str(metadata_file_path) # Pass the metadata path
    ]
    
    try:
        print("Aligning + MIDI Transcription for all files. This may take a while...")
        process = subprocess.run(
            command,
            check=True,
            text=True,
            encoding='utf-8',
            shell=True
        )
        
        print(f"\n--- Batch ElevenLabs Process Finished Successfully ---")
        return True  # Success
    
    except subprocess.CalledProcessError as e:
        print(f"\n--- ERROR ---")
        print(f"Lyric transcription worker failed with return code {e.returncode}")
        print(f"Command was: {' '.join(e.cmd)}")
        return False  # Failure
    except Exception as e:
        print(f"\n--- An unexpected error occurred ---")
        print(e)
        print(e.with_traceback)
        return False  # Failure



#STARS alignment + midi transcription inference 
def align_phonemes_cmd(metadata_file_path, output_folder=OUTPUT_PATH, save_plot=False):
    # python inference/stars.py --ckpt checkpoints/stars_bilingual  --config configs/stars_bilingual.yaml  --phset chinese_and_english_phone_set.json   -o ./my_test_output   --metadata ./metadata.json  --save_plot
    print(f"\n--- Starting STARS Alignment + MIDI Transcription Process ---")
    print(f"Environment: {ALIGNER_ENV_NAME}")
    print(f"Worker Script: {ALIGNER_WORKER_SCRIPT}")
    
    #create a temp metadata for STARS to read for pathing reasons
    try:
        with open(metadata_file_path, 'r', encoding='utf-8') as f:
            original_metadata = json.load(f)
        
        # Create a new list with resolved paths
        temp_metadata = []
        for item in original_metadata:
            new_item = item.copy() # Make a copy
            # Resolve the relative path into a full absolute path
            try:
                relative_wav_path = Path(new_item['wav_fn'])
                if not relative_wav_path.is_absolute():
                    absolute_wav_path = BASE_DIR / relative_wav_path
                else:
                    absolute_wav_path = relative_wav_path
                
                if not absolute_wav_path.exists():
                    print(f"  [Warning] Skipping item {new_item.get('item_name')}: Cannot find audio file at {absolute_wav_path}")
                    continue

                new_item['wav_fn'] = str(absolute_wav_path.resolve())
            
            except Exception as e:
                print(f"  [Warning] Skipping item {item.get('item_name')}: Error processing path. {e}")
                continue

            #filter out entries with empty words/phonemes
            if not new_item.get("ph") or len(new_item.get("ph")) == 0 or len(new_item.get("word")) == 0:
                print(f"  [Warning] Skipping item {new_item.get('item_name')}: 'ph' field is missing or empty. (Likely a transcription error)")
                continue

            temp_metadata.append(new_item)

        # Save this new list to the temporary file
        with open(TEMP_METADATA_PATH, 'w', encoding='utf-8') as f:
            json.dump(temp_metadata, f, indent=2, ensure_ascii=False)

    except Exception as e:
        print(f"\n--- ERROR: Failed to create temporary metadata file ---")
        print(e)
        return False
    

    # We use 'conda run' to execute a python script in another environment
    command = [
        "conda", "run",
        "-n", ALIGNER_ENV_NAME,
        "python", str(ALIGNER_WORKER_SCRIPT),
        "--ckpt", "checkpoints/stars_bilingual",
        "--config","configs/stars_bilingual.yaml",
        "--phset","chinese_and_english_phone_set.json",
        "-o",f"{output_folder}",
        "--metadata", str(TEMP_METADATA_PATH) # Pass the metadata path
    ]

    if save_plot:
        command.append("--save_plot")

    #fix path
    conda_command_str = " ".join(f'"{item}"' if " " in item else item for item in command)
    command_str = f"set PYTHONPATH=. && {conda_command_str}"

    try:
        print("Transcribing Lyrics for all files. This may take a while...")

        process = subprocess.run(
            command_str,
            check=True,
            text=True,
            encoding='utf-8',
            shell=True,
            cwd=STARS_PATH
        )
        
        print(f"\n--- Batch Aligning Process Finished Successfully ---")
        return True  # Success
    
    except subprocess.CalledProcessError as e:
        print(f"\n--- ERROR ---")
        print(f"Aligner transcription worker failed with return code {e.returncode}")
        print(f"Command was: {''.join(e.cmd)}")
        return False  # Failure
    except Exception as e:
        print(f"\n--- An unexpected error occurred ---")
        print(e)
        
        return False  # Failure

    #cleanup temp
    finally:
        try:
            if TEMP_METADATA_PATH.exists():
                os.remove(TEMP_METADATA_PATH)
                print(f"Cleaned up {TEMP_METADATA_PATH.name}")
        except Exception as e:
            print(f"  [Warning] Could not delete temporary file: {e}")



#pitch extraction - RMVPE
def extract_f0_cmd(metadata_file_path, output_folder):
    # python inference/stars.py --ckpt checkpoints/stars_bilingual  --config configs/stars_bilingual.yaml  --phset chinese_and_english_phone_set.json   -o ./my_test_output   --metadata ./metadata.json  --save_plot
    print(f"\n--- Starting F0 Extraction Process ---")
    print(f"Environment: {F0_ENV_NAME}")
    print(f"Worker Script: {F0_WORKER_SCRIPT}")
    
    #create a temp metadata for STARS to read for pathing reasons
    try:
        with open(metadata_file_path, 'r', encoding='utf-8') as f:
            original_metadata = json.load(f)
        
        # Create a new list with resolved paths
        temp_metadata = []
        for item in original_metadata:
            new_item = item.copy() # Make a copy
            # Resolve the relative path into a full absolute path
            try:
                relative_wav_path = Path(new_item['wav_fn'])
                if not relative_wav_path.is_absolute():
                    absolute_wav_path = BASE_DIR / relative_wav_path
                else:
                    absolute_wav_path = relative_wav_path
                
                if not absolute_wav_path.exists():
                    print(f"  [Warning] Skipping item {new_item.get('item_name')}: Cannot find audio file at {absolute_wav_path}")
                    continue

                new_item['wav_fn'] = str(absolute_wav_path.resolve())
            
            except Exception as e:
                print(f"  [Warning] Skipping item {item.get('item_name')}: Error processing path. {e}")
                continue

            #filter out entries with empty words/phonemes
            if not new_item.get("ph") or len(new_item.get("ph")) == 0 or len(new_item.get("word")) == 0:
                print(f"  [Warning] Skipping item {new_item.get('item_name')}: 'ph' field is missing or empty. (Likely a transcription error)")
                continue

            temp_metadata.append(new_item)

        # Save this new list to the temporary file
        with open(TEMP_METADATA_PATH, 'w', encoding='utf-8') as f:
            json.dump(temp_metadata, f, indent=2, ensure_ascii=False)

    except Exception as e:
        print(f"\n--- ERROR: Failed to create temporary metadata file ---")
        print(e)
        return False
    
    command = [
        "conda", "run",
        "-n", F0_ENV_NAME,
        "python", str(F0_WORKER_SCRIPT),
        "--out_dir",f"{output_folder}",
        "--metadata", str(TEMP_METADATA_PATH) # Pass the metadata path
    ]

    #fix path
    conda_command_str = " ".join(f'"{item}"' if " " in item else item for item in command)
    command_str = f"set PYTHONPATH=. && {conda_command_str}"

    try:
        print("Transcribing Lyrics for all files. This may take a while...")

        process = subprocess.run(
            command_str,
            check=True,
            text=True,
            encoding='utf-8',
            shell=True,
            cwd=STARS_PATH
        )
        
        print(f"\n--- Batch F0 Extraction Process Finished Successfully ---")
        return True  # Success
    
    except subprocess.CalledProcessError as e:
        print(f"\n--- ERROR ---")
        print(f"Aligner transcription worker failed with return code {e.returncode}")
        print(f"Command was: {''.join(e.cmd)}")
        return False  # Failure
    except Exception as e:
        print(f"\n--- An unexpected error occurred ---")
        print(e)
        
        return False  # Failure

    #cleanup temp
    finally:
        try:
            if TEMP_METADATA_PATH.exists():
                os.remove(TEMP_METADATA_PATH)
                print(f"Cleaned up {TEMP_METADATA_PATH.name}")
        except Exception as e:
            print(f"  [Warning] Could not delete temporary file: {e}")


#extract midi time seq and residual f0 
#conda run -n vocalo_data1 python build_features.py ^    --metadata Datasets/processed/output.json ^    --f0_dir Datasets/processed/f0 ^    --midi_dir Datasets/processed/midi ^    --ph_set_path Tools/STARS/chinese_and_english_phone_set.json ^    --out_dir Datasets/processed/features  
def process_features_cmd(metadata_file_path) -> dict:
    print(f"\n--- Starting Batch F0 Process ---")
    print(f"Environment: {SEQUENCE_ENV_NAME}")
    print(f"Worker Script: {SEQUENCE_WORKER_SCRIPT}")
    
    # We use 'conda run' to execute a python script in another environment
    command = [
        "conda", "run",
        "-n", SEQUENCE_ENV_NAME,
        "python", SEQUENCE_WORKER_SCRIPT,
        "--f0_dir", F0_PATH,
        "--midi_dir", OUTPUT_PATH / "midi",
        "--ph_set_path", "Tools/STARS/chinese_and_english_phone_set.json",
        "--out_dir", "Datasets/processed/features",
        "--metadata", metadata_file_path # Pass the metadata path
    ]
    
    try:
        print("Sequence processing for all files. This may take a while...")
        process = subprocess.run(
            command,
            check=True,
            text=True,
            encoding='utf-8',
            shell=True
        )
        
        print(f"\n--- Batch Feature Sequence Process Finished Successfully ---")
        return True  # Success
    
    except subprocess.CalledProcessError as e:
        print(f"\n--- ERROR ---")
        print(f"Lyric transcription worker failed with return code {e.returncode}")
        print(f"Command was: {' '.join(e.cmd)}")
        return False  # Failure
    except Exception as e:
        print(f"\n--- An unexpected error occurred ---")
        print(e)
        print(e.with_traceback)
        return False  # Failure

def main():
    #lyrics transcription
    transcribe_lyrics_cmd(METADATA_PATH)
    #STARS phonemize (imported instead of decoupled for time saving)
    phonemize_batch(METADATA_PATH)
    #stars alignment and midi transcription
    align_phonemes_cmd(METADATA_PATH, OUTPUT_PATH, True)
    #get f0 curve
    extract_f0_cmd(METADATA_PATH, F0_PATH)

    #create midi time sequence and residual F0
    process_features_cmd(OUTPUT_METADATA_PATH)

if __name__ == "__main__":
    main()
    
    player = Player()

    devices = player.getDevices()
    for device in devices:
        print(f"Device: {device.Item3}, ID: {device.Item2}")
    player.setDevice("speakers") #cable input, headphones, speakers

    time.sleep(3)
    print("adding notes and playing")


    player.resetParts()
    player.addNote(0, 400, 60, "hello")
    
    player.addNote(500, 500, 60, "world")


    pitches = [0,100,200,300]
    player.setPitchBend(pitches, 50)

    print("playing...")
    player.play()
    time.sleep(3)
    player.exportUstx("output.ustx")
    player.exportWav("output.wav")
