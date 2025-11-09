import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import librosa
import pretty_midi
from tqdm import tqdm

# --- Configuration ---
# These MUST match the settings used in extract_f0_worker.py
TARGET_SR = 24000
TARGET_HOP_SIZE = 240 # 240 samples @ 24kHz = 10ms (100 Hz)
# --- End Configuration ---


def sequence_f0(item_name: str, f0_dir: Path, midi_dir: Path, out_dir: Path):
    """
    Processes a single item:
    1. Loads performance F0 (.f0.npy)
    2. Loads and rasterizes sheet music MIDI (.mid) -> .midi.npy
    3. Calculates and saves the prosody residual -> .residual.npy
    """
    
    # 1. Define paths and load input files
    f0_path = f0_dir / f"{item_name}.f0.npy"
    midi_path = midi_dir / f"{item_name}[P].mid"

    if not f0_path.exists():
        print(f"[Warning] Skipping {item_name}: Missing performance F0 file: {f0_path.name}")
        return
    if not midi_path.exists():
        print(f"[Warning] Skipping {item_name}: Missing sheet music MIDI file: {midi_path.name}")
        return

    try:
        # Load the performance F0 (this is your interpolated perf_hz)
        f0_perf_hz = np.load(f0_path)
        target_num_frames = len(f0_perf_hz)
        
        # Load the MIDI file
        midi_data = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception as e:
        print(f"[Error] Skipping {item_name}: Failed to load input files. {e}")
        return

    # 2. Rasterize MIDI (Turn .mid into a frame-level .midi.npy array)
    
    # Create an array of frame timestamps (e.g., [0.0, 0.01, 0.02, ...])
    frame_times = librosa.frames_to_time(
        np.arange(target_num_frames),
        sr=TARGET_SR,
        hop_length=TARGET_HOP_SIZE
    )

    # Create an empty array to hold the MIDI note number for each frame
    midi_note_frames = np.zeros(target_num_frames, dtype=int)
    
    if not midi_data.instruments:
        print(f"[Warning] Skipping {item_name}: MIDI file has no instruments.")
        return

    # "Paint" the MIDI notes onto the frame array
    for note in midi_data.instruments[0].notes:
        start_frame = librosa.time_to_frames(note.start, sr=TARGET_SR, hop_length=TARGET_HOP_SIZE)
        end_frame = librosa.time_to_frames(note.end, sr=TARGET_SR, hop_length=TARGET_HOP_SIZE)
        
        # Ensure we don't go out of bounds
        end_frame = min(end_frame, target_num_frames)
        start_frame = min(start_frame, end_frame)
        
        midi_note_frames[start_frame:end_frame] = note.pitch

    # Save the rasterized MIDI pitch array
    midi_out_path = out_dir / f"{item_name}.midi.npy"
    np.save(midi_out_path, midi_note_frames.astype(np.int16)) # int16 is fine for MIDI (0-127)

    # 3. Calculate Prosody Residual (Your logic)
    
    # 3a. Create the "true rest" mask from the sheet music
    is_true_rest = (midi_note_frames == 0)
    
    # 3b. Apply the mask to the performance F0 (stops "humming")
    f0_perf_hz[is_true_rest] = 0
    
    # 3c. Convert sheet music MIDI notes to Hz
    sheet_music_hz = librosa.midi_to_hz(midi_note_frames)
    # This correctly maps MIDI note 0 to 0 Hz.
    
    # 3d. Calculate the residual in cents
    residual_cents = np.zeros_like(f0_perf_hz, dtype=np.float32)
    
    # 3e. Find all frames that are "voiced" (i.e., not a rest in EITHER track)
    voiced_mask = (f0_perf_hz > 0) & (sheet_music_hz > 0)
    
    # 3f. Calculate cents only for voiced frames to avoid log(0)
    residual_cents[voiced_mask] = 1200 * np.log2(
        f0_perf_hz[voiced_mask] / sheet_music_hz[voiced_mask]
    )
    
    # 4. Save the final residual array
    residual_out_path = out_dir / f"{item_name}.residual.npy"
    np.save(residual_out_path, residual_cents)



def sequence_ph(item: dict, ph_to_id: dict, f0_dir: Path, out_dir: Path):
    """
    Processes a single item's phonemes:
    1. Loads F0 to get target frame length.
    2. Loads ph_list and ph_durs from the item.
    3. Rasterizes phonemes to a frame-level token array -> .ph_tk.npy
    """
    item_name = item.get("item_name")
    
    # 1. Load F0 to get target length
    f0_path = f0_dir / f"{item_name}.f0.npy"
    if not f0_path.exists():
        print(f"[Warning] Skipping {item_name}: Missing .f0.npy, cannot determine length for phonemes.")
        return False
        
    try:
        f0_perf_hz = np.load(f0_path)
        target_num_frames = len(f0_perf_hz)
    except Exception as e:
        print(f"[Error] Skipping {item_name}: Failed to load F0 file for length. {e}")
        return False

    # 2. Load phoneme data from item
    ph_list = item.get("ph_list")
    ph_durs = item.get("ph_durs")

    if not ph_list or not ph_durs or len(ph_list) != len(ph_durs):
        print(f"[Warning] Skipping {item_name}: 'ph_list' or 'ph_durs' are missing or mismatched.")
        return False

    # 3. Rasterize Phonemes
    # Get the "SIL" token ID (for silence/padding)
    sil_id = ph_to_id.get('SIL', ph_to_id.get('<SP>', 0)) # Check for <SP> too
    
    # Create an empty array, filling with the silence token
    ph_token_frames = np.full(target_num_frames, fill_value=sil_id, dtype=np.int16)
    
    # Calculate the duration of one frame (e.g., 0.01s)
    hop_time_seconds = TARGET_HOP_SIZE / TARGET_SR 
    
    current_frame = 0
    # "Paint" the phoneme tokens onto the frame array
    for (phoneme, duration_sec) in zip(ph_list, ph_durs):
        
        # Get the integer ID for this phoneme
        token_id = ph_to_id.get(phoneme, sil_id) # Default to SIL if phoneme not in map
        if token_id == sil_id and phoneme not in ['SIL', '<SP>', '']:
             print(f"  [Info] Phoneme '{phoneme}' not in ph_set. Mapping to SIL.")
        
        # Convert duration in seconds to number of frames
        num_frames_for_ph = int(round(duration_sec / hop_time_seconds))
        
        # Define the start and end frame for this phoneme
        start_frame = current_frame
        end_frame = start_frame + num_frames_for_ph
        
        # Clamp the end frame to the total length of the audio
        end_frame = min(end_frame, target_num_frames)
        start_frame = min(start_frame, end_frame) # Ensure start isn't past end
        
        ph_token_frames[start_frame:end_frame] = token_id
        
        # Update the current frame counter
        current_frame = end_frame

    # 4. Save the phoneme token array
    ph_out_path = out_dir / f"{item_name}.ph_tk.npy"
    np.save(ph_out_path, ph_token_frames)
    
    return True

def main(metadata_path, f0_dir, midi_dir, ph_set_path, out_dir): # <-- 6. UPDATED ARGS
    """
    Main worker function.
    Loops through metadata and calls sequencing functions for each.
    """
    print("--- Starting Feature Build Process ---")
    
    # 1. Load metadata
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f) # This is now the aligner's output
    except Exception as e:
        print(f"Error: Could not read metadata file at {metadata_path}. {e}")
        return
    print("loaded metadata")
    # 2. Load Phoneme Set
    try:
        with open(ph_set_path, 'r', encoding='utf-8') as f:
            # The .json is a list, convert to a mapping
            ph_list = json.load(f)
            ph_to_id = {ph: i for i, ph in enumerate(ph_list)}
        print(f"Loaded {len(ph_list)} phonemes from {ph_set_path}")
    except Exception as e:
        print(f"Error: Could not read phoneme set file at {ph_set_path}. {e}")
        return

    
    # 3. Setup paths
    f0_dir_path = Path(f0_dir)
    midi_dir_path = Path(midi_dir)
    out_dir_path = Path(out_dir)
    os.makedirs(out_dir_path, exist_ok=True)
    
    print(f"Loaded {len(metadata)} items.")
    print(f"Reading F0 from: {f0_dir_path}")
    print(f"Reading MIDI from: {midi_dir_path}")
    print(f"Saving features to: {out_dir_path}")

    # 4. Process each item
    for item in tqdm(metadata, desc="Building features"):
        item_name = item.get("item_name")
        if not item_name:
            continue
            
        try:
            # Run Step 1: F0 and MIDI
            success_f0 = sequence_f0(
                item_name, 
                f0_dir_path, 
                midi_dir_path, 
                out_dir_path
            )
            
            # Run Step 2: Phonemes
            success_ph = sequence_ph(
                item,               
                ph_to_id, 
                f0_dir_path, # Pass f0_dir to get length
                out_dir_path
            )
            
            if not success_f0 or not success_ph:
                print(f"  [Warning] Failed to process one or more features for {item_name}.")

        except Exception as e:
            print(f"\n[CRITICAL ERROR] Failed on {item_name}: {e}")
            # Optionally, you could re-raise here to stop the pipeline
            # raise e

    print(f"\n--- Feature Build Complete ---")
    print(f"Output files (.midi.npy, .residual.npy, .ph_tk.npy) saved to: {out_dir_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build final training features (.midi.npy, .residual.npy, .ph_tk.npy) from pipeline outputs."
    )
    parser.add_argument("--metadata", type=str, required=True, help="Path to the main metadata.json file (from the aligner)")
    parser.add_argument("--f0_dir", type=str, required=True, help="Directory containing the .f0.npy files")
    parser.add_argument("--midi_dir", type=str, required=True, help="Directory containing the .mid files (from aligner)")
    parser.add_argument("--ph_set_path", type=str, required=True, help="Path to the phoneme_set.json file (e.g., chinese_and_english_phone_set.json)")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save the final .midi.npy and .residual.npy files")
    
    args = parser.parse_args()
    
    # This script should be run in your 'STARS_env' (or 'vocalo_data1')
    # as it needs numpy, librosa, and pretty_midi
    
    main(
        args.metadata, 
        args.f0_dir, 
        args.midi_dir, 
        args.ph_set_path, 
        args.out_dir
    )