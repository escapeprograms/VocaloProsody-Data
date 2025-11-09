import os
import sys
import argparse

from pathlib import Path

import numpy as np
import torch
import librosa
import json
import tqdm

# 1. The root directory of your project
BASE_DIR = Path(__file__).parent.resolve()

# 2. The path to the STARS repo
STARS_REPO_PATH = BASE_DIR / "Tools/STARS"

# 3. The path to the RMVPE checkpoint
RMVPE_MODEL_PATH = STARS_REPO_PATH / "checkpoints/rmvpe/model.pt"

# --- 4. UPDATE MAIN EXECUTION LOGIC ---

# Define paths for the batch process
# METADATA_FILE = BASE_DIR / "test_input/metadata.json"
# OUTPUT_DIR = BASE_DIR / "processed_f0_test"
STARS_REPO_PATH = BASE_DIR / "Tools/STARS"
sys.path.insert(0, str(STARS_REPO_PATH))
from Tools.STARS.modules.pe.rmvpe import RMVPE

# --- Configuration (for the test) ---
# Target audio sample rate and hop size (must match your pipeline)
TARGET_SR = 24000
TARGET_HOP_SIZE = 240 #100Hz
# RMVPE model parameters
F0_MIN = 50.0
F0_MAX = 1100.0
# --- End Configuration ---

def extract_f0_single(audio_path_str: str, predictor, stars_repo_path_str: str) -> np.ndarray | None:
    """
    Extracts the F0 curve from a single audio file using RMVPE.
    
    This function temporarily modifies sys.path to find the RMVPE module.
    """
    
    print(f"--- Starting F0 Extraction for: {audio_path_str} ---")
    
    audio_path = Path(audio_path_str)
    # model_path = Path(model_path_str)
    stars_repo_path = Path(stars_repo_path_str)

    # 1. Check if files/dirs exist
    if not audio_path.exists():
        print(f"Error: Audio file not found at {audio_path}")
        return None
    # if not model_path.exists():
    #     print(f"Error: RMVPE model not found at {model_path}")
    #     return None
    if not stars_repo_path.exists():
        print(f"Error: STARS repo not found at {stars_repo_path}")
        return None

    # 3. Load and prepare audio
    try:
        # Load, resample to target SR, and ensure mono
        wav, sr = librosa.load(audio_path_str, sr=TARGET_SR, mono=True)
        
        # We need to pass lists to get_pitch_batch
        waveforms = [wav]
        # Calculate target frame length
        lengths = [len(wav) // TARGET_HOP_SIZE]
        
    except Exception as e:
        print(f"Error: librosa failed to load audio. {e}")
        return None

    # 4. Run RMVPE prediction
    try:
        # get_pitch_batch handles inference, post-processing, and interpolation
        # It expects a batch, so we pass our single item in a list
        f0_curves, uv_curves = predictor.get_pitch_batch(
            waveforms,
            sample_rate=TARGET_SR,
            hop_size=TARGET_HOP_SIZE,
            lengths=lengths,
            interp_uv=True, # Interpolate unvoiced segments
            fmin=F0_MIN,
            fmax=F0_MAX
        )
        
        # 5. Extract our single result
        f0_curve = f0_curves[0].astype(np.float32)
        
        print("\n--- F0 Extraction Successful ---")
        
        # Clean up the path modification
        
        return f0_curve
        
    except Exception as e:
        print(f"\n--- ERROR during RMVPE prediction ---")
        print(e)
        return None

def extract_f0_batch(metadata_file_path: str, model_path_str: str, stars_repo_path_str: str, output_dir_str: str):
    """
    Goes through a metadata.json file and runs extract_f0_single
    on each item, saving the result to the output directory.
    
    NOTE: This is INEFFICIENT as it reloads the model for every file.
    """
    print(f"--- Starting Batch F0 Extraction ---")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_path = Path(model_path_str)
    predictor = RMVPE(str(model_path), hop_length=TARGET_HOP_SIZE, device=device)
    # 1. Setup paths and load metadata
    try:
        with open(metadata_file_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    except Exception as e:
        print(f"Error: Could not read metadata file at {metadata_file_path}. {e}")
        return

    output_dir = Path(output_dir_str)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loaded {len(metadata)} items. Output will be saved to: {output_dir}")

    # 2. Process each item
    for item in metadata:
        item_name = item.get("item_name")
        wav_fn = item.get("wav_fn") # Assumes this is a full, absolute path

        if not item_name or not wav_fn:
            print(f"Skipping item, missing 'item_name' or 'wav_fn': {item}")
            continue
        
        # 3. Define output path and check if it exists
        output_path = output_dir / f"{item_name}.f0.npy"
        if output_path.exists():
            # print(f"Skipping {item_name}: Output file already exists.")
            continue
            
        # 4. Run the single-file extraction function
        f0_curve = extract_f0_single(
            audio_path_str=wav_fn,
            predictor=predictor,
            stars_repo_path_str=stars_repo_path_str
        )
        
        # 5. Save the result
        if f0_curve is not None:
            np.save(output_path, f0_curve)
        else:
            print(f"Warning: F0 extraction failed for {item_name}.")

    print(f"\n--- Batch F0 Extraction Complete ---")

# --- This part runs when you execute the script directly ---
if __name__ == "__main__":
    # --- 6. Add argparse setup ---
    parser = argparse.ArgumentParser(
        description="Batch extract F0 curves from audio files listed in a metadata.json."
    )
    parser.add_argument(
        "--metadata",
        type=str,
        required=True,
        help="Path to the metadata.json file."
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Directory to save the output .f0.npy files."
    )
    
    args = parser.parse_args()

    # Check if the metadata file exists
    if not Path(args.metadata).exists():
        print(f"--- ERROR ---")
        print(f"Metadata file not found at: {args.metadata}")
    else:
        # Run the batch extraction
        extract_f0_batch(
            metadata_file_path=args.metadata,
            model_path_str=str(RMVPE_MODEL_PATH),
            stars_repo_path_str=str(STARS_REPO_PATH),
            output_dir_str=args.out_dir
        )
        
        print(f"Batch extraction complete. Check for .f0.npy files in: {args.out_dir}")
