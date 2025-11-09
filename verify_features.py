import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

def verify_item(item_name: str, processed_dir: Path, features_dir: Path, ph_set_path: Path):
    """
    Loads all generated .npy files for a single item and saves a
    diagnostic plot.
    """
    print(f"--- Verifying features for: {item_name} ---")

    # 1. Define all file paths
    f0_perf_path = processed_dir / f"f0/{item_name}.f0.npy"
    midi_pitch_path = features_dir / f"{item_name}.midi.npy"
    ph_token_path = features_dir / f"{item_name}.ph_tk.npy"
    residual_path = features_dir / f"{item_name}.residual.npy"
    
    # 2. Load Phoneme Set (for plot labels)
    try:
        with open(ph_set_path, 'r', encoding='utf-8') as f:
            id_to_ph = json.load(f) # ph_set is a list [ph1, ph2, ...]
        print(f"Loaded {len(id_to_ph)} phonemes from {ph_set_path.name}")
    except Exception as e:
        print(f"Error: Could not read phoneme set file at {ph_set_path}. {e}")
        return

    # 3. Load all .npy files
    try:
        f0_perf_hz = np.load(f0_perf_path)
        alt = np.load("beacon.pkl.npy")
        midi_note_frames = np.load(midi_pitch_path)
        ph_token_frames = np.load(ph_token_path)
        residual_cents = np.load(residual_path)
        print("All .npy files loaded successfully.")
    except Exception as e:
        print(f"\n--- ERROR ---")
        print(f"Failed to load one or more .npy files for {item_name}.")
        print(e)
        return

    # 4. Create the Plot
    
    # Create a time axis in seconds (assuming 10ms hop size)
    frame_axis = np.arange(len(f0_perf_hz))

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(20, 15), sharex=True)
    
    # --- Plot 1: Performance F0 (from F0 worker) ---
    print(sum(alt[0]-f0_perf_hz))
    print("other len", len(alt[0]))
    print("f0 len", len(f0_perf_hz))
    ax1.plot(frame_axis, f0_perf_hz, label="Performance F0 (Hz)") # <-- 2. Use frame_axis
    ax1.plot(frame_axis, alt[0], label="Performance F0 (Hz)")
    ax1.set_title(f"Feature Verification for: {item_name}")
    ax1.set_ylabel("Frequency (Hz)")
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax1.legend()
    
    # --- FIX 2: Remove the top (secondary) axis ---
    # ax1_top = ax1.twiny()
    # ... (all ax1_top lines removed) ...
    
    # --- Plot 2: Sheet Music MIDI (rasterized) ---
    print("midi len", len(midi_note_frames))
    midi_plot = midi_note_frames.astype(float)
    midi_plot[midi_plot == 0] = np.nan 
    ax2.plot(frame_axis, midi_plot, label="Sheet Music (MIDI Note)", color='green', drawstyle='steps-post') # <-- 2. Use frame_axis
    ax2.set_ylabel("MIDI Note")
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax2.legend()
    
    # --- Plot 3: Prosody Residual ---
    print("res len", len(residual_cents))
    residual_plot = residual_cents.copy()
    residual_plot[residual_plot == 0] = np.nan # Don't plot rests
    ax3.plot(frame_axis, residual_plot, label="Prosody Residual (Cents)", color='red', alpha=0.7) # <-- 2. Use frame_axis
    ax3.set_ylabel("Cents")
    ax3.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax3.legend()
    
    # --- Plot 4: Phoneme Sequence ---
    print("phone len", len(ph_token_frames))
    ax4.plot(frame_axis, ph_token_frames, label="Phoneme Tokens", color='purple', drawstyle='steps-post') # <-- 2. Use frame_axis
    
    
    # Get the unique token IDs present in this file
    unique_tokens = sorted(list(np.unique(ph_token_frames)))
    # Get the corresponding phoneme labels
    ph_labels = [id_to_ph[tok] if 0 <= tok < len(id_to_ph) else 'UNK' for tok in unique_tokens]
    
    ax4.set_yticks(unique_tokens)
    ax4.set_yticklabels(ph_labels) # Set y-axis labels to the phoneme strings
    ax4.set_xlabel("Time (seconds)")
    ax4.set_ylabel("Phoneme")
    ax4.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax4.legend()
    print(f"  Phonemes: {ph_token_frames.shape} frames, {len(unique_tokens)} unique tokens")

    # 5. Save the plot
    output_plot_path = features_dir / f"{item_name}_verification_plot.png"
    plt.savefig(output_plot_path)
    print(f"\n--- Verification Plot Saved ---")
    print(f"Plot saved to: {output_plot_path}")
    
    # You can also uncomment this if you have a GUI and want to see it pop up
    # plt.show()



if __name__ == "__main__":
    # --- 1. REPLACE THE OLD __main__ BLOCK WITH THIS ---
    
    # --- CONFIGURATION (Update these paths) ---
    
    # Set the item you want to test here
    ITEM_TO_VERIFY = "test_04" 

    # Define the paths to your directories
    BASE_DIR = Path(__file__).parent.resolve()
    PROCESSED_DIR = BASE_DIR / "Datasets/processed"
    FEATURES_DIR = BASE_DIR / "Datasets/processed/features"
    PH_SET_PATH = BASE_DIR / "Tools/STARS/chinese_and_english_phone_set.json"
    
    # --- END CONFIGURATION ---

    print(f"--- Running Standalone Verification for: {ITEM_TO_VERIFY} ---")

    # Check that paths exist before running
    if not PROCESSED_DIR.exists():
        print(f"Error: Processed directory not found at {PROCESSED_DIR}")
    elif not FEATURES_DIR.exists():
        print(f"Error: Features directory not found at {FEATURES_DIR}")
    elif not PH_SET_PATH.exists():
        print(f"Error: Phoneme set not found at {PH_SET_PATH}")
    else:
        # Call the verification function directly
        verify_item(
            ITEM_TO_VERIFY,
            PROCESSED_DIR,
            FEATURES_DIR,
            PH_SET_PATH
        )
        print("\nVerification script finished.")