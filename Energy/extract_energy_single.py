import argparse
import librosa
import soundfile
import noisereduce as nr
import numpy as np
from extract_energy import extract_energy

def main():
    """
    Main function to run the script from the command line.
    """
    parser = argparse.ArgumentParser(description="Extract 100Hz energy curve from audio.")
    parser.add_argument("--wav_file", required=True, type=str, help="Path to the input .wav file.")
    parser.add_argument("--mask_file", required=True, type=str, help="Path to the .npy voicing mask (100Hz boolean array).")
    parser.add_argument("--output_file", required=True, type=str, help="Path to save the output .npy energy file.")
    parser.add_argument("--sr", required=True, type=int, help="Standard sample rate to load audio (e.g., 16000).")
    parser.add_argument("--sr_out", type=int, default=100, help="Output feature rate in Hz (default: 100).")
    parser.add_argument("--silent_val", type=float, default=-5.0, help="Normalized value for silent frames (default: -5.0).")
    
    args = parser.parse_args()

    print(f"--- Energy Extraction (PID: {os.getpid()}) ---")
    
    if not os.path.exists(args.wav_file):
        print(f"Error: wav_file not found at {args.wav_file}")
        return
        
    if not os.path.exists(args.mask_file):
        print(f"Error: mask_file not found at {args.mask_file}")
        return

    try:
        # --- Load ---
        print(f"Loading wav: {args.wav_file}")
        y, sr = librosa.load(args.wav_file, sr=args.sr)
        
        print(f"Loading mask: {args.mask_file}")
        voicing_mask = np.load(args.mask_file)

        # --- Process ---
        print("Calculating energy...")
        energy_curve = extract_energy(
            y,
            sr,
            voicing_mask_100hz=voicing_mask,
            sr_out=args.sr_out,
            silent_value=args.silent_val
        )

        # --- Save ---
        print(f"Saving energy curve to: {args.output_file}")
        np.save(args.output_file, energy_curve)
        
        print("--- Energy Extraction Complete ---")

    except Exception as e:
        print(f"An error occurred: {e}")
        # Optionally, re-raise the exception to stop a bash script
        # raise e

if __name__ == "__main__":
    main()