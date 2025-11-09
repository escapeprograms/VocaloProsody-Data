import argparse
import librosa
import soundfile
import noisereduce as nr
import numpy as np


SAMPLE_RATE_IN = 16000
SAMPLE_RATE_OUT = 100

WINDOW_TIME = 0.025 #for SFTF


def extract_energy(
    y,
    sr_in,
    voicing_mask_100hz,
    sr_out=100,
    window_time=0.025,
    silent_value=-5.0,
    epsilon=1e-6
):
    """
    Extracts the denoised, log-normalized RMS energy from a waveform.

    1. Denoise
    2. Compute STFT
    3. Compute RMS from the STFT magnitude
    4. Normalize using a voicing mask
    """
    
    # --- 1. Denoise the audio ---
    try:
        y_denoised = nr.reduce_noise(y=y, sr=sr_in)
    except Exception as e:
        print(f"Warning: Noise reduction failed ({e}). Using original audio.")
        y_denoised = y

    # --- 2. Calculate frame parameters ---
    hop_length = int(sr_in / sr_out)  # 160 samples (for 100Hz)
    n_fft = int(sr_in * window_time) # 400 samples (for 25ms window)

    # --- 3. Compute STFT (as per your notes) ---
    # We get the magnitude spectrogram 'S'
    # We take the absolute value to get magnitude
    S = np.abs(librosa.stft(
        y=y_denoised,
        n_fft=n_fft,
        hop_length=hop_length
    ))

    # --- 4. Extract RMS Energy from STFT (as per your notes) ---
    # librosa.feature.rms can operate directly on the spectrogram 'S'
    energy = librosa.feature.rms(S=S, frame_length=n_fft)
    
    # Squeeze from (1, T) to (T,)
    energy = energy.squeeze()
    
    # --- 5. Align Energy and Mask (CRITICAL) ---
    target_length = len(voicing_mask_100hz)
    current_length = len(energy)
    
    if current_length > target_length:
        energy = energy[:target_length]
    elif current_length < target_length:
        padding = target_length - current_length
        energy = np.pad(energy, (0, padding), 'constant', constant_values=0.0)

    # --- 6. Log Transform ---
    log_energy = np.log(energy + epsilon)

    # --- 7. Z-Score Normalization (Voiced-Only) ---
    voiced_log_energy = log_energy[voicing_mask_100hz]
    
    if voiced_log_energy.size == 0:
        print("Warning: No voiced frames found. Returning all-silent array.")
        return np.full(target_length, fill_value=silent_value)

    mean_voiced = np.mean(voiced_log_energy)
    std_voiced = np.std(voiced_log_energy)

    if std_voiced < 1e-8:
        std_voiced = 1.0 # Avoid division by zero

    normalized_energy = (log_energy - mean_voiced) / std_voiced

    # --- 8. Apply Mask (Set Rests to Silent Value) ---
    normalized_energy[~voicing_mask_100hz] = silent_value

    return normalized_energy

