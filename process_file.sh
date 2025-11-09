# (Inside your master pipeline script)

# Activate the right environment
conda run -n vocalo_energy python /path/to/run_energy_extraction.py \
    --wav_file "/data/song_01.wav" \
    --mask_file "/data/song_01.mask.npy" \
    --output_file "/data/song_01.energy.npy" \
    --sr 16000