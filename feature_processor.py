import pretty_midi
import numpy as np
import librosa

# Load the F0 curve to get the target length
f0_perf_hz = np.load("processed/song_01.f0.npy")
target_num_frames = len(f0_perf_hz)

# Define your 10ms frame timings
# (TARGET_SR=24000, TARGET_HOP_SIZE=240)
frame_times = librosa.frames_to_time(
    np.arange(target_num_frames), 
    sr=24000, 
    hop_length=240
)

# Load the MIDI file
midi_data = pretty_midi.PrettyMIDI("processed/song_01.mid")

# Get the MIDI note number at each 10ms frame
# This samples the piano roll at our exact F0 frame times
midi_note_frames = midi_data.get_piano_roll(fs=100, times=frame_times)[0]

# The output of get_piano_roll is velocity (0-127), not pitch.
# We must get the pitch at each frame. A better way:

midi_note_frames = np.zeros(target_num_frames, dtype=int)
for note in midi_data.instruments[0].notes:
    start_frame = librosa.time_to_frames(note.start, sr=24000, hop_length=240)
    end_frame = librosa.time_to_frames(note.end, sr=24000, hop_length=240)
    midi_note_frames[start_frame:end_frame] = note.pitch

# midi_note_frames is now your [60, 60, 60, 62, 62, 0, 0, ...] array
# 0 represents a true rest.