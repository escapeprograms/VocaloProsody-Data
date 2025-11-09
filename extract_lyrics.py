import os
import whisperx
import gc

#this script should make the changes to the metadata file directly
script_dir = os.path.dirname(os.path.abspath(__file__))
audio_file = os.path.join(script_dir, "test_audio4.wav")

device = "cuda"
batch_size = 16 
compute_type = "float16" 

model = whisperx.load_model("large-v2", device, compute_type=compute_type)

print(f"Loading audio from: {audio_file}") # Good sanity check
audio = whisperx.load_audio(audio_file)
print("Audio loaded successfully.")

result = model.transcribe(audio, batch_size=batch_size)
print(result["segments"])