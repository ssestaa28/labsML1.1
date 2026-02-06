import subprocess

import os
import shutil
from glob import glob

import librosa
import soundfile as sf
from tqdm import tqdm

subprocess.run(["wget", "-q", "https://www.openslr.org/resources/12/train-clean-100.tar.gz"], check=True)
subprocess.run(["tar", "-xzf", "train-clean-100.tar.gz"], check=True)

subprocess.run(["wget", "-q", "https://www.openslr.org/resources/17/musan.tar.gz"], check=True)
subprocess.run(["tar", "-xzf", "musan.tar.gz"], check=True)

BASE_DATA = "lab6/data"
SPEECH_DIR = f"{BASE_DATA}/speech"
NOISE_DIR  = f"{BASE_DATA}/noise"

os.makedirs(SPEECH_DIR, exist_ok=True)
os.makedirs(NOISE_DIR, exist_ok=True)

speech_files = glob("LibriSpeech/train-clean-100/**/*.flac", recursive=True)

for i, src in enumerate(speech_files):
    dst = os.path.join(SPEECH_DIR, f"speech_{i}.flac")
    shutil.copy(src, dst)

len(os.listdir(SPEECH_DIR))

noise_files = glob("musan/noise/**/*.wav", recursive=True)
music_files = glob("musan/music/**/*.wav", recursive=True)

all_noise = noise_files + music_files

for i, src in enumerate(all_noise):
    dst = os.path.join(NOISE_DIR, f"noise_{i}.wav")
    shutil.copy(src, dst)

len(os.listdir(NOISE_DIR))

TARGET_SR = 16000

def convert_folder(folder):
    for fname in tqdm(os.listdir(folder)):
        path = os.path.join(folder, fname)
        wav, _ = librosa.load(path, sr=TARGET_SR)
        out_path = path.replace(".flac", ".wav")
        sf.write(out_path, wav, TARGET_SR)
        if fname.endswith(".flac"):
            os.remove(path)

convert_folder(SPEECH_DIR)
convert_folder(NOISE_DIR)
