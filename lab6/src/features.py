from .config import *

def collect_files_by_duration(folder, max_hours, sr):
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".wav")]
    random.shuffle(files)

    selected = []
    total_seconds = 0.0
    max_seconds = max_hours * 3600

    for path in files:
        duration = librosa.get_duration(path=path)
        if total_seconds + duration > max_seconds:
            break
        selected.append(path)
        total_seconds += duration

    return selected, total_seconds

def slice_audio(path, segment_samples, sr):
    wav, _ = librosa.load(path, sr=sr)
    segments = []

    for start in range(0, len(wav) - segment_samples + 1, segment_samples):
        segment = wav[start:start + segment_samples]
        segments.append(segment)

    return segments

def extract_mel(wav, cfg: Config):
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels
    )
    mel = librosa.power_to_db(mel)
    return mel.astype(np.float32)

if __name__ == "__main__":
    speech_files, speech_sec = collect_files_by_duration(
        "lab6/data/speech", CFG.max_hours_per_class, CFG.sample_rate
    )

    noise_files, noise_sec = collect_files_by_duration(
        "lab6/data/noise", CFG.max_hours_per_class, CFG.sample_rate
    )

    speech_sec / 3600, noise_sec / 3600

    SEGMENT_SAMPLES = int(CFG.sample_rate * CFG.segment_seconds)

    speech_segments = []
    noise_segments = []

    for path in tqdm(speech_files, desc="Speech slicing"):
        speech_segments.extend(slice_audio(path, SEGMENT_SAMPLES, CFG.sample_rate))

    for path in tqdm(noise_files, desc="Noise slicing"):
        noise_segments.extend(slice_audio(path, SEGMENT_SAMPLES, CFG.sample_rate))

    len(speech_segments), len(noise_segments)

    min_len = min(len(speech_segments), len(noise_segments))

    speech_segments = speech_segments[:min_len]
    noise_segments  = noise_segments[:min_len]

    min_len

    FEATURE_DIR = "lab6/features"
    os.makedirs(FEATURE_DIR, exist_ok=True)

    features = []
    labels = []

    for wav in tqdm(speech_segments, desc="Speech → mel"):
        features.append(extract_mel(wav, CFG))
        labels.append(1)

    for wav in tqdm(noise_segments, desc="Noise → mel"):
        features.append(extract_mel(wav, CFG))
        labels.append(0)

    features = np.stack(features)
    labels = np.array(labels)

    np.save(os.path.join(FEATURE_DIR, "X.npy"), features)
    np.save(os.path.join(FEATURE_DIR, "y.npy"), labels)

    features.shape, labels.shape
