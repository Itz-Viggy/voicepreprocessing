import os
import librosa
import numpy as np
import soundfile as sf


INPUT_DIR = "input"        
OUTPUT_DIR = "output"   
SR = 16000                        
SEGMENT_SEC = 3.0                 
NOISE_MIN = 0.01                 
NOISE_MAX = 0.03                  
SAVE_FORMAT = "wav"               
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ======= Helpers =======
def reduce_noise(audio, sr):
    
    spec = librosa.stft(audio, n_fft=1024, hop_length=256, win_length=1024)
    mag, phase = librosa.magphase(spec)
    
    noise_mag = np.percentile(mag, 25, axis=1, keepdims=True)
    mask = mag > noise_mag
    clean_spec = spec * mask
    return librosa.istft(clean_spec, hop_length=256, win_length=1024)

def segment_bounds(n_samples, seg_len):
   
    for start in range(0, n_samples, seg_len):
        end = start + seg_len
        yield start, end

def add_random_noise(x, factor):
    noise = np.random.randn(len(x))
    y = x + factor * noise
    return np.clip(y, -1.0, 1.0)

# ======= Main =======
def process_file(path, out_dir):
    # load & denoise
    audio, _sr = librosa.load(path, sr=SR, mono=True)
    clean = reduce_noise(audio, SR)

    # segment length in samples
    seg_len = int(SEGMENT_SEC * SR)

    # build output by augmenting each segment with a small random noise
    out = np.zeros_like(clean)
    n = len(clean)

    for start, end in segment_bounds(n, seg_len):
        seg = clean[start:min(end, n)]
        
        if len(seg) < seg_len:
            pad = np.zeros(seg_len - len(seg), dtype=seg.dtype)
            seg_proc = np.concatenate([seg, pad], axis=0)
        else:
            seg_proc = seg

        # random noise factor per segment
        factor = np.random.uniform(NOISE_MIN, NOISE_MAX)
        seg_noisy = add_random_noise(seg_proc, factor)

        
        out[start:min(end, n)] = seg_noisy[:min(end, n) - start]

    # save file per input
    base = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{base}_processed.{SAVE_FORMAT}")
    sf.write(out_path, out, SR)
    return out_path

def main():
    exts = {".wav", ".mp3"}
    files = [f for f in os.listdir(INPUT_DIR) if os.path.splitext(f.lower())[1] in exts]

    if not files:
        print(f"No audio files found in '{INPUT_DIR}'. Supported: {sorted(exts)}")
        return

    for fname in files:
        in_path = os.path.join(INPUT_DIR, fname)
        try:
            out_path = process_file(in_path, OUTPUT_DIR)
            print(f"{fname} -> {out_path}")
        except Exception as e:
            print(f"{fname}: {e}")

if __name__ == "__main__":
    main()
