import os
import librosa
import numpy as np
import soundfile as sf
import glob
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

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

def embed_and_plot(processed_dir=OUTPUT_DIR, per_segment=True, reducer="pca"):
   


    # Collect processed audio paths
    paths = []
    for filename in os.listdir(processed_dir):
        if filename.endswith(f".{SAVE_FORMAT}"):
            paths.append(os.path.join(processed_dir, filename))

    # Deduplicate & sort
    paths = sorted(set(paths))
    if not paths:
        print(f"No processed audio found in '{processed_dir}'. Expected pattern like '*_processed.{SAVE_FORMAT}'.")
        return

    vectors = []
    labels = []

    # Embedding params 
    n_mels = 64
    n_fft = 1024
    hop_length = 256
    seg_len = int(SEGMENT_SEC * SR)

    for p in paths:
        try:
            y, _sr = librosa.load(p, sr=SR, mono=True)
        except Exception as e:
            print(f"Skipping {os.path.basename(p)}: {e}")
            continue

        # Helper to compute a single latent vector from audio samples
        def audio_to_latent(x):
            
            S = librosa.feature.melspectrogram(
                y=x,
                sr=SR,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                power=2.0
            )
            S_db = librosa.power_to_db(S, ref=np.max)
           
            v = S_db.mean(axis=1)
          
            v = (v - v.mean()) / (v.std() + 1e-8)
            return v.astype(np.float32)

        base = os.path.splitext(os.path.basename(p))[0]

        if per_segment:
            # Re-use your segmentation scheme to embed each segment
            n = len(y)
            for idx, (start, end) in enumerate(segment_bounds(n, seg_len)):
                seg = y[start:min(end, n)]
                if len(seg) == 0:
                    continue
                # Optional: pad last, shorter segment (consistent with your main pipeline logic)
                if len(seg) < seg_len:
                    seg = np.pad(seg, (0, seg_len - len(seg)), mode="constant")
                v = audio_to_latent(seg)
                vectors.append(v)
                labels.append(f"{base}_seg{idx}")
        else:
            # One embedding per file
            v = audio_to_latent(y)
            vectors.append(v)
            labels.append(base)

    if len(vectors) < 2:
        print("Not enough embeddings to plot (need at least 2).")
        return

    X = np.stack(vectors, axis=0)  

    # Dimensionality reduction to 2D
    if reducer.lower() == "tsne":
       
        reducer_model = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=min(30, max(5, len(X)//4)), n_iter=1000)
        Z = reducer_model.fit_transform(X)
    else:
       
        reducer_model = PCA(n_components=2, random_state=0)
        Z = reducer_model.fit_transform(X)

    # Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(Z[:, 0], Z[:, 1], alpha=0.8)
    
    for (x, y), lab in zip(Z, labels):
        plt.annotate(lab, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8, alpha=0.9)

    plt.title("Shared Latent Space of Clean Audio Clippings")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()
    plt.show()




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
    
    embed_and_plot()  

if __name__ == "__main__":
    main()
