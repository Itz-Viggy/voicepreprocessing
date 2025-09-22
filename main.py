import os
import librosa
import numpy as np
import soundfile as sf
import glob
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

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

# ======= Feature Weighting Algorithm =======
class FeatureWeighter:
    """
    Simple algorithm to weigh good vs bad features in latent vectors.
    """
    
    def __init__(self, quality_threshold=0.5):
        self.quality_threshold = quality_threshold
        self.feature_weights = None
        
    def compute_quality_score(self, audio_segment, sr=SR):
        """Compute a single quality score for audio segment."""
        # Signal-to-noise ratio
        signal_power = np.mean(audio_segment ** 2)
        noise_floor = np.percentile(np.abs(audio_segment), 10)
        snr = 10 * np.log10(signal_power / (noise_floor ** 2 + 1e-8))
        
        # Spectral centroid (brightness)
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio_segment, sr=sr)[0])
        
        # Combine metrics into single quality score
        quality_score = (np.clip(snr / 20.0, 0, 1) + np.clip(spectral_centroid / 4000.0, 0, 1)) / 2
        return quality_score
    
    def weight_features(self, latent_vector, audio_segment=None, sr=SR):
        """Apply quality-based weighting to latent vector."""
        if audio_segment is not None:
            quality_score = self.compute_quality_score(audio_segment, sr)
            
            # Create weights based on quality
            if quality_score > self.quality_threshold:
                # Good quality: amplify features
                weights = np.ones(len(latent_vector)) * (1.0 + quality_score)
            else:
                # Poor quality: suppress features
                weights = np.ones(len(latent_vector)) * quality_score
        else:
            # No audio segment: use uniform weights
            weights = np.ones(len(latent_vector))
        
        # Apply weights
        weighted_vector = latent_vector * weights
        
        return weighted_vector, weights
    
    def filter_by_quality(self, latent_vectors, audio_segments=None, sr=SR):
        """Filter vectors based on quality threshold."""
        if audio_segments is None:
            return latent_vectors, np.ones(len(latent_vectors), dtype=bool)
        
        quality_scores = [self.compute_quality_score(seg, sr) for seg in audio_segments]
        good_indices = np.array(quality_scores) >= self.quality_threshold
        
        return latent_vectors[good_indices], good_indices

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

def embed_and_plot(processed_dir=OUTPUT_DIR, per_segment=True, reducer="pca", use_weighting=True):
    """Enhanced embedding with simple feature weighting."""
    
    # Initialize feature weighter
    weighter = FeatureWeighter(quality_threshold=0.5)
    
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
    weighted_vectors = []
    labels = []
    audio_segments = []
    quality_scores = []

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
                audio_segments.append(seg)
                labels.append(f"{base}_seg{idx}")
                
                # Apply feature weighting if enabled
                if use_weighting:
                    weighted_v, weights = weighter.weight_features(v, seg, SR)
                    weighted_vectors.append(weighted_v)
                    quality_scores.append(weighter.compute_quality_score(seg, SR))
        else:
            # One embedding per file
            v = audio_to_latent(y)
            vectors.append(v)
            audio_segments.append(y)
            labels.append(base)
            
            # Apply feature weighting if enabled
            if use_weighting:
                weighted_v, weights = weighter.weight_features(v, y, SR)
                weighted_vectors.append(weighted_v)
                quality_scores.append(weighter.compute_quality_score(y, SR))

    if len(vectors) < 2:
        print("Not enough embeddings to plot (need at least 2).")
        return

    # Choose vectors for visualization
    if use_weighting and weighted_vectors:
        X = np.stack(weighted_vectors, axis=0)
        plot_title = "Weighted Latent Space"
    else:
        X = np.stack(vectors, axis=0)
        plot_title = "Original Latent Space"

    # Dimensionality reduction to 2D
    if reducer.lower() == "tsne":
        reducer_model = TSNE(n_components=2, init="pca", learning_rate="auto", 
                           perplexity=min(30, max(5, len(X)//4)), n_iter=1000)
        Z = reducer_model.fit_transform(X)
    else:
        reducer_model = PCA(n_components=2, random_state=0)
        Z = reducer_model.fit_transform(X)

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Basic scatter plot
    axes[0].scatter(Z[:, 0], Z[:, 1], alpha=0.8)
    axes[0].set_title(plot_title)
    axes[0].set_xlabel("Component 1")
    axes[0].set_ylabel("Component 2")
    
    # Plot 2: Quality-based coloring (if weighting enabled)
    if use_weighting and quality_scores:
        scatter = axes[1].scatter(Z[:, 0], Z[:, 1], c=quality_scores, cmap='viridis', alpha=0.8)
        axes[1].set_title("Quality-Based Coloring")
        axes[1].set_xlabel("Component 1")
        axes[1].set_ylabel("Component 2")
        plt.colorbar(scatter, ax=axes[1], label='Quality Score')
    else:
        axes[1].scatter(Z[:, 0], Z[:, 1], alpha=0.8)
        axes[1].set_title("Latent Space")
        axes[1].set_xlabel("Component 1")
        axes[1].set_ylabel("Component 2")
    
    plt.tight_layout()
    plt.show()
    
    # Print quality statistics
    if use_weighting and quality_scores:
        print(f"\n=== Quality Analysis ===")
        print(f"Average Quality: {np.mean(quality_scores):.3f}")
        print(f"High Quality (>0.7): {sum(1 for s in quality_scores if s > 0.7)}/{len(quality_scores)}")
        print(f"Low Quality (<0.3): {sum(1 for s in quality_scores if s < 0.3)}/{len(quality_scores)}")
    
    return weighter if use_weighting else None

def compute_file_quality_score(audio_path, weighter):
    """
    Compute overall quality score for a processed audio file.
    Returns value between 0-1 where 0=poor quality, 1=excellent quality.
    """
    try:
        # Load the processed audio
        audio, _ = librosa.load(audio_path, sr=SR, mono=True)
        
        # Segment the audio and compute quality for each segment
        seg_len = int(SEGMENT_SEC * SR)
        quality_scores = []
        
        for start, end in segment_bounds(len(audio), seg_len):
            seg = audio[start:min(end, len(audio))]
            if len(seg) > 0:
                score = weighter.compute_quality_score(seg, SR)
                quality_scores.append(score)
        
        # Return average quality score across all segments
        if quality_scores:
            return np.mean(quality_scores)
        else:
            return 0.0
            
    except Exception as e:
        print(f"Error computing quality for {audio_path}: {e}")
        return 0.0

# ...existing code...

def main():
    exts = {".wav", ".mp3"}
    files = [f for f in os.listdir(INPUT_DIR) if os.path.splitext(f.lower())[1] in exts]

    if not files:
        print(f"No audio files found in '{INPUT_DIR}'. Supported: {sorted(exts)}")
        return

    # Initialize quality scorer
    weighter = FeatureWeighter(quality_threshold=0.5)
    
    for fname in files:
        in_path = os.path.join(INPUT_DIR, fname)
        try:
            out_path = process_file(in_path, OUTPUT_DIR)
            print(f"{fname} -> {out_path}")
            
            # Compute and output quality score (0-1 scale)
            quality_score = compute_file_quality_score(out_path, weighter)
            print(f"Quality Score: {quality_score:.3f} (0=poor, 1=excellent)")
            
        except Exception as e:
            print(f"{fname}: {e}")
    
    # Run embedding with feature weighting
    weighter_result = embed_and_plot(use_weighting=True)

if __name__ == "__main__":
    main()
