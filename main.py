#!/usr/bin/env python3
"""
Simple Silence Removal Pipeline
Removes silence from audio files, keeps only non-silent segments.

Usage: python silence_removal.py input.wav output.wav
"""

import sys
import numpy as np
import librosa
import soundfile as sf
import argparse
from pathlib import Path


def remove_silence(audio, threshold=0.01, frame_length=2048, hop_length=512):
   
    
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    
   
    rms_normalized = rms / (np.max(rms) + 1e-8)
    speech_frames = rms_normalized > threshold
    
    
    speech_samples = []
    for i in range(len(speech_frames)):
        if speech_frames[i]:
            start = i * hop_length
            end = min(start + frame_length, len(audio))
            speech_samples.extend(range(start, end))
    
   
    if speech_samples:
        speech_samples = sorted(set(speech_samples))
        cleaned_audio = audio[speech_samples]
    else:
        
        cleaned_audio = audio
    
    return cleaned_audio


def process_audio(input_path, output_path, threshold=0.01):
    
    
    
    audio, sr = librosa.load(input_path, sr=None, mono=True)
    
    original_duration = len(audio) / sr
    print(f"Original: {original_duration:.2f}s")
    
    
    cleaned_audio = remove_silence(audio, threshold=threshold)
    
    final_duration = len(cleaned_audio) / sr
    removed_percent = (1 - final_duration / original_duration) * 100
    
    print(f"Final: {final_duration:.2f}s ({removed_percent:.1f}% removed)")
    
   
    sf.write(output_path, cleaned_audio, sr)


def main():
    
    input_file = "input.mp3"
    output_file = "output/cleaned.wav"
    threshold = 0.01
    
    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: {input_file} not found")
        sys.exit(1)
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        process_audio(input_path, output_path, threshold)
        print("Done!")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()