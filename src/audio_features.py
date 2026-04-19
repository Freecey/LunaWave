"""
Audio feature extraction — tempo, key, energy, mood 💜
"""

import numpy as np
import librosa
from pathlib import Path


def extract_tempo(y, sr):
    """Extract tempo (BPM) from audio."""
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(tempo[0]) if hasattr(tempo, '__iter__') else float(tempo)


def extract_key(y, sr):
    """Extract musical key from audio using chroma features."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    
    # Sum chroma to get pitch class profile
    pitch_profile = np.sum(chroma, axis=1)
    
    # Map to key names
    key_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    
    # Find dominant pitch
    dominant_pitch = np.argmax(pitch_profile)
    key = key_names[dominant_pitch]
    
    # Simple mode detection (major/minor approximation)
    # Check interval structure to determine major vs minor
    major_intervals = [0, 4, 7]  # Major triad intervals
    minor_intervals = [0, 3, 7]  # Minor triad intervals
    
    # Get top 3 pitches
    top_pitches = np.argsort(pitch_profile)[-3:]
    
    # Determine mode based on intervals
    intervals = np.diff(sorted(top_pitches))
    if 4 in intervals or 5 in intervals:
        mode = "major"
    else:
        mode = "minor"
    
    return f"{key} {mode}"


def extract_energy(y):
    """Extract RMS energy from audio."""
    rms = librosa.feature.rms(y=y)[0]
    mean_energy = float(np.mean(rms))
    max_energy = float(np.max(rms))
    return mean_energy, max_energy


def extract_mood(y, sr):
    """
    Determine mood category based on audio features.
    
    Mood categories:
    - energetic: high energy, fast tempo
    - calm: low energy, moderate tempo
    - dark: low energy, minor key
    - euphoric: high energy, major key
    - melancholic: moderate energy, minor key
    """
    # Get features
    tempo = extract_tempo(y, sr)
    mean_energy, max_energy = extract_energy(y)
    key = extract_key(y, sr)
    
    # Normalize tempo (typically 60-200 BPM)
    tempo_norm = (tempo - 60) / (200 - 60)
    tempo_norm = max(0, min(1, tempo_norm))
    
    # Normalize energy
    energy_norm = min(mean_energy / 0.2, 1.0)  # 0.2 as rough max for normalization
    
    # Determine mood
    is_major = "major" in key.lower()
    is_fast = tempo_norm > 0.5
    is_high_energy = energy_norm > 0.5
    
    if is_high_energy and is_fast and is_major:
        mood = "energetic"
    elif is_high_energy and is_fast and not is_major:
        mood = "euphoric"
    elif not is_high_energy and not is_fast and not is_major:
        mood = "dark"
    elif not is_high_energy and not is_fast and is_major:
        mood = "calm"
    elif not is_high_energy and not is_major:
        mood = "melancholic"
    elif is_high_energy and not is_fast:
        mood = "vibrant"
    else:
        mood = "neutral"
    
    return mood


def extract_dynamic_range(y):
    """Calculate dynamic range (difference between max and RMS)."""
    rms = librosa.feature.rms(y=y)[0]
    max_val = np.max(y)
    rms_val = np.mean(rms)
    return float(max_val - rms_val)


def extract_features(audio_path):
    """
    Extract all audio features from a file.
    
    Parameters
    ----------
    audio_path : str or Path
        Path to audio file
    
    Returns
    -------
    dict
        Dictionary containing all extracted features
    """
    # Load audio
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    
    # Extract features
    tempo = extract_tempo(y, sr)
    key = extract_key(y, sr)
    mean_energy, max_energy = extract_energy(y)
    mood = extract_mood(y, sr)
    dynamic_range = extract_dynamic_range(y)
    
    # Duration
    duration = float(len(y) / sr)
    
    features = {
        "file": str(Path(audio_path).name),
        "duration_seconds": round(duration, 2),
        "tempo_bpm": round(tempo, 1),
        "key": key,
        "energy_mean": round(mean_energy, 4),
        "energy_max": round(max_energy, 4),
        "dynamic_range": round(dynamic_range, 4),
        "mood": mood,
        "sample_rate": sr,
    }
    
    return features


def print_features(features):
    """Print features in a nice format."""
    print("\n🎧 Audio Features")
    print("=" * 40)
    for key, value in features.items():
        if key == "mood":
            emoji = {
                "energetic": "⚡", "calm": "😌", "dark": "🌑",
                "euphoric": "✨", "melancholic": "😢", "vibrant": "🌈", "neutral": "🎵"
            }.get(value, "🎵")
            print(f"  {emoji} {key}: {value}")
        else:
            print(f"  🎵 {key}: {value}")
    print("=" * 40)


if __name__ == "__main__":
    import sys
    import json
    if len(sys.argv) > 1:
        features = extract_features(sys.argv[1])
        print_features(features)
