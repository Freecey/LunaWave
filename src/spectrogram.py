"""
Spectrogram generation using scipy and numpy 💜
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
import librosa
import librosa.display
from pathlib import Path


def load_audio(audio_path):
    """Load audio file and return waveform."""
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    return y, sr


def compute_spectrogram(y, sr=22050, n_fft=2048, hop_length=512, n_mels=128, fmin=0, fmax=None):
    """
    Compute a mel-spectrogram from audio samples.
    
    Parameters
    ----------
    y : array
        Audio time series
    sr : int
        Sampling rate
    n_fft : int
        FFT window size
    hop_length : int
        Hop length for STFT
    n_mels : int
        Number of mel bands
    fmin : float
        Minimum frequency
    fmax : float
        Maximum frequency (defaults to sr/2)
    
    Returns
    -------
    S : array
        Mel spectrogram (dB-scale)
    freqs : array
        Frequency bins
    times : array
        Time bins
    """
    if fmax is None:
        fmax = sr // 2
    
    # Compute mel spectrogram using librosa
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    
    # Convert to dB scale
    S_db = librosa.power_to_db(S, ref=np.max)
    
    # Get frequency and time arrays
    freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=fmin, fmax=fmax)
    times = librosa.times_like(S, sr=sr, hop_length=hop_length)
    
    return S_db, freqs, times


def generate_spectrogram(audio_path, output_path=None, n_fft=2048, hop_length=512, 
                         n_mels=128, fmin=0, fmax=None, cmap='magma', dpi=150):
    """
    Generate and optionally save a spectrogram visualization.
    
    Parameters
    ----------
    audio_path : str or Path
        Path to audio file
    output_path : str or Path, optional
        Path to save output image
    n_fft : int
        FFT window size
    hop_length : int
        Hop length for STFT
    n_mels : int
        Number of mel bands
    fmin : float
        Minimum frequency
    fmax : float
        Maximum frequency
    cmap : str
        Colormap for spectrogram
    dpi : int
        DPI for output image
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure
    """
    # Load audio
    y, sr = load_audio(audio_path)
    
    # Compute spectrogram
    S_db, freqs, times = compute_spectrogram(
        y, sr, n_fft=n_fft, hop_length=hop_length, 
        n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    
    # Create figure with dark background
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')
    
    # Display spectrogram
    img = librosa.display.specshow(
        S_db, sr=sr, hop_length=hop_length,
        x_axis='time', y_axis='mel', ax=ax,
        cmap=cmap, fmin=fmin, fmax=fmax or sr//2
    )
    
    # Styling
    ax.set_title(f'🌊 Spectrogram — {Path(audio_path).name}', color='#e6edf3', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (s)', color='#e6edf3')
    ax.set_ylabel('Frequency (Hz)', color='#e6edf3')
    ax.tick_params(colors='#e6edf3')
    for spine in ax.spines.values():
        spine.set_color('#30363d')
    
    # Colorbar
    cbar = fig.colorbar(img, ax=ax, format='%+2.0f dB')
    cbar.ax.yaxis.set_tick_params(color='#e6edf3')
    cbar.ax.set_ylabel('Amplitude (dB)', color='#e6edf3', fontsize=10)
    
    plt.tight_layout()
    
    # Save if output path provided
    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight', 
                   facecolor='#0d1117', edgecolor='none')
        print(f"💾 Spectrogram saved: {output_path}")
    
    return fig


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        generate_spectrogram(sys.argv[1])
        plt.show()
