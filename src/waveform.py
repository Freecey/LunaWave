"""
Waveform visualization 💜
"""

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from pathlib import Path


def load_audio(audio_path):
    """Load audio file and return waveform."""
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    return y, sr


def compute_rms(y, hop_length=512):
    """Compute RMS energy for waveform envelope."""
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    return rms


def generate_waveform(audio_path, output_path=None, hop_length=512, 
                       show_rms=True, color='#C77DFF', dpi=150):
    """
    Generate waveform visualization.
    
    Parameters
    ----------
    audio_path : str or Path
        Path to audio file
    output_path : str or Path, optional
        Path to save output image
    hop_length : int
        Hop length for RMS computation
    show_rms : bool
        Whether to overlay RMS envelope
    color : str
        Waveform color
    dpi : int
        DPI for output image
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure
    """
    # Load audio
    y, sr = load_audio(audio_path)
    
    # Compute RMS
    rms = compute_rms(y, hop_length=hop_length)
    times = librosa.times_like(y, sr=sr, hop_length=1)
    rms_times = librosa.times_like(rms, sr=sr, hop_length=hop_length)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')
    
    # Plot waveform
    ax.plot(times, y, color=color, alpha=0.6, linewidth=0.5, label='Waveform')
    
    # Overlay RMS if requested
    if show_rms:
        ax.plot(rms_times, rms, color='#9D4EDD', linewidth=2, label='RMS Energy', alpha=0.8)
        ax.fill_between(rms_times, -rms, rms, color='#7B2CBF', alpha=0.15)
    
    # Styling
    ax.set_title(f'🎵 Waveform — {Path(audio_path).name}', color='#e6edf3', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (s)', color='#e6edf3')
    ax.set_ylabel('Amplitude', color='#e6edf3')
    ax.tick_params(colors='#e6edf3')
    ax.set_xlim(0, times[-1])
    ax.set_ylim(-1, 1)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3')
    
    for spine in ax.spines.values():
        spine.set_color('#30363d')
    
    plt.tight_layout()
    
    # Save if output path provided
    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight',
                   facecolor='#0d1117', edgecolor='none')
        print(f"💾 Waveform saved: {output_path}")
    
    return fig


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        generate_waveform(sys.argv[1])
        plt.show()
