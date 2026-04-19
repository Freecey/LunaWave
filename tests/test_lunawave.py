"""
LunaWave unit tests 💜
"""

import pytest
import numpy as np
from pathlib import Path
import sys
import os

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from spectrogram import compute_spectrogram, load_audio
from waveform import compute_rms
from audio_features import extract_tempo, extract_key, extract_energy, extract_mood
from visualizer import LunaStyle


class TestSpectrogram:
    """Tests for spectrogram functionality."""
    
    def test_compute_spectrogram_shape(self):
        """Test that spectrogram computation returns expected shape."""
        # Create synthetic audio signal
        sr = 22050
        duration = 1  # second
        frequency = 440  # Hz (A4 note)
        t = np.linspace(0, duration, int(sr * duration))
        y = np.sin(2 * np.pi * frequency * t)
        
        S_db, freqs, times = compute_spectrogram(y, sr=sr, n_fft=2048, hop_length=512)
        
        assert S_db is not None
        assert len(freqs) > 0
        assert len(times) > 0
        assert S_db.shape[0] > 0  # n_mels
        assert S_db.shape[1] > 0  # time frames
    
    def test_spectrogram_output_is_db(self):
        """Test that spectrogram is in dB scale."""
        sr = 22050
        duration = 1
        t = np.linspace(0, duration, int(sr * duration))
        y = np.sin(2 * np.pi * 440 * t)
        
        S_db, _, _ = compute_spectrogram(y, sr=sr)
        
        # dB values should be <= 0 (log scale)
        assert np.max(S_db) <= 0


class TestWaveform:
    """Tests for waveform functionality."""
    
    def test_compute_rms(self):
        """Test RMS computation."""
        sr = 22050
        duration = 1
        t = np.linspace(0, duration, int(sr * duration))
        y = np.sin(2 * np.pi * 440 * t)
        
        rms = compute_rms(y, hop_length=512)
        
        assert rms is not None
        assert len(rms) > 0
        assert np.all(rms >= 0)  # RMS should be non-negative


class TestAudioFeatures:
    """Tests for audio feature extraction."""
    
    def test_extract_energy(self):
        """Test energy extraction."""
        sr = 22050
        duration = 1
        t = np.linspace(0, duration, int(sr * duration))
        y = np.sin(2 * np.pi * 440 * t) * 0.5  # Lower amplitude
        
        mean_energy, max_energy = extract_energy(y)
        
        assert mean_energy >= 0
        assert max_energy >= 0
        assert max_energy >= mean_energy
    
    def test_extract_tempo_synthetic(self):
        """Test tempo extraction on synthetic signal."""
        sr = 22050
        duration = 5  # Longer duration for beat tracking
        t = np.linspace(0, duration, int(sr * duration))
        
        # Create a simple beat-like pattern
        y = np.zeros(int(sr * duration))
        beat_interval = int(sr * 0.5)  # 120 BPM
        for i in range(0, len(y), beat_interval):
            y[i:i+1000] = 1.0
        
        tempo = extract_tempo(y, sr)
        
        assert tempo > 0
        assert 60 <= tempo <= 200  # Reasonable BPM range
    
    def test_extract_key(self):
        """Test key extraction."""
        sr = 22050
        duration = 2
        t = np.linspace(0, duration, int(sr * duration))
        
        # C major chord (C, E, G)
        y = (np.sin(2 * np.pi * 261.63 * t) +  # C4
             np.sin(2 * np.pi * 329.63 * t) +  # E4
             np.sin(2 * np.pi * 392.00 * t))   # G4
        
        key = extract_key(y, sr)
        
        assert key is not None
        assert len(key) > 0
    
    def test_extract_mood(self):
        """Test mood classification."""
        sr = 22050
        duration = 3
        t = np.linspace(0, duration, int(sr * duration))
        
        # Energetic signal
        y = np.random.randn(int(sr * duration)) * 0.5
        
        mood = extract_mood(y, sr)
        
        assert mood is not None
        valid_moods = {'energetic', 'calm', 'dark', 'euphoric', 'melancholic', 'vibrant', 'neutral'}
        assert mood in valid_moods


class TestVisualizer:
    """Tests for visualizer styling."""
    
    def test_luna_colors(self):
        """Test Luna's color palette."""
        assert LunaStyle.DEEP_SPACE == '#0d1117'
        assert LunaStyle.LUNA_PURPLE == '#7B2CBF'
        assert LunaStyle.BRIGHT_PURPLE == '#9D4EDD'
        assert LunaStyle.LAVENDER == '#C77DFF'
    
    def test_create_gradient_cmap(self):
        """Test gradient colormap creation."""
        cmap = LunaStyle.create_gradient_cmap('luna')
        assert cmap is not None
    
    def test_set_global_style(self):
        """Test global style application."""
        LunaStyle.set_global_style()
        import matplotlib.pyplot as plt
        assert plt.rcParams['figure.facecolor'] == LunaStyle.DEEP_SPACE


class TestIntegration:
    """Integration tests."""
    
    @pytest.mark.skipif(not Path("tests/sample.mp3").exists(), reason="Sample audio not found")
    def test_full_spectrogram_pipeline(self):
        """Test complete spectrogram generation pipeline."""
        from spectrogram import generate_spectrogram
        import tempfile
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            output_path = f.name
        
        try:
            fig = generate_spectrogram("tests/sample.mp3", output_path=output_path)
            assert Path(output_path).exists()
        finally:
            if Path(output_path).exists():
                os.unlink(output_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
