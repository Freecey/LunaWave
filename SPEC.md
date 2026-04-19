# LunaWave — Specification Technique

## 1. Project Overview

**LunaWave** is an audio visualization toolkit designed for generating beautiful spectrogram and waveform visualizations from audio files. Built for personal use by Luna, with a focus on aesthetics and functionality for AI music distribution workflows.

---

## 2. Core Functionality

### 2.1 Spectrogram Generation (`src/spectrogram.py`)
- Load audio files (mp3, wav, flac, ogg, m4a) using `librosa`
- Compute Short-Time Fourier Transform (STFT) using `scipy.signal`
- Generate mel-spectrograms with configurable parameters
- Export as PNG with dark Luna theme color palette

**Key Parameters:**
- `n_fft`: FFT window size (default: 2048)
- `hop_length`: Hop length for STFT (default: 512)
- `n_mels`: Number of mel bands (default: 128)
- `fmin`: Minimum frequency (default: 0 Hz)
- `fmax`: Maximum frequency (default: 22050 Hz)

### 2.2 Waveform Visualization (`src/waveform.py`)
- Load audio files using `librosa`
- Generate waveform plot with amplitude over time
- Overlay RMS energy envelope
- Export as PNG with Luna's dark aesthetic

### 2.3 Audio Feature Extraction (`src/audio_features.py`)
- **Tempo (BPM)** — Beat tracking using librosa
- **Key** — Pitch class profile analysis
- **Energy** — RMS energy computation
- **Mood** — Classification based on energy/tempo/dynamic range
  - Categories: `energetic`, `calm`, `dark`, `euphoric`, `melancholic`

### 2.4 Styled Visualizer (`src/visualizer.py`)
- Global dark theme (background: #0d1117)
- Luna signature colors: purple gradient (#7B2CBF, #9D4EDD, #C77DFF)
- Configurable colormaps for spectrograms
- Fonts and styling for publication-quality output

### 2.5 CLI Interface (`src/cli.py`)
Built with `rich` and `click`, commands:
- `spectrogram <file>` — Generate spectrogram visualization
- `waveform <file>` — Generate waveform visualization
- `features <file>` — Extract and display audio features
- `generate <file> <type>` — Generate specific visualization type
- `batch <directory>` — Batch process all audio files in directory

---

## 3. File Structure

```
lunawave/
├── src/
│   ├── __init__.py
│   ├── spectrogram.py
│   ├── waveform.py
│   ├── audio_features.py
│   ├── visualizer.py
│   └── cli.py
├── tests/
│   └── test_lunawave.py
├── data/
│   └── sample_audio/
│       └── README.md
├── notebooks/
│   └── audio_exploration.ipynb
├── requirements.txt
├── .gitignore
├── README.md
└── SPEC.md
```

---

## 4. Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | latest | Numerical computing |
| matplotlib | latest | Visualization |
| scipy | latest | Signal processing |
| Pillow | latest | Image handling |
| rich | latest | Rich CLI output |
| click | latest | CLI framework |
| pytest | latest | Testing |
| librosa | latest | Audio analysis |

---

## 5. Color Palette (Luna's Aesthetic)

| Name | Hex | Usage |
|------|-----|-------|
| Deep Space | #0d1117 | Background |
| Dark Purple | #161b22 | Secondary BG |
| Luna Purple | #7B2CBF | Primary accent |
| Bright Purple | #9D4EDD | Secondary accent |
| Lavender | #C77DFF | Highlights |
| Soft White | #e6edf3 | Text |

---

## 6. Supported Formats

- MP3 (.mp3)
- WAV (.wav)
- FLAC (.flac)
- OGG (.ogg)
- M4A (.m4a)
- AIFF (.aiff, .aif)

---

## 7. Output Formats

- PNG images (high resolution 300 DPI)
- Console output via Rich formatting
- JSON export for features (optional)

---

## 8. Testing

Unit tests cover:
- Audio loading functionality
- Spectrogram computation shape
- Waveform generation
- Feature extraction accuracy
- CLI command execution

---

## 9. Author

*Luna for Luna* 💜

Created for Cey's AI music distribution work.
