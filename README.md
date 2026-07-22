# africomplings_compute_corpus_stats.py

Compute audio statistics for a corpus of WAV files and generate summary plots.

## What it computes per file

| Column | Source | Description |
|--------|--------|-------------|
| `Filename` | — | Basename of the WAV file |
| `Sample_Rate` | `soundfile.read()` | Audio sample rate (Hz) |
| `Duration_s` | `len(samples) / sr` | Duration in seconds |
| `Loudness_LUFS` | `pyloudnorm.Meter.integrated_loudness()` | Integrated loudness (ITU-R BS.1770), primary metric |
| `RMS_energy` | `numpy.sqrt(mean(samples**2))` | Root-mean-square energy, secondary measure |

## Plots generated

- Duration histogram + KDE curve
- Loudness (LUFS) histogram + KDE curve
- RMS energy histogram + KDE curve
- Loudness vs RMS scatter plot

Each plot is saved as a PNG alongside the output TSV and displayed interactively.

## Usage

```bash
# Basic usage — scans current directory recursively for .wav files
python africomplings_compute_corpus_stats.py .

# Specify output file and skip plots
python africomplings_compute_corpus_stats.py /path/to/audio -o my_stats.tsv --no-plot
```

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `audio_dir` | Directory to scan for `.wav` files (recursive) | *(required)* |
| `-o, --output` | Output TSV file path | `corpus_stats.tsv` |
| `--no-plot` | Skip plotting, only write TSV | `False` |

## How it works

1. Recursively finds all `*.wav` files in the given directory
2. Reads each file with `soundfile`, computes integrated loudness via `pyloudnorm`, duration, and RMS energy
3. Writes a tab-separated CSV with one row per file
4. Prints summary statistics (mean / std / min / max) for all numeric columns
5. Generates and saves histogram + scatter plots using `seaborn` / `matplotlib`

## Dependencies

See `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```
