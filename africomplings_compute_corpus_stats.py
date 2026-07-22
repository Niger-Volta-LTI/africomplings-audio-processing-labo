import argparse
import csv
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyloudnorm as pyln
import seaborn as sns
import soundfile as sf


def compute_audio_stats(audio_dir, output_tsv):
    """Compute loudness and duration for all *.wav files in audio_dir."""

    wav_files = sorted(
        glob.glob(os.path.join(audio_dir, "**", "*.wav"), recursive=True)
    )

    if not wav_files:
        print(f"No .wav files found in {audio_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(wav_files)} .wav files in {audio_dir}")

    meter = None
    current_sr = None
    results = []

    for i, audio_file_path in enumerate(wav_files, 1):
        filename = os.path.basename(audio_file_path)

        try:
            audio_samples, samplerate = sf.read(audio_file_path)

            if samplerate != current_sr:
                meter = pyln.Meter(samplerate)
                current_sr = samplerate

            loudness = meter.integrated_loudness(audio_samples)
            duration = len(audio_samples) / samplerate
            rms = np.sqrt(np.mean(audio_samples ** 2))

        except Exception as e:
            print(f"  ERROR processing {filename}: {e}", file=sys.stderr)
            continue

        results.append([filename, samplerate, loudness, duration, rms])

        if i % 100 == 0 or i == len(wav_files):
            print(f"  Processed {i}/{len(wav_files)} files")

    with open(output_tsv, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["Filename", "Sample_Rate", "Loudness_LUFS", "Duration_s", "RMS_energy"])
        writer.writerows(results)

    print(f"\nWrote {len(results)} rows to {output_tsv}")
    return results


def print_corpus_summary(tsv_path):
    """Print corpus-level summary statistics from a TSV file."""

    df = pd.read_csv(tsv_path, sep="\t")

    total_duration_s = df["Duration_s"].sum()
    hours, remainder = divmod(total_duration_s, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"\n--- Corpus Statistics ({len(df)} files) ---")
    print(f"Sample Rate  : {df['Sample_Rate'].iloc[0]} Hz")
    print(f"Total Duration: {hours:.0f}h {minutes:.0f}m {seconds:.1f}s ({total_duration_s:.1f}s)")

    print(f"\nPer-file stats:")
    print(f"Duration   : mean={df['Duration_s'].mean():.3f}s, "
          f"std={df['Duration_s'].std():.3f}s, "
          f"min={df['Duration_s'].min():.3f}s, "
          f"max={df['Duration_s'].max():.3f}s")
    print(f"Loudness   : mean={df['Loudness_LUFS'].mean():.2f} LUFS, "
          f"std={df['Loudness_LUFS'].std():.2f} LUFS, "
          f"min={df['Loudness_LUFS'].min():.2f} LUFS, "
          f"max={df['Loudness_LUFS'].max():.2f} LUFS")
    print(f"RMS energy : mean={df['RMS_energy'].mean():.6f}, "
          f"std={df['RMS_energy'].std():.6f}, "
          f"min={df['RMS_energy'].min():.6f}, "
          f"max={df['RMS_energy'].max():.6f}")


def plot_stats(tsv_path):
    """Read a TSV and plot histograms for loudness, duration, and RMS."""

    df = pd.read_csv(tsv_path, sep="\t")

    sns.set_style("darkgrid")
    base = os.path.splitext(tsv_path)[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Duration histogram
    ax = axes[0, 0]
    sns.histplot(data=df, x="Duration_s", bins=50, kde=True, ax=ax)
    ax.set_xlabel("Duration (seconds)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Duration Distribution ({len(df)} files)", fontsize=14)

    # Loudness histogram
    ax = axes[0, 1]
    sns.histplot(data=df, x="Loudness_LUFS", bins=50, kde=True, ax=ax)
    ax.set_xlabel("Loudness (LUFS)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Loudness Distribution ({len(df)} files)", fontsize=14)

    # RMS energy histogram
    ax = axes[1, 0]
    sns.histplot(data=df, x="RMS_energy", bins=50, kde=True, ax=ax)
    ax.set_xlabel("RMS Energy", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"RMS Energy Distribution ({len(df)} files)", fontsize=14)

    # Loudness vs RMS scatter
    ax = axes[1, 1]
    sns.scatterplot(data=df, x="Loudness_LUFS", y="RMS_energy", ax=ax, alpha=0.6, s=20)
    ax.set_xlabel("Loudness (LUFS)", fontsize=12)
    ax.set_ylabel("RMS Energy", fontsize=12)
    ax.set_title("Loudness vs RMS Energy", fontsize=14)

    plt.tight_layout()
    plot_path = base + "_stats.png"
    plt.savefig(plot_path, dpi=150)
    print(f"\nSaved combined plot to {plot_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Compute corpus audio statistics (loudness, duration, RMS) and plot distributions."
    )
    parser.add_argument("-d", "--audio-dir", default=os.getcwd() + "/audio",
        help="Directory containing *.wav files (scanned recursively).",
        required=False,
    )
    parser.add_argument(
        "-o", "--output",
        default="corpus_stats.tsv",
        help="Output TSV file path (default: corpus_stats.tsv).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip plotting and only write the TSV.",
    )

    args = parser.parse_args()

    if not os.path.isdir(args.audio_dir):
        print(f"Error: {args.audio_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    compute_audio_stats(args.audio_dir, args.output)
    print_corpus_summary(args.output)

    if not args.no_plot:
        plot_stats(args.output)


if __name__ == "__main__":
    main()
