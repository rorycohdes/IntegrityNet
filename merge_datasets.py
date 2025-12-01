"""
Merge multiple dataset files into one final dataset for LSTM training.
"""
import pandas as pd
import os

# Files to merge
files = [
    'dataset/lstm_dataset_20251128_182107.csv',
    'dataset/lstm_dataset_20251128_183447.csv'
]

print("=" * 60)
print("MERGING DATASETS")
print("=" * 60)

# Load and display info for each
dfs = []
for f in files:
    df = pd.read_csv(f)
    dfs.append(df)
    print(f"\n{f}:")
    print(f"  Total frames: {len(df)}")
    print(f"  Label 0 (normal): {(df['label'] == 0).sum()}")
    print(f"  Label 1 (cheating): {(df['label'] == 1).sum()}")

# Combine all dataframes
combined = pd.concat(dfs, ignore_index=True)

# Reset frame_id to be sequential
combined['frame_id'] = range(len(combined))

# Summary
print("\n" + "=" * 60)
print("COMBINED DATASET")
print("=" * 60)
print(f"Total frames: {len(combined)}")
print(f"Label 0 (normal): {(combined['label'] == 0).sum()} ({100*(combined['label'] == 0).sum()/len(combined):.1f}%)")
print(f"Label 1 (cheating): {(combined['label'] == 1).sum()} ({100*(combined['label'] == 1).sum()/len(combined):.1f}%)")

# Possible sequences (with sequence_length=30)
seq_length = 30
n_sequences = len(combined) - seq_length + 1
print(f"\nPossible sequences (length={seq_length}): {n_sequences}")

# Save
output_file = 'dataset/final_dataset.csv'
combined.to_csv(output_file, index=False)
print(f"\nSaved to: {output_file}")
print("=" * 60)

