"""
Creates metadata.csv for LIVE-VQC from the official files:
    <root>/data.mat           (video_list, mos)
    <videos_dir>/A001.mp4, ...
"""
import argparse
import os
import pandas as pd
from scipy.io import loadmat


def save(df, output_path):
    missing = ~df['dis_path'].map(os.path.exists)
    if missing.any():
        print(f"[!] {missing.sum()} video(s) not found and skipped, e.g. {df.loc[missing, 'dis_path'].iloc[0]}")
    df = df[~missing]
    df.to_csv(output_path, index=False)
    print(f"[*] Saved {len(df)} videos to {output_path}")


def main(args):
    root = os.path.abspath(args.root)
    videos_dir = os.path.abspath(args.videos_dir or os.path.join(root, 'Video'))
    data = loadmat(os.path.join(root, 'data.mat'))

    df = pd.DataFrame({
        'dis_path': [os.path.join(videos_dir, name[0]) for name in data['video_list'].flatten()],
        'mos': data['mos'].flatten(),
    })
    save(df, args.output or os.path.join(root, 'metadata.csv'))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True, help="LIVE-VQC dataset directory (containing data.mat)")
    parser.add_argument('--videos_dir', type=str, help="directory of the .mp4 files (default: <root>/Video)")
    parser.add_argument('--output', type=str, help="output CSV (default: <root>/metadata.csv)")
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
