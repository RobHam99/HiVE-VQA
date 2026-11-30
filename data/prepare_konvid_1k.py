"""
Creates metadata.csv for KoNViD-1k from the official files:
    <root>/KoNViD_1k_metadata/KoNViD_1k_mos.csv
    <root>/KoNViD_1k_videos/<flickr_id>.mp4
"""
import argparse
import os
import pandas as pd


def save(df, output_path):
    missing = ~df['dis_path'].map(os.path.exists)
    if missing.any():
        print(f"[!] {missing.sum()} video(s) not found and skipped, e.g. {df.loc[missing, 'dis_path'].iloc[0]}")
    df = df[~missing]
    df.to_csv(output_path, index=False)
    print(f"[*] Saved {len(df)} videos to {output_path}")


def main(args):
    root = os.path.abspath(args.root)
    labels = pd.read_csv(os.path.join(root, 'KoNViD_1k_metadata', 'KoNViD_1k_mos.csv'))

    df = pd.DataFrame({
        'dis_path': [os.path.join(root, 'KoNViD_1k_videos', f'{i}.mp4') for i in labels['flickr_id']],
        'mos': labels['mos'],
    })
    save(df, args.output or os.path.join(root, 'metadata.csv'))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True, help="KoNViD-1k dataset directory")
    parser.add_argument('--output', type=str, help="output CSV (default: <root>/metadata.csv)")
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
