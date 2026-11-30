"""
Creates metadata.csv for YouTube-UGC from the official MOS spreadsheet:
    <root>/<labels>           (default: original_videos_MOS_for_YouTube_UGC_dataset.xlsx, sheet "MOS")
    <videos_dir>/<vid>*.mp4   (e.g. Animation_1080P-01b3_crf_10_ss_00_t_20.0.mp4)
Only rated videos found on disk are kept. Reading .xlsx needs openpyxl.
"""
import argparse
import glob
import os
import pandas as pd


def find_video(videos_dir, vid):
    matches = glob.glob(os.path.join(videos_dir, f'{glob.escape(vid)}*.mp4'))
    if len(matches) > 1:
        raise ValueError(f"More than one video matches '{vid}': {matches}")
    return matches[0] if matches else os.path.join(videos_dir, f'{vid}.mp4')


def save(df, output_path):
    missing = ~df['dis_path'].map(os.path.exists)
    if missing.any():
        print(f"[!] {missing.sum()} video(s) not found and skipped, e.g. {df.loc[missing, 'dis_path'].iloc[0]}")
    df = df[~missing]
    df.to_csv(output_path, index=False)
    print(f"[*] Saved {len(df)} videos to {output_path}")


def main(args):
    root = os.path.abspath(args.root)
    videos_dir = os.path.abspath(args.videos_dir or os.path.join(root, 'videos'))
    labels = pd.read_excel(os.path.join(root, args.labels), sheet_name='MOS')

    df = pd.DataFrame({
        'dis_path': [find_video(videos_dir, vid) for vid in labels['vid']],
        'mos': labels['MOS full'],
    })
    save(df, args.output or os.path.join(root, 'metadata.csv'))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True, help="YouTube-UGC dataset directory")
    parser.add_argument('--labels', type=str, default='original_videos_MOS_for_YouTube_UGC_dataset.xlsx',
                        help="MOS spreadsheet, relative to --root")
    parser.add_argument('--videos_dir', type=str, help="directory of the .mp4 files (default: <root>/videos)")
    parser.add_argument('--output', type=str, help="output CSV (default: <root>/metadata.csv)")
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
