"""
Creates the LSVQ metadata files from the official labels:
    <root>/labels_train_test.csv  ->  metadata_train.csv, metadata_test.csv  (split by is_test)
    <root>/labels_test_1080p.csv  ->  metadata_1080p.csv
Videos are expected at <root>/<name>.mp4, e.g. <root>/yfcc-batch1/725.mp4.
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
    output_dir = args.output_dir or root

    labels = pd.read_csv(os.path.join(root, 'labels_train_test.csv'))
    splits = {
        'metadata_train.csv': labels[~labels['is_test']],
        'metadata_test.csv': labels[labels['is_test']],
        'metadata_1080p.csv': pd.read_csv(os.path.join(root, 'labels_test_1080p.csv')),
    }

    for filename, split in splits.items():
        df = pd.DataFrame({
            'dis_path': [os.path.join(root, f'{name}.mp4') for name in split['name']],
            'mos': split['mos'].values,
        })
        save(df, os.path.join(output_dir, filename))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True, help="LSVQ dataset directory")
    parser.add_argument('--output_dir', type=str, help="where to write the CSVs (default: <root>)")
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
