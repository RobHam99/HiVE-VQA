import argparse
import os
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from hive_vqa.dataset import UGCVQADataset
from hive_vqa.model import build_model

from hive_vqa.utils.config import load_config
from hive_vqa.utils.evaluation import calculate_metrics, print_metrics
from hive_vqa.utils.plotting import plot_predictions
from hive_vqa.utils.seeds import seed_everything


def write_metrics_to_file(metrics, output_path):
    with open(output_path, 'w') as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value:.4f}\n")


@torch.no_grad()
def validate(cfg, model, dataloader, device):
    model.eval()
    y_pred, y_true, video_names = [], [], []

    for videos, mos, video_name in tqdm(dataloader, desc="Validating", unit='batch', leave=False):
        videos = videos.to(device, non_blocking=True)
        mos = mos.to(device, non_blocking=True)

        preds = model(videos)
        y_pred.extend(preds.cpu().numpy())
        y_true.extend(mos.cpu().numpy())
        video_names.extend(video_name)

    return y_pred, y_true, video_names


def main(cfg):
    seed_everything(cfg.seed)
    test_sets = cfg.inference.test_sets
    print(f"[*] Evaluating on {len(test_sets)} test set(s): {', '.join(test_sets)}")

    results_dir = cfg.inference.results_dir
    os.makedirs(results_dir, exist_ok=True)

    ckpt_path = cfg.inference.checkpoint
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Initializing {cfg.model.type} model...")
    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    
    for name, metadata_path in test_sets.items():
        results_path = os.path.join(results_dir, f"{name}_metrics.txt")
        dataset = UGCVQADataset(
            metadata_path=metadata_path,
            yuv=cfg.data.get('yuv', False),
            yuv_format=cfg.data.get('yuv_format'),
            img_size=cfg.data.img_size,
            num_frames=cfg.data.num_frames,
            sampling_mode=cfg.data.sampling_mode,
            spatial_sampling_mode=cfg.data.spatial_sampling_mode,
            f_t=cfg.data.f_t,
            fsize_h=cfg.data.fsize_h,
            fsize_w=cfg.data.fsize_w,
            fragments_random=cfg.data.fragments_random,  # true in the paper configs
            augmentation_probability=None
        )
        loader = DataLoader(
            dataset,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=cfg.training.num_workers,
            pin_memory=True,
        )

        y_pred, y_true, video_names = validate(cfg, model, loader, device)
        metrics = calculate_metrics(y_pred, y_true)

        print(f"Test Metrics for {name} ({metadata_path}):")
        print_metrics(metrics)
        write_metrics_to_file(metrics, results_path)

        df = dataset.df.copy()
        for prediction, score, video_name in zip(y_pred, y_true, video_names):
            df.loc[df['dis_path'] == video_name, 'pred'] = prediction
        df.to_csv(results_path.replace('.txt', '.csv'), index=False)

        plot_predictions(y_true, y_pred, results_path.replace('.txt', '.png'))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    cfg = load_config(args.config)
    main(cfg)