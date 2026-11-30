import argparse
import os
import shutil
import tempfile
import pandas as pd

import torch

from hive_vqa.dataset import UGCVQADataset
from hive_vqa.model import hive_vqa_b

from hive_vqa.utils.seeds import seed_everything


# Input settings of the released models (as in opt/hive_vqa.yaml and opt/hive_vqa_m.yaml).
# Both use a ViT-B encoder with features from layers [2, 5, 8, 11] and 32x32 fragments.
MODELS = {
    'hive_vqa': {'img_size': 384, 'num_frames': 32},
    'hive_vqa_m': {'img_size': 224, 'num_frames': 16},
}


@torch.no_grad()
def predict(model, dataset, device):
    model.eval()
    scores = []

    for idx in range(len(dataset)):
        video, _, _ = dataset[idx]
        video = video.unsqueeze(0).to(device)  # add batch dimension
        scores.append(model(video).item())

    return scores


def main(args):
    seed_everything(args.seed)
    video_paths = args.video
    missing = [p for p in video_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Video(s) not found: {missing}")

    # Raw .yuv files have no header, so their size and format come from the command line
    num_yuv = sum(p.lower().endswith('.yuv') for p in video_paths)
    if 0 < num_yuv < len(video_paths):
        raise ValueError("Mixing .yuv and other video files is not supported; run them separately.")
    yuv = num_yuv > 0
    if yuv and (args.width is None or args.height is None):
        raise ValueError("--width and --height are required for .yuv videos.")

    ckpt_path = args.checkpoint or os.path.join('checkpoints', f'{args.model}.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path} (see checkpoints/README.md)")
    print(f"[*] Predicting quality for {len(video_paths)} video(s)")

    settings = MODELS[args.model]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Initializing {args.model} model...")
    model = hive_vqa_b(
        img_size=settings['img_size'],
        num_frames=settings['num_frames'],
        custom_out_layers=[2, 5, 8, 11]
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.to(device)

    # UGCVQADataset reads a metadata CSV, so write the videos to a temporary one.
    # No MOS is needed for prediction, so it is left empty.
    tmp_dir = tempfile.mkdtemp(prefix="hivevqa_predict_")
    try:
        metadata_path = os.path.join(tmp_dir, "metadata.csv")
        df = pd.DataFrame({'dis_path': video_paths, 'mos': float('nan')})
        if yuv:
            df['width'] = args.width
            df['height'] = args.height
        df.to_csv(metadata_path, index=False)

        dataset = UGCVQADataset(
            metadata_path=metadata_path,
            yuv=yuv,
            yuv_format={
                'pixel_format': args.pixel_format,
                'bit_depth': args.bit_depth,
                'resolution': args.resolution,
                'full_range': args.full_range,
            },
            img_size=settings['img_size'],
            num_frames=settings['num_frames'],
            sampling_mode='fragments',
            spatial_sampling_mode=None,
            f_t=2,
            fsize_h=32,
            fsize_w=32,
            fragments_random=not args.deterministic,  # random fragments, as in the paper
            augmentation_probability=None
        )
        scores = predict(model, dataset, device)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Scores are relative (the model is trained with correlation-based losses),
    # so compare them between videos rather than reading them as MOS values.
    print("[*] Predicted quality scores (higher is better):")
    for video_path, score in zip(video_paths, scores):
        print(f"{score:.4f}  {video_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, nargs='+', required=True)
    parser.add_argument('--model', type=str, default='hive_vqa', choices=list(MODELS))
    parser.add_argument('--checkpoint', type=str, help="model weights (default: checkpoints/<model>.pth)")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deterministic', action='store_true',
                        help="use centred instead of random fragments, so a video's score does not depend on the seed")
    # Only used for raw .yuv videos
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--pixel_format', type=str, default='yuv420p', choices=['yuv420p', 'yuv422p', 'yuv444p'])
    parser.add_argument('--bit_depth', type=int, default=8, choices=[8, 10])
    parser.add_argument('--resolution', type=str, default='HD', choices=['UHD', 'HD', 'SD'],
                        help="colour matrix: UHD (BT.2020), HD (BT.709) or SD (BT.601)")
    parser.add_argument('--full_range', action='store_true', help="YUV uses full range (default: limited range)")
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
