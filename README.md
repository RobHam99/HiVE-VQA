# HiVE-VQA

Official code for **HiVE-VQA: Hierarchical Interaction via Volumetric Embedding for Video Quality Assessment**, published at the *IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) 2027*. [[Paper]](https://arxiv.org/abs/2611.17146)

HiVE-VQA is a no-reference video quality assessment (VQA) model. It takes features from several layers of a frozen, pretrained V-JEPA 2.1 ViT encoder and fuses them with a lightweight spatio-temporal 3D convolutional head to predict a quality score. Videos are sampled as spatio-temporal fragments. The model is trained on LSVQ and evaluated on LSVQ (test and 1080p), KoNViD-1k and LIVE-VQC, with fine-tuning on KoNViD-1k, LIVE-VQC and YouTube-UGC.

<p align="center">
  <img src="assets/hive_vqa.png" alt="HiVE-VQA framework" width="100%">
</p>
<p align="center"><em>The framework of the proposed HiVE-VQA method.</em></p>

<p align="center">
  <img src="assets/pca.jpg" alt="PCA of V-JEPA 2.1 encoder features under different distortions" width="100%">
</p>
<p align="center"><em><strong>Representation of artifacts.</strong> We apply 4 synthetic distortions (blur, compression, darkening, super-resolution) to a source sequence, in order to determine if the encoder is able to <em>see</em> artifacts. We perform principal component analysis (PCA) on output features from the V-JEPA 2.1 encoder; the first three principal components are then mapped to the RGB channels.</em></p>

| Script | Purpose |
|---|---|
| `train.py` | Train HiVE-VQA on LSVQ |
| `finetune.py` | Fine-tune on a smaller dataset over repeated random splits |
| `evaluate.py` | Evaluate a checkpoint on one or more test sets |
| `predict.py` | Predict quality scores for your own videos |

Configs are in `opt/`, model weights go in [`checkpoints/`](checkpoints/README.md) and datasets in [`data/`](data/README.md).

## Installation

```bash
git clone https://github.com/RobHam99/HiVE-VQA.git
cd HiVE-VQA
conda create -n hive_vqa python=3.10
conda activate hive_vqa
pip install -r requirements.txt
```

Tested with: Python 3.10
All commands below are run from the repository root.

## Data

Download the datasets and create a metadata CSV for each split as described in [`data/README.md`](data/README.md). Then set the metadata paths in the config (`data.train_metadata` for training, `inference.test_sets` for evaluation, `data.metadata` for fine-tuning).

## Pretrained weights

Download the weights into `checkpoints/` (see [`checkpoints/README.md`](checkpoints/README.md)):

| Model | Config | Download |
|---|---|---|
| HiVE-VQA | `opt/hive_vqa.yaml` | [hive_vqa.pth](https://github.com/RobHam99/HiVE-VQA/releases/download/v1.0.0/hive_vqa.pth) |
| HiVE-VQA-m | `opt/hive_vqa_m.yaml` | [hive_vqa_m.pth](https://github.com/RobHam99/HiVE-VQA/releases/download/v1.0.0/hive_vqa_m.pth) |
| V-JEPA 2.1 ViT-B encoder (needed for training only) | | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) |

## Quick start

### Evaluate on benchmark datasets

List the test sets to evaluate in the `inference` section of the config (as `<name>: <metadata csv>`), then run:

```bash
python evaluate.py --config opt/hive_vqa.yaml
```

For each test set, the following are written to `inference.results_dir`:

| File | Contents |
|---|---|
| `<name>_metrics.txt` | SROCC, PLCC, KROCC and RMSE |
| `<name>_metrics.csv` | The metadata CSV with a `pred` column of per-video predictions |
| `<name>_metrics.png` | Scatter plot of predicted vs true MOS |

### Predict the quality of your own videos

```bash
python predict.py --video video1.mp4 video2.mp4
```

No config is needed. By default this uses HiVE-VQA with `checkpoints/hive_vqa.pth`:

| Option | Default | Description |
|---|---|---|
| `--model` | `hive_vqa` | `hive_vqa` or `hive_vqa_m` |
| `--checkpoint` | `checkpoints/<model>.pth` | Path to the model weights |
| `--seed` | `42` | Seed for the random fragment sampling |
| `--deterministic` | off | Use centred instead of random fragments, so a video's score does not depend on the seed or on the other videos in the call |

Scores are **relative**: the model is trained with correlation-based losses, so compare scores between videos rather than reading them as MOS values. For raw `.yuv` files see [Video file formats](#video-file-formats).

## Results

| Model | LSVQ-test (SROCC / PLCC) | LSVQ-1080p (SROCC / PLCC) | KoNViD-1k (SROCC / PLCC) | LIVE-VQC (SROCC / PLCC) |
|---|---|---|---|---|
| HiVE-VQA | 0.906 / 0.906 | 0.835 / 0.867 | 0.902 / 0.903 | 0.864 / 0.882 |
| HiVE-VQA-m | 0.891 / 0.891 | 0.819 / 0.850 | 0.880 / 0.881 | 0.835 / 0.860 |

Fine-tuned results:

| Model | KoNViD-1k (SROCC / PLCC) | LIVE-VQC (SROCC / PLCC) | YouTube-UGC (SROCC / PLCC) |
|---|---|---|---|
| HiVE-VQA | 0.921 / 0.925 | 0.910 / 0.926 | 0.894 / 0.899 |

## Training

Training needs the LSVQ training set and the pretrained V-JEPA 2.1 encoder. Set `data.train_metadata` and `model.encoder_path` in the config, then run:

```bash
python train.py --config opt/hive_vqa.yaml
```

The encoder is frozen and only the quality head is trained. Checkpoints are saved to `<logging.base_dir>/<logging.run_name>/`:

- Without a validation set (`data.val_metadata` empty, as in the paper configs): `model_<epoch>.pth` and `ema_<epoch>.pth` after every epoch. The released models are the EMA weights after the final epoch (`ema_19.pth`).
- With a validation set: `best.pth`, `best_ema.pth` and `last.pth`, with early stopping on validation SROCC.

A `training_settings.txt` with the full config is also saved. Logging uses [Weights & Biases](https://wandb.ai); set `logging.wandb_mode` to `online`, `offline` or `disabled`.

## Fine-tuning

`finetune.py` fine-tunes a trained HiVE-VQA checkpoint on a smaller dataset. The dataset is split at random into train / validation / test sets `num_splits` times; for each split the model is fine-tuned from the same checkpoint, and the test metrics from the epoch with the best validation SROCC are kept. The mean, median and standard deviation over splits are reported.

The configs used for the paper are in `opt/finetune/` (`konvid_1k.yaml`, `live_vqc.yaml`, `youtube_ugc.yaml`):

```bash
torchrun --nproc_per_node=4 finetune.py --config opt/finetune/konvid_1k.yaml
```

Key config fields:

| Field | Description |
|---|---|
| `data.metadata` | Metadata CSV of the whole dataset |
| `model.path` | HiVE-VQA checkpoint to fine-tune from |
| `training.num_splits` | Number of random splits |
| `training.train_ratio`, `training.val_ratio` | Split sizes; the rest is the test set |
| `training.trainable` | Parts of the model to fine-tune, e.g. `[head]` or `[encoder, head]` |
| `logging.save_dir` | Where `cross_split_summary.txt` is written |

## Single-GPU vs distributed training

`train.py` and `finetune.py` can run on a single GPU or across multiple GPUs with PyTorch DDP. The mode is set by the `distributed` flag in the `training` section of the config (it defaults to `false` if omitted):

```yaml
training:
  distributed: false    # true: multi-GPU with torchrun, false: single GPU with python
```

**Single GPU** (`distributed: false`):

```bash
python train.py --config opt/hive_vqa.yaml
```

**Multi-GPU** (`distributed: true`):

```bash
torchrun --nproc_per_node=4 train.py --config opt/hive_vqa.yaml
```

Set `--nproc_per_node` to the number of GPUs you want to use; the config does not need to change. `finetune.py` is launched the same way. If the launch command does not match the `distributed` flag, the script stops with an error explaining which one to use.

Note that `batch_size` is **per GPU**, so the effective batch size is `batch_size × number of GPUs`. The paper configs in `opt/` use `distributed: true`; training with a different number of GPUs will give results close to, but not identical to, those reported in the paper.

## Video file formats

**Encoded videos** (`.mp4`, `.mkv`, `.avi`, `.mov`, ...) are read with [decord](https://github.com/dmlc/decord) and need no extra settings.

**Raw YUV videos** (`.yuv`) have no header, so their size and format must be given. Frames are converted to RGB and then go through exactly the same preprocessing as encoded videos. Supported formats:

| Setting | Options |
|---|---|
| Pixel format | `yuv420p`, `yuv422p`, `yuv444p` (planar) |
| Bit depth | `8` or `10` (10-bit stored as 16-bit little-endian, e.g. FFmpeg's `yuv420p10le`) |
| Colour matrix (`resolution`) | `UHD` (BT.2020), `HD` (BT.709), `SD` (BT.601) |
| Range | limited (default, used by most video) or full |

**Training, fine-tuning and evaluation:** set `yuv: true` in the `data` section of the config and describe the format in `yuv_format`. All videos in a run are then read as YUV:

```yaml
data:
  yuv: true
  yuv_format:
    pixel_format: yuv420p
    bit_depth: 10
    resolution: HD
    full_range: false
```

Because frame sizes can differ between videos, the metadata CSV must also have `width` and `height` columns (see [`data/README.md`](data/README.md)).

**Prediction:** `predict.py` detects `.yuv` files from their extension and takes the format from the command line. `--width` and `--height` are required; the other flags default to `yuv420p`, 8-bit, `HD`, limited range:

```bash
python predict.py --video clip.yuv --width 1920 --height 1080 --bit_depth 10
```

Add `--full_range` for full-range YUV. `.yuv` and encoded videos cannot be mixed in one `predict.py` call.

If colours look washed out or over-saturated, the range setting is likely wrong; most YUV files converted from ordinary video with FFmpeg are limited range.

## Acknowledgements

The authors appreciate the funding from the EPSRC Doctoral Landscape Award, the University of Bristol, and the UKRI MyWorld Strength in Places Program (SIPF00006/1). We would like to thank Benoit Vallade and Alex Mackin from Amazon Prime Video, UK, for their valuable advice and support throughout this work. We also acknowledge the use of resources provided by the Isambard-AI National AI Research Resource (AIRR). Isambard-AI is operated by the University of Bristol and is funded by the UK Government's Department for Science, Innovation and Technology (DSIT) via UK Research and Innovation; and the Science and Technology Facilities Council [ST/AIRR/I-A-I/1023].

This code builds on [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2), whose vision transformer code is included in `hive_vqa/vjepa/`, and [FAST-VQA](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA), which introduced fragment sampling and whose PLCC loss is used in `hive_vqa/loss.py`.

## License

This code is released under the MIT License (see [`LICENSE`](LICENSE)), except for third-party code, which keeps its original licence. In particular, the PLCC loss from FAST-VQA is under the S-Lab License 1.0, which permits **non-commercial use only**. See [`NOTICE.md`](NOTICE.md) for details.

## Citation

If you use this code, please cite:

```bibtex
@misc{hamilton2026hivevqahierarchicalinteractionvolumetric,
      title={HiVE-VQA: Hierarchical Interaction via Volumetric Embedding for Video Quality Assessment}, 
      author={Robbie Hamilton and Fan Zhang and David Bull},
      year={2026},
      eprint={2611.17146},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.17146}, 
}
```
