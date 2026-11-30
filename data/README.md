# Data

Videos are not included in this repository. Download the datasets from their official sources and place them here:

| Dataset | Used for | Source |
|---|---|---|
| LSVQ | Training, testing (`test`, `1080p` splits) | [PatchVQ](https://github.com/baidut/PatchVQ) |
| KoNViD-1k | Testing, fine-tuning | [KoNViD-1k](https://database.mmsp-kn.de/konvid-1k-database.html) |
| LIVE-VQC | Testing, fine-tuning | [LIVE-VQC](https://live.ece.utexas.edu/research/LIVEVQC/index.html) |
| YouTube-UGC | Fine-tuning | [YouTube-UGC](https://media.withyoutube.com/) |

Suggested layout:

```
data/
├── LSVQ/
│   ├── <videos>
│   ├── metadata_train.csv
│   ├── metadata_test.csv
│   └── metadata_1080p.csv
├── konvid_1k/
│   ├── <videos>
│   └── metadata.csv
├── live_vqc/
│   ├── <videos>
│   └── metadata.csv
└── youtube-ugc/
    ├── <videos>
    └── metadata.csv
```

## Preparing metadata

After downloading a dataset, run its script to create the metadata CSV(s) from the official label files:

| Dataset | Command | Creates |
|---|---|---|
| LSVQ | `python data/prepare_lsvq.py --root data/LSVQ` | `metadata_train.csv`, `metadata_test.csv`, `metadata_1080p.csv` |
| KoNViD-1k | `python data/prepare_konvid_1k.py --root data/konvid_1k` | `metadata.csv` |
| LIVE-VQC | `python data/prepare_live_vqc.py --root data/live_vqc` | `metadata.csv` |
| YouTube-UGC | `python data/prepare_youtube_ugc.py --root data/youtube-ugc` | `metadata.csv` |

The CSVs are written to the dataset folder (change with `--output`, or `--output_dir` for LSVQ), with absolute video paths and in the same order as the official label files. Labelled videos that are not found on disk are skipped with a warning.

Files each script expects under `--root`:

| Dataset | Labels | Videos |
|---|---|---|
| LSVQ | `labels_train_test.csv` (split into train / test by its `is_test` column), `labels_test_1080p.csv` | `<name>.mp4`, e.g. `yfcc-batch1/725.mp4` |
| KoNViD-1k | `KoNViD_1k_metadata/KoNViD_1k_mos.csv` | `KoNViD_1k_videos/<flickr_id>.mp4` |
| LIVE-VQC | `data.mat` | `Video/A001.mp4`, ... (change with `--videos_dir`) |
| YouTube-UGC | `original_videos_MOS_for_YouTube_UGC_dataset.xlsx`, sheet `MOS` (change with `--labels`) | `videos/<vid>*.mp4`, matched by video ID (change with `--videos_dir`) |

Reading the YouTube-UGC spreadsheet requires `openpyxl`. Only the YouTube-UGC videos you have downloaded are included; our fine-tuning experiments used 989 rated videos.

## Metadata format

Each split is described by a CSV file with one row per video. Two columns are required:

| Column | Description |
|---|---|
| `dis_path` | Path to the video file (absolute, or relative to the repo root) |
| `mos` | Mean opinion score |

```csv
dis_path,mos
data/konvid_1k/KoNViD_1k_videos/3339962845.mp4,4.64
data/konvid_1k/KoNViD_1k_videos/8171831850.mp4,4.444
```

For raw `.yuv` videos (`yuv: true` in the config), two more columns are required:

| Column | Description |
|---|---|
| `width` | Frame width in pixels |
| `height` | Frame height in pixels |

Any extra columns are ignored. Point the config at these files via `data.train_metadata`, `data.val_metadata`, `inference.test_sets` (training / inference) or `data.metadata` (fine-tuning).
