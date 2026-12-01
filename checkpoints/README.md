# Checkpoints

Model weights are not stored in git. Download them into this folder:

```
checkpoints/
├── vjepa2_1_vitb_dist_vitG_384.pt   # V-JEPA 2.1 encoder (needed for training)
├── hive_vqa.pth                     # HiVE-VQA (needed for inference / fine-tuning)
└── hive_vqa_m.pth                   # HiVE-VQA-m
```

| File | Description | Source |
|---|---|---|
| `vjepa2_1_vitb_dist_vitG_384.pt` | Pretrained V-JEPA 2.1 ViT-B encoder (distilled from ViT-G, 384px) | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) |
| `hive_vqa.pth` | HiVE-VQA trained on LSVQ (paper model) | [Release v1.0.0](https://github.com/RobHam99/HiVE-VQA/releases/download/v1.0.0/hive_vqa.pth) |
| `hive_vqa_m.pth` | HiVE-VQA-m trained on LSVQ | [Release v1.0.0](https://github.com/RobHam99/HiVE-VQA/releases/download/v1.0.0/hive_vqa_m.pth) |

To check that `hive_vqa.pth` downloaded correctly:

```bash
md5sum checkpoints/hive_vqa.pth   # be665351e17f832a85c96cc9daa86f68
```

Checkpoints from your own training runs are written to `logging.base_dir` in the config, not here.
