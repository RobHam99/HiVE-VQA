import argparse
import copy
import math
import os
import shutil
import tempfile
import numpy as np
from tqdm import tqdm
import pandas as pd

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
import wandb

from hive_vqa.dataset import UGCVQADataset
from hive_vqa.loss import VQALoss
from hive_vqa.model import build_model

from hive_vqa.utils.config import load_config
from hive_vqa.utils.distributed import setup_dist, cleanup_dist, barrier, is_distributed
from hive_vqa.utils.ema import EMA
from hive_vqa.utils.evaluation import calculate_metrics, print_metrics
from hive_vqa.utils.seeds import seed_everything


def build_scheduler(cfg, optimizer, steps_per_epoch):
    """Build the LR scheduler selected by cfg.training.scheduler.

    Returns (scheduler, step_mode) where step_mode is:
      - 'epoch': call scheduler.step(val_srocc) once per epoch (ReduceLROnPlateau)
      - 'iter' : call scheduler.step() every batch (cosine decay)

    Cosine anneals smoothly from the base LR to `eta_min_ratio * base_lr` over the
    whole run, with an optional linear warmup over the first `warmup_ratio` of
    steps. `steps_per_epoch` is the per-rank batch count, so every rank steps the
    same number of times and the LR stays synchronised without any collective.
    """
    name = cfg.training.get('scheduler', 'plateau')

    if name == 'plateau':
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
        return scheduler, 'epoch'

    if name == 'cosine':
        total_steps = max(1, cfg.training.epochs * steps_per_epoch)
        warmup_steps = int(cfg.training.get('warmup_ratio', 0.0) * total_steps)
        min_ratio = cfg.training.get('eta_min_ratio', 0.01)

        def lr_lambda(step):
            if warmup_steps > 0 and step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(1.0, progress)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return scheduler, 'iter'

    raise ValueError(f"Unknown scheduler '{name}' (expected 'plateau' or 'cosine')")


def build_param_groups(model, cfg):
    """Split the model's trainable parameters into an 'encoder' group and a
    'head' group (layer_projection + conv3d + regressor) so they can use
    different learning rates — useful when fine-tuning a few unfrozen encoder
    blocks at a lower LR alongside a freshly-trained/faster-moving head.

    Reads cfg.training.encoder_lr and cfg.training.head_lr; either one falls
    back to cfg.training.lr when not set, so a single shared `lr` still
    behaves exactly as before if neither override is provided. A group is
    only included if it actually has trainable parameters (e.g. a fully
    frozen encoder contributes no 'encoder' group), so this works whether
    the encoder is fully frozen, partially fine-tuned via
    cfg.training.encoder_trainable_layers, or fully trainable.

    `model` must be the *unwrapped* model (i.e. before DDP wraps it), since
    it accesses model.encoder / model.layer_projection / etc. directly.
    """
    base_lr = cfg.training.lr
    encoder_lr = cfg.training.get('encoder_lr', base_lr)
    head_lr = cfg.training.get('head_lr', base_lr)

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_modules = [model.layer_projection, model.conv3d, model.regressor]
    head_params = [p for m in head_modules for p in m.parameters() if p.requires_grad]

    groups = []
    if encoder_params:
        groups.append({'params': encoder_params, 'lr': encoder_lr, 'name': 'encoder'})
    if head_params:
        groups.append({'params': head_params, 'lr': head_lr, 'name': 'head'})

    if not groups:
        raise ValueError("No trainable parameters found when building optimizer param groups")

    return groups


def train(model, device, dataloader, optimizer, criterion, epoch_idx, split_idx,
          rank, encoder_frozen, ema=None, scheduler=None, sched_step_mode='epoch'):
    model.train()
    raw_model = model.module if is_distributed() else model  # unwrap DDP
    if encoder_frozen:
        # Keep the frozen encoder in eval mode (no dropout / BN stat updates)
        raw_model.encoder.eval()
    if is_distributed():
        dataloader.sampler.set_epoch(epoch_idx)
    epoch_loss = torch.tensor(0.0, device=device)

    disable_tqdm = rank != 0
    progress_bar = tqdm(dataloader, total=len(dataloader),
                        desc=f"Split {split_idx+1} | Epoch {epoch_idx+1}", disable=disable_tqdm)

    for batch_idx, (videos, mos, _) in enumerate(progress_bar):
        videos = videos.to(device, non_blocking=True)
        mos = mos.to(device, non_blocking=True)

        optimizer.zero_grad()
        preds = model(videos)
        loss = criterion(preds, mos)
        loss.backward()
        optimizer.step()
        # Per-iteration schedulers (e.g. cosine) step every batch. Each rank runs
        # the same number of steps, so the LR stays in sync without broadcasting.
        if scheduler is not None and sched_step_mode == 'iter':
            scheduler.step()

        # EMA is tracked on rank 0 only, from the synchronised (DDP) weights
        if ema is not None and rank == 0:
            ema.update(raw_model)

        epoch_loss += loss.detach() * videos.size(0)

        if rank == 0:
            # Each param group (encoder / head) can carry its own LR; report all of them.
            group_lrs = {
                pg.get('name', f'group{i}'): pg['lr']
                for i, pg in enumerate(optimizer.param_groups)
            }
            postfix = {'loss': f"{loss.item():.4f}"}
            postfix.update({f'lr_{name}': f"{lr:.2e}" for name, lr in group_lrs.items()})
            progress_bar.set_postfix(postfix)
            if batch_idx % 10 == 0:
                log_dict = {
                    f"split_{split_idx+1}/train/batch_loss": loss.item(),
                    f"split_{split_idx+1}/train/pred_mean": preds.mean().item(),
                    f"split_{split_idx+1}/train/pred_std": preds.std().item(),
                    f"split_{split_idx+1}/train/target_mean": mos.mean().item(),
                }
                log_dict.update({
                    f"split_{split_idx+1}/train/lr_{name}": lr for name, lr in group_lrs.items()
                })
                wandb.log(log_dict)

    if is_distributed():
        dist.all_reduce(epoch_loss, op=dist.ReduceOp.SUM)
    return epoch_loss.item() / len(dataloader.dataset)


@torch.no_grad()
def validate(model, device, dataloader, criterion, rank):
    """Distributed evaluation: every rank runs its shard of the (Distributed
    Sampler'd) loader, predictions/targets are all_gathered, and the metrics are
    computed on rank 0 over the whole split. Correlation metrics are global, so
    they cannot be averaged per-shard. Returns ``None`` on non-main ranks.

    Must be called on *all* ranks (the gather/reduce ops are collective)."""
    model.eval()

    y_pred, y_true = [], []
    val_loss = torch.tensor(0.0, device=device)
    sample_count = torch.tensor(0.0, device=device)

    for videos, mos, _ in dataloader:
        videos = videos.to(device, non_blocking=True)
        mos = mos.to(device, non_blocking=True)

        preds = model(videos)
        loss = criterion(preds, mos)

        val_loss += loss.detach() * videos.size(0)
        sample_count += videos.size(0)

        y_pred.append(preds.detach())
        y_true.append(mos.detach())

    preds_local = torch.cat(y_pred)
    trues_local = torch.cat(y_true)

    if is_distributed():
        world_size = dist.get_world_size()
        gathered_preds = [torch.zeros_like(preds_local) for _ in range(world_size)]
        gathered_trues = [torch.zeros_like(trues_local) for _ in range(world_size)]

        dist.all_gather(gathered_preds, preds_local)
        dist.all_gather(gathered_trues, trues_local)
        dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(sample_count, op=dist.ReduceOp.SUM)
    else:
        gathered_preds, gathered_trues = [preds_local], [trues_local]

    metrics = None
    if rank == 0:
        final_preds = torch.cat(gathered_preds).cpu().numpy()
        final_trues = torch.cat(gathered_trues).cpu().numpy()

        # DistributedSampler pads the dataset to be divisible by world_size;
        # slice back to the true length so the metrics see each sample once.
        actual_len = len(dataloader.dataset)
        final_preds = final_preds[:actual_len]
        final_trues = final_trues[:actual_len]

        metrics = calculate_metrics(final_preds, final_trues)
        metrics["loss"] = val_loss.item() / sample_count.item()

    return metrics


# Groups that can be named in cfg.training.trainable, mapped to HiVEVQA submodules.
TRAINABLE_GROUPS = {
    'encoder': ['encoder'],
    'layer_projection': ['layer_projection'],
    'conv3d': ['conv3d'],
    'regressor': ['regressor'],
    # Everything downstream of the encoder, i.e. the quality head
    'sub_head': ['conv3d', 'regressor'],
    'head': ['layer_projection', 'conv3d', 'regressor'],
    'all': ['encoder', 'layer_projection', 'conv3d', 'regressor'],
}


def _resolve_encoder_layers(spec, total_blocks):
    """Resolve a layer spec (from cfg.training.encoder_trainable_layers) into a
    sorted list of unique transformer-block indices within `model.encoder.blocks`.

    `spec` may be:
      - None or 'all'      -> every block (equivalent to unfreezing the whole encoder)
      - a single int/string -> that one block
      - a list mixing ints and inclusive range strings, e.g. [8, 9, '20-23']
      - negative ints count from the end, e.g. -1 is the last block

    Raises ValueError if any resolved index falls outside [0, total_blocks - 1].
    """
    if spec is None or spec == 'all':
        return list(range(total_blocks))

    if not isinstance(spec, (list, tuple)):
        spec = [spec]

    def _normalize(idx):
        idx = int(idx)
        return idx + total_blocks if idx < 0 else idx

    indices = set()
    for item in spec:
        if isinstance(item, str) and '-' in item.strip().lstrip('-'):
            start_s, end_s = item.split('-', 1)
            start, end = _normalize(start_s), _normalize(end_s)
            indices.update(range(start, end + 1))
        else:
            indices.add(_normalize(item))

    out_of_range = [i for i in indices if not (0 <= i < total_blocks)]
    if out_of_range:
        raise ValueError(
            f"Encoder layer index/indices {sorted(out_of_range)} out of range "
            f"[0, {total_blocks - 1}] (encoder has {total_blocks} blocks)"
        )

    return sorted(indices)


def set_trainable(model, trainable, encoder_layers=None, verbose=True):
    """Freeze the whole model, then unfreeze only the submodules named in
    `trainable` (a list of keys from TRAINABLE_GROUPS). Returns the list of
    parameters left with requires_grad=True.

    If 'encoder' is among the resolved submodules and `encoder_layers` is not
    None, only the specified transformer blocks inside `model.encoder.blocks`
    are unfrozen (see `_resolve_encoder_layers` for the accepted formats)
    instead of the whole encoder. This allows partial fine-tuning of e.g. just
    the last few transformer layers.
    """
    unknown = [name for name in trainable if name not in TRAINABLE_GROUPS]
    if unknown:
        raise ValueError(
            f"Unknown trainable group(s) {unknown}. "
            f"Valid options: {sorted(TRAINABLE_GROUPS)}"
        )

    for param in model.parameters():
        param.requires_grad = False

    processed = set()
    unfrozen_desc = []
    for name in trainable:
        for module_name in TRAINABLE_GROUPS[name]:
            if module_name in processed:
                continue
            processed.add(module_name)

            if module_name == 'encoder' and encoder_layers is not None:
                encoder = model.encoder
                total_blocks = len(encoder.blocks)
                resolved = _resolve_encoder_layers(encoder_layers, total_blocks)
                for idx in resolved:
                    for param in encoder.blocks[idx].parameters():
                        param.requires_grad = True
                unfrozen_desc.append(f"encoder.blocks{resolved}")
            else:
                for param in getattr(model, module_name).parameters():
                    param.requires_grad = True
                unfrozen_desc.append(module_name)

    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"Trainable modules: {unfrozen_desc or ['<none>']} "
              f"({n_trainable:,} / {n_total:,} params, "
              f"{100 * n_trainable / max(n_total, 1):.2f}%)")

    if not params:
        raise ValueError("No trainable parameters — check cfg.training.trainable")

    return params


def prepare_model(cfg, device, rank):
    """Create a fresh model, load the fully pretrained HiVE-VQA checkpoint (encoder +
    head), and freeze everything except the submodules (and, optionally, the
    specific encoder transformer blocks) named in cfg.training.trainable /
    cfg.training.encoder_trainable_layers. Returns the *unwrapped* model, the
    criterion, and a flag indicating whether the encoder is entirely frozen (so
    it can be kept in eval mode during training).

    Called once per split so every split starts from the same pretrained
    initialisation. The checkpoint is loaded on every rank, so the models start
    identical and DDP's construction-time broadcast is a no-op."""
    if rank == 0:
        print(f"[*] Initializing {cfg.model.type} model...")
    model = build_model(cfg)

    # Load a fully pretrained HiVE-VQA model (encoder + regression head)
    ckpt = torch.load(cfg.model.path, map_location='cpu', weights_only=False)
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state_dict)

    trainable = cfg.training.get('trainable', ['head'])
    if isinstance(trainable, str):
        trainable = [trainable]
    # Optional: restrict encoder fine-tuning to specific transformer blocks,
    # e.g. encoder_trainable_layers: [8, 9, 10, 11] or "20-23" or -1 for the
    # last block. Only takes effect when the encoder is trainable, i.e. when
    # `trainable` includes 'encoder' or 'all'. Ignored otherwise.
    encoder_layers = cfg.training.get('encoder_trainable_layers', None)
    set_trainable(model, trainable, encoder_layers=encoder_layers, verbose=(rank == 0))

    encoder_frozen = not any(p.requires_grad for p in model.encoder.parameters())

    model.to(device)
    if encoder_frozen:
        model.encoder.eval()
        model.encoder.requires_grad_(False)

    criterion = VQALoss(
        plcc_weight=cfg.training.plcc_weight,
        rank_weight=cfg.training.rank_weight,
        l2_weight=cfg.training.get('l2_weight', 0.0),
        normalize_rank=cfg.training.get('normalize_rank', True),
        rank_margin=cfg.training.rank_margin
    )

    return model, criterion, encoder_frozen


def make_split(df, train_ratio, val_ratio, rng):
    """Randomly split `df` into (train_df, val_df, test_df) rows.

    The test set takes the remaining fraction (1 - train_ratio - val_ratio)."""
    n = len(df)
    perm = rng.permutation(n)
    n_train = int(round(train_ratio * n))
    n_val = int(round(val_ratio * n))
    train_df = df.iloc[perm[:n_train]].reset_index(drop=True)
    val_df = df.iloc[perm[n_train:n_train + n_val]].reset_index(drop=True)
    test_df = df.iloc[perm[n_train + n_val:]].reset_index(drop=True)
    return train_df, val_df, test_df


def run_split(cfg, split_idx, train_csv, val_csv, test_csv, device, local_rank, rank):
    """Train on the `train_csv` metadata (sharded across ranks), select the best
    epoch by validation SROCC on the `val_csv` metadata, and return the
    corresponding test metrics on the `test_csv` metadata for one split.

    Non-main ranks return ``(None, None)``; the metrics live on rank 0."""
    train_set = UGCVQADataset(
        metadata_path=train_csv,
        yuv=cfg.data.get('yuv', False),
        yuv_format=cfg.data.get('yuv_format'),
        img_size=cfg.data.img_size,
        num_frames=cfg.data.num_frames,
        sampling_mode=cfg.data.sampling_mode,
        augmentation_probability=cfg.data.augmentation_probability,
        fragments_random=cfg.data.get('fragments_random', True),
        f_t=cfg.data.get('f_t', 2),
        fsize_h=cfg.data.get('fsize_h', 32),
        fsize_w=cfg.data.get('fsize_w', 32)
    )
    val_set = UGCVQADataset(
        metadata_path=val_csv,
        yuv=cfg.data.get('yuv', False),
        yuv_format=cfg.data.get('yuv_format'),
        img_size=cfg.data.img_size,
        num_frames=cfg.data.num_frames,
        sampling_mode=cfg.data.sampling_mode,
        augmentation_probability=None,
        fragments_random=False,
        f_t=cfg.data.get('f_t', 2),
        fsize_h=cfg.data.get('fsize_h', 32),    
        fsize_w=cfg.data.get('fsize_w', 32)
    )
    test_set = UGCVQADataset(
        metadata_path=test_csv,
        yuv=cfg.data.get('yuv', False),
        yuv_format=cfg.data.get('yuv_format'),
        img_size=cfg.data.img_size,
        num_frames=cfg.data.num_frames,
        sampling_mode=cfg.data.sampling_mode,
        augmentation_probability=None,
        fragments_random=False,
        f_t=cfg.data.get('f_t', 2),
        fsize_h=cfg.data.get('fsize_h', 32),
        fsize_w=cfg.data.get('fsize_w', 32)
    )
    train_sampler = DistributedSampler(train_set, shuffle=True, drop_last=True) if is_distributed() else None
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.training.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=cfg.training.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.training.batch_size,
        sampler=DistributedSampler(val_set, shuffle=False) if is_distributed() else None,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.training.batch_size,
        sampler=DistributedSampler(test_set, shuffle=False) if is_distributed() else None,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
    )

    model, criterion, encoder_frozen = prepare_model(cfg, device, rank)
    criterion = criterion.to(device)

    # EMA maintained on rank 0; a preallocated eval shell is reused every epoch
    # (broadcast the EMA weights into it) to avoid per-epoch deepcopy VRAM spikes.
    ema = EMA(model, decay=cfg.training.get('ema_decay', 0.999))
    ema_eval_model = copy.deepcopy(model).to(device)
    ema_eval_model.eval()

    # Build encoder/head param groups from the unwrapped model — DDP doesn't
    # replace the underlying parameter tensors when it wraps the module, so
    # the optimizer stays valid against the DDP-wrapped model afterwards.
    param_groups = build_param_groups(model, cfg)

    if is_distributed():
        model = DDP(model, device_ids=[local_rank],
                    find_unused_parameters=cfg.training.get('find_unused_parameters', False))

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.training.weight_decay)
    scheduler, sched_step_mode = build_scheduler(cfg, optimizer, len(train_loader))

    best_val_srocc = -1.0
    selected_test_metrics = {'srocc': -1.0, 'plcc': 0.0, 'krocc': 0.0, 'rmse': float('inf')}
    best_ema_val_srocc = -1.0
    selected_ema_test_metrics = {'srocc': -1.0, 'plcc': 0.0, 'krocc': 0.0, 'rmse': float('inf')}

    if rank == 0:
        print(f"\n===== Split {split_idx+1}/{cfg.training.num_splits} =====")

    for epoch in range(cfg.training.epochs):
        train_loss = train(model, device, train_loader, optimizer, criterion,
                           epoch, split_idx, rank, encoder_frozen, ema=ema,
                           scheduler=scheduler, sched_step_mode=sched_step_mode)

        # ---- Raw-weight evaluation (collective; all ranks participate) ----
        val_metrics = validate(model, device, val_loader, criterion, rank)
        test_metrics = validate(model, device, test_loader, criterion, rank)

        # Plateau scheduler steps once per epoch on the (rank-0) val SROCC; cosine
        # already stepped per-iteration inside train() and needs no broadcast.
        if sched_step_mode == 'epoch':
            val_srocc_signal = torch.tensor(
                val_metrics['srocc'] if rank == 0 else 0.0, device=device)
            if is_distributed():
                dist.broadcast(val_srocc_signal, src=0)
            scheduler.step(val_srocc_signal.item())
            # Keep the LR identical across ranks. ReduceLROnPlateau scales each
            # param group independently (by the same factor, from its own current
            # value), so with separate encoder/head LRs the groups can diverge —
            # broadcast every group's LR, not just group 0.
            lr_tensor = torch.tensor(
                [pg['lr'] for pg in optimizer.param_groups] if rank == 0
                else [0.0] * len(optimizer.param_groups),
                device=device
            )
            if is_distributed():
                dist.broadcast(lr_tensor, src=0)
            if rank != 0:
                for param_group, lr_val in zip(optimizer.param_groups, lr_tensor.tolist()):
                    param_group['lr'] = lr_val

        # ---- EMA evaluation (from epoch 5) --------------------------------
        ema_val_metrics = ema_test_metrics = None
        if epoch >= 5:
            # Broadcast the rank-0 EMA weights into the shared eval shell
            ema_state = ema.ema_model.state_dict() if rank == 0 else None
            state_dict_list = [ema_state]
            if is_distributed():
                dist.broadcast_object_list(state_dict_list, src=0)
            ema_eval_model.load_state_dict(state_dict_list[0])

            ema_val_metrics = validate(ema_eval_model, device, val_loader, criterion, rank)
            ema_test_metrics = validate(ema_eval_model, device, test_loader, criterion, rank)

        if rank == 0:
            wandb.log({
                f"split_{split_idx+1}/train/epoch_loss": train_loss,
                f"split_{split_idx+1}/val/epoch_loss": val_metrics['loss'],
                f"split_{split_idx+1}/val/srocc": val_metrics['srocc'],
                f"split_{split_idx+1}/val/plcc": val_metrics['plcc'],
                f"split_{split_idx+1}/test/epoch_loss": test_metrics['loss'],
                f"split_{split_idx+1}/test/srocc": test_metrics['srocc'],
                f"split_{split_idx+1}/test/plcc": test_metrics['plcc'],
                f"split_{split_idx+1}/test/krocc": test_metrics['krocc'],
                f"split_{split_idx+1}/test/rmse": test_metrics['rmse'],
            })
            if epoch >= 5:
                wandb.log({
                    f"split_{split_idx+1}/ema/val/epoch_loss": ema_val_metrics['loss'],
                    f"split_{split_idx+1}/ema/val/srocc": ema_val_metrics['srocc'],
                    f"split_{split_idx+1}/ema/val/plcc": ema_val_metrics['plcc'],
                    f"split_{split_idx+1}/ema/test/epoch_loss": ema_test_metrics['loss'],
                    f"split_{split_idx+1}/ema/test/srocc": ema_test_metrics['srocc'],
                    f"split_{split_idx+1}/ema/test/plcc": ema_test_metrics['plcc'],
                    f"split_{split_idx+1}/ema/test/krocc": ema_test_metrics['krocc'],
                    f"split_{split_idx+1}/ema/test/rmse": ema_test_metrics['rmse'],
                })

            # Model selection: keep the test metrics from the best-val epoch
            if val_metrics['srocc'] > best_val_srocc:
                best_val_srocc = val_metrics['srocc']
                selected_test_metrics = test_metrics

            if epoch >= 5 and ema_val_metrics['srocc'] > best_ema_val_srocc:
                best_ema_val_srocc = ema_val_metrics['srocc']
                selected_ema_test_metrics = ema_test_metrics

            print(f"[Split {split_idx+1} | Epoch {epoch+1}] "
                  f"val srocc={val_metrics['srocc']:.4f} | test metrics:")
            print_metrics(test_metrics)
            if epoch >= 5:
                print(f"[Split {split_idx+1} | Epoch {epoch+1}] (EMA) "
                      f"val srocc={ema_val_metrics['srocc']:.4f} | test metrics:")
                print_metrics(ema_test_metrics)

        barrier()

    if rank != 0:
        return None, None

    print(f"\n----- Test metrics at best-val epoch for split {split_idx+1} "
          f"(val srocc={best_val_srocc:.4f}) -----")
    print_metrics(selected_test_metrics)
    print(f"\n----- EMA test metrics at best-val epoch for split {split_idx+1} "
          f"(val srocc={best_ema_val_srocc:.4f}) -----")
    print_metrics(selected_ema_test_metrics)

    return selected_test_metrics, selected_ema_test_metrics


def summarise(all_metrics):
    """Given a list of per-split best-metric dicts, print + return mean/median/std per metric."""
    keys = ['srocc', 'plcc', 'krocc', 'rmse']
    summary = {}
    print("\n========== Summary over splits ==========")
    for key in keys:
        values = np.array([m[key] for m in all_metrics])
        mean = float(np.mean(values))
        median = float(np.median(values))
        std = float(np.std(values))
        summary[key] = {'mean': mean, 'median': median, 'std': std}
        print(f"{key}: mean={mean:.4f} +/- {std:.4f} | median={median:.4f}")
    return summary


def main(cfg):
    rank, local_rank = setup_dist(cfg.training.get('distributed', False))
    device = torch.device('cuda', local_rank)

    # Different seed per rank for the RNG state, but the data splits below use a
    # dedicated generator seeded with cfg.seed so every rank draws identical splits.
    seed_everything(cfg.seed + rank)

    num_splits = cfg.training.num_splits
    train_ratio = cfg.training.train_ratio
    val_ratio = cfg.training.val_ratio

    if rank == 0:
        print(f"[*] Starting finetune with config: {cfg}")
        wandb.init(
            project=cfg.logging.project_name,
            name=cfg.logging.run_name,
            config=cfg,
            mode=cfg.logging.get('wandb_mode', 'offline'),
        )
    df = pd.read_csv(cfg.data.metadata)
    rng = np.random.default_rng(cfg.seed)

    # Per-rank temp dir. Every rank writes identical CSVs (splits are seeded), so
    # each process reads its own copy without any cross-rank races.
    tmp_dir = tempfile.mkdtemp(prefix=f"hivevqa_splits_rank{rank}_")

    all_metrics = []
    all_ema_metrics = []
    try:
        for split_idx in range(num_splits):
            train_df, val_df, test_df = make_split(df, train_ratio, val_ratio, rng)
            if rank == 0:
                print(f"\nSplit {split_idx+1}: train={len(train_df)}, "
                      f"val={len(val_df)}, test={len(test_df)}")
            train_csv = os.path.join(tmp_dir, f"split_{split_idx+1}_train.csv")
            val_csv = os.path.join(tmp_dir, f"split_{split_idx+1}_val.csv")
            test_csv = os.path.join(tmp_dir, f"split_{split_idx+1}_test.csv")
            train_df.to_csv(train_csv, index=False)
            val_df.to_csv(val_csv, index=False)
            test_df.to_csv(test_csv, index=False)

            best_metrics, best_ema_metrics = run_split(
                cfg, split_idx, train_csv, val_csv, test_csv, device, local_rank, rank)

            if rank == 0:
                all_metrics.append(best_metrics)
                all_ema_metrics.append(best_ema_metrics)
                wandb.log({
                    f"split_{split_idx+1}/best/srocc": best_metrics['srocc'],
                    f"split_{split_idx+1}/best/plcc": best_metrics['plcc'],
                    f"split_{split_idx+1}/best/krocc": best_metrics['krocc'],
                    f"split_{split_idx+1}/best/rmse": best_metrics['rmse'],
                    f"split_{split_idx+1}/best_ema/srocc": best_ema_metrics['srocc'],
                    f"split_{split_idx+1}/best_ema/plcc": best_ema_metrics['plcc'],
                    f"split_{split_idx+1}/best_ema/krocc": best_ema_metrics['krocc'],
                    f"split_{split_idx+1}/best_ema/rmse": best_ema_metrics['rmse'],
                })
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if rank == 0:
        print("\n########## Raw weights ##########")
        summary = summarise(all_metrics)
        print("\n########## EMA weights ##########")
        ema_summary = summarise(all_ema_metrics)

        wandb.log({
            "avg/srocc": summary['srocc']['mean'],
            "avg/plcc": summary['plcc']['mean'],
            "avg/krocc": summary['krocc']['mean'],
            "avg/rmse": summary['rmse']['mean'],
            "median/srocc": summary['srocc']['median'],
            "median/plcc": summary['plcc']['median'],
            "median/krocc": summary['krocc']['median'],
            "median/rmse": summary['rmse']['median'],
            "std/srocc": summary['srocc']['std'],
            "std/plcc": summary['plcc']['std'],
            "std/krocc": summary['krocc']['std'],
            "std/rmse": summary['rmse']['std'],
            "avg_ema/srocc": ema_summary['srocc']['mean'],
            "avg_ema/plcc": ema_summary['plcc']['mean'],
            "avg_ema/krocc": ema_summary['krocc']['mean'],
            "avg_ema/rmse": ema_summary['rmse']['mean'],
            "median_ema/srocc": ema_summary['srocc']['median'],
            "median_ema/plcc": ema_summary['plcc']['median'],
            "median_ema/krocc": ema_summary['krocc']['median'],
            "median_ema/rmse": ema_summary['rmse']['median'],
            "std_ema/srocc": ema_summary['srocc']['std'],
            "std_ema/plcc": ema_summary['plcc']['std'],
            "std_ema/krocc": ema_summary['krocc']['std'],
            "std_ema/rmse": ema_summary['rmse']['std'],
        })

        # Persist a plain-text summary next to the other results
        if hasattr(cfg.logging, 'save_dir') and cfg.logging.save_dir:
            os.makedirs(cfg.logging.save_dir, exist_ok=True)
            out_path = os.path.join(cfg.logging.save_dir, "cross_split_summary.txt")
            with open(out_path, 'w') as f:
                f.write(f"Metadata: {cfg.data.metadata}\n")
                f.write(f"Num splits: {num_splits}, train_ratio: {train_ratio}, "
                        f"val_ratio: {val_ratio}, test_ratio: {1 - train_ratio - val_ratio:.2f}\n\n")
                f.write("=== Raw weights ===\n")
                for i, m in enumerate(all_metrics):
                    f.write(f"Split {i+1}: "
                            f"srocc={m['srocc']:.4f}, plcc={m['plcc']:.4f}, "
                            f"krocc={m['krocc']:.4f}, rmse={m['rmse']:.4f}\n")
                f.write("\nMean +/- std over splits:\n")
                for key in ['srocc', 'plcc', 'krocc', 'rmse']:
                    f.write(f"{key}: {summary[key]['mean']:.4f} +/- {summary[key]['std']:.4f}\n")
                f.write("\nMedian over splits:\n")
                for key in ['srocc', 'plcc', 'krocc', 'rmse']:
                    f.write(f"{key}: {summary[key]['median']:.4f}\n")
                f.write("\n=== EMA weights ===\n")
                for i, m in enumerate(all_ema_metrics):
                    f.write(f"Split {i+1}: "
                            f"srocc={m['srocc']:.4f}, plcc={m['plcc']:.4f}, "
                            f"krocc={m['krocc']:.4f}, rmse={m['rmse']:.4f}\n")
                f.write("\nMean +/- std over splits:\n")
                for key in ['srocc', 'plcc', 'krocc', 'rmse']:
                    f.write(f"{key}: {ema_summary[key]['mean']:.4f} +/- {ema_summary[key]['std']:.4f}\n")
                f.write("\nMedian over splits:\n")
                for key in ['srocc', 'plcc', 'krocc', 'rmse']:
                    f.write(f"{key}: {ema_summary[key]['median']:.4f}\n")
            print(f"\nSaved summary to {out_path}")

        wandb.finish()

    barrier()
    cleanup_dist()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    cfg = load_config(args.config)
    main(cfg)