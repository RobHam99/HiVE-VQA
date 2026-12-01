import argparse
import os
from tqdm import tqdm
import wandb
import copy

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau

from hive_vqa.dataset import UGCVQADataset
from hive_vqa.loss import VQALoss
from hive_vqa.model import build_model

from hive_vqa.utils.config import load_config, write_config
from hive_vqa.utils.distributed import setup_dist, cleanup_dist, is_distributed
from hive_vqa.utils.ema import EMA
from hive_vqa.utils.evaluation import calculate_metrics, update_best_metrics, print_metrics
from hive_vqa.utils.seeds import seed_everything


def save_checkpoint(path, model, optimizer, epoch, best_metrics, rank):
    if rank == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Handle if the passed model is already unwrapped (like the EMA model)
        state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
        torch.save({
            'epoch': epoch,
            'model': state_dict,
            'optimizer': optimizer.state_dict() if optimizer is not None else None,
            'best_metrics': best_metrics
        }, path)
        print(f"[*] Checkpoint saved to {path}")


def train(model, device, dataloader, optimizer, criterion, epoch_idx, rank, ema=None):
    model.train()
    raw_model = model.module if is_distributed() else model  # unwrap DDP
    raw_model.encoder.eval()  # Ensure encoder is in eval mode during training
    if is_distributed():
        dataloader.sampler.set_epoch(epoch_idx)
    epoch_loss = torch.tensor(0.0).to(device)
    
    disable_tqdm = rank != 0
    progress_bar = tqdm(dataloader, total=len(dataloader), desc=f"Epoch {epoch_idx+1}", disable=disable_tqdm)

    for videos, mos, _ in progress_bar:
        videos, mos = videos.to(device, non_blocking=True), mos.to(device, non_blocking=True)

        optimizer.zero_grad()
        preds = model(videos)
        loss = criterion(preds, mos)
        loss.backward()
        optimizer.step()

        if ema is not None and rank == 0:
            ema.update(raw_model)

        epoch_loss += loss.detach() * videos.size(0)
        if rank == 0:
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}", 'lr': f"{optimizer.param_groups[0]['lr']:.2e}"})

    if is_distributed():
        dist.all_reduce(epoch_loss, op=dist.ReduceOp.SUM)
    return epoch_loss.item() / len(dataloader.dataset)


@torch.no_grad()
def validate(model, device, dataloader, criterion, rank, desc="Validation"):
    model.eval()

    y_pred, y_true = [], []
    val_loss = torch.tensor(0.0, device=device)
    sample_count = torch.tensor(0.0, device=device)

    for videos, mos, _ in tqdm(dataloader, desc=desc, disable=rank != 0):
        videos = videos.to(device, non_blocking=True)
        mos = mos.to(device, non_blocking=True)

        preds = model(videos)
        loss = criterion(preds, mos)

        val_loss += loss.detach() * videos.size(0)
        sample_count += videos.size(0)

        y_pred.append(preds.detach())
        y_true.append(mos.detach())

    # Concatenate local results
    preds_local = torch.cat(y_pred)
    trues_local = torch.cat(y_true)

    if is_distributed():
        # Prepare containers for gathering
        world_size = dist.get_world_size()
        gathered_preds = [torch.zeros_like(preds_local) for _ in range(world_size)]
        gathered_trues = [torch.zeros_like(trues_local) for _ in range(world_size)]

        # Gather tensors (faster and more reliable than object gather)
        dist.all_gather(gathered_preds, preds_local)
        dist.all_gather(gathered_trues, trues_local)
        dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(sample_count, op=dist.ReduceOp.SUM)
    else:
        gathered_preds, gathered_trues = [preds_local], [trues_local]

    metrics = None

    if rank == 0:
        # Concatenate and move to CPU/Numpy
        final_preds = torch.cat(gathered_preds).cpu().numpy()
        final_trues = torch.cat(gathered_trues).cpu().numpy()
        
        # DistributedSampler pads the dataset to be divisible by world_size.
        # We must slice to the actual dataset length to ensure metric accuracy.
        actual_len = len(dataloader.dataset)
        final_preds = final_preds[:actual_len]
        final_trues = final_trues[:actual_len]

        metrics = calculate_metrics(final_preds, final_trues)
        metrics["loss"] = val_loss.item() / sample_count.item()

    return metrics


def main(cfg):
    rank, local_rank = setup_dist(cfg.training.get('distributed', False))
    device = torch.device('cuda', local_rank)
    if rank == 0:
        print(f"[*] Starting training with config: {cfg}")

    seed_everything(cfg.seed + rank)

    save_dir = os.path.join(cfg.logging.base_dir, cfg.logging.run_name)
    if not os.path.exists(save_dir) and rank == 0:
        os.makedirs(save_dir, exist_ok=True)

    if rank == 0:
        wandb.init(
            project=cfg.logging.project_name,
            name=cfg.logging.run_name,
            config=cfg,
            mode=cfg.logging.get('wandb_mode', 'offline')
        )

    train_set = UGCVQADataset(
        metadata_path=cfg.data.train_metadata,
        subset=cfg.data.get('subset'),
        yuv=cfg.data.get('yuv', False),
        yuv_format=cfg.data.get('yuv_format'),
        img_size=cfg.data.img_size, 
        num_frames=cfg.data.num_frames,
        sampling_mode=cfg.data.sampling_mode,
        spatial_sampling_mode=cfg.data.spatial_sampling_mode,
        f_t=cfg.data.f_t,
        fsize_h=cfg.data.fsize_h,
        fsize_w=cfg.data.fsize_w,
        fragments_random=cfg.data.fragments_random,
        augmentation_probability=cfg.data.augmentation_probability
    )
    train_sampler = DistributedSampler(train_set, shuffle=True) if is_distributed() else None
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.training.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=cfg.training.num_workers, pin_memory=True
    )
    if cfg.data.val_metadata is not None:
        val_set = UGCVQADataset(
            cfg.data.val_metadata,
            subset=cfg.data.get('subset'),
            yuv=cfg.data.get('yuv', False),
            yuv_format=cfg.data.get('yuv_format'),
            img_size=cfg.data.img_size, 
            num_frames=cfg.data.num_frames,
            sampling_mode=cfg.data.sampling_mode,
            spatial_sampling_mode=cfg.data.spatial_sampling_mode,
            f_t=cfg.data.f_t,
            fsize_h=cfg.data.fsize_h,
            fsize_w=cfg.data.fsize_w,
            fragments_random=False,  # Always deterministic for validation
            augmentation_probability=None  # No augmentation for validation
        )

        val_loader = DataLoader(
            val_set,
            batch_size=cfg.training.batch_size,
            sampler=DistributedSampler(val_set, shuffle=False) if is_distributed() else None,
            num_workers=cfg.training.num_workers,
            pin_memory=True
        )
    if rank == 0:
        print(f"[*] Initializing {cfg.model.type} model...")
    model = build_model(cfg)
    ckpt = torch.load(cfg.model.encoder_path, map_location='cpu')
    state_dict = ckpt['ema_encoder']
    state_dict = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()}
    model.encoder.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.encoder.eval()  # Set encoder to eval mode to disable dropout/batchnorm updates
    model.encoder.requires_grad_(False)  # Ensure encoder parameters are not updated

    # EMA
    ema = EMA(model, decay=0.999)
   
    # Preallocated copy of the model that the EMA weights are loaded into for evaluation
    ema_eval_model = copy.deepcopy(model).to(device)
    ema_eval_model.eval()

    if is_distributed():
        model = DDP(model, device_ids=[local_rank])

    criterion = VQALoss(
        plcc_weight=cfg.training.plcc_weight, 
        rank_weight=cfg.training.rank_weight,
        l2_weight=cfg.training.l2_weight,
        normalize_rank=cfg.training.normalize_rank,
        rank_margin=cfg.training.rank_margin
    ).to(device)

    # Optimizer: Only Head
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    
    if cfg.data.val_metadata is not None:
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3)

    best_metrics = {'srocc': 0.0, 'plcc': 0.0, 'rmse': float('inf')}
    best_ema_metrics = {'srocc': 0.0, 'plcc': 0.0, 'rmse': float('inf')}
    best_epoch = 0
    patience = cfg.training.patience
    stopping_tolerance = cfg.training.stopping_tolerance
    epochs_no_improve = 0
    early_stop = torch.tensor(0).to(device)

    for epoch in range(cfg.training.epochs):
        # Train/Val
        train_loss = train(
            model=model, 
            device=device,
            dataloader=train_loader, 
            optimizer=optimizer, 
            criterion=criterion, 
            epoch_idx=epoch, 
            rank=rank, 
            ema=ema
        )

        if cfg.data.val_metadata is not None:
            val_metrics = validate(model, device, val_loader, criterion, rank=rank) 
            
        # The EMA weights live on rank 0; share them with the other ranks
        ema_state = ema.ema_model.state_dict() if rank == 0 else None
        
        state_dict_list = [ema_state]
        if is_distributed():
            dist.broadcast_object_list(state_dict_list, src=0)
        
        ema_eval_model.load_state_dict(state_dict_list[0])  
        
        if cfg.data.val_metadata is not None:
            ema_val_metrics = validate(ema_eval_model, device, val_loader, criterion, rank=rank, desc="EMA validation")
            srocc_tensor = torch.tensor(val_metrics['srocc'] if rank == 0 else 0.0, device=device)
            if is_distributed():
                dist.broadcast(srocc_tensor, src=0)
            scheduler.step(srocc_tensor.item())
            current_lr = torch.tensor(optimizer.param_groups[0]['lr'], device=device)
            if is_distributed():
                dist.broadcast(current_lr, src=0)
        
            if rank != 0:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = current_lr.item()

        if rank == 0:
            wandb.log({
                "train/epoch_loss": train_loss, 
                "lr/head": optimizer.param_groups[0]['lr']
                
            })
            if cfg.data.val_metadata is not None:
                wandb.log({
                    "val/epoch_loss": val_metrics['loss'] if val_metrics else 0.0, 
                    "val/srocc": val_metrics['srocc'] if val_metrics else 0.0, 
                    "val/plcc": val_metrics['plcc'] if val_metrics else 0.0,
                    "ema/loss": ema_val_metrics['loss'] if ema_val_metrics else 0.0,
                    "ema/srocc": ema_val_metrics['srocc'] if ema_val_metrics else 0.0,
                    "ema/plcc": ema_val_metrics['plcc'] if ema_val_metrics else 0.0,
                    
                })
            
                # Check for base model improvement
                if val_metrics and val_metrics['srocc'] > (best_metrics['srocc'] + stopping_tolerance):
                    epochs_no_improve = 0
                    update_best_metrics(best_metrics, val_metrics)
                    save_checkpoint(os.path.join(save_dir, "best.pth"), model, optimizer, epoch, best_metrics, rank)
                    best_epoch = epoch
                else:
                    epochs_no_improve += 1
                
                # Independently track and save the best EMA model weights
                if ema_val_metrics and ema_val_metrics['srocc'] > best_ema_metrics['srocc']:
                    update_best_metrics(best_ema_metrics, ema_val_metrics)
                    save_checkpoint(os.path.join(save_dir, "best_ema.pth"), ema.ema_model, None, epoch, best_ema_metrics, rank)

                if epochs_no_improve >= patience:
                    print(f"Early stopping triggered at Epoch {epoch}.")
                    early_stop.fill_(1)
            
                save_checkpoint(os.path.join(save_dir, "last.pth"), model, optimizer, epoch, best_metrics, rank)
                print("[*] Base Model Metrics:")
                print_metrics(val_metrics)
                print("[*] EMA Model Metrics:")
                print_metrics(ema_val_metrics)
            else:
                save_checkpoint(os.path.join(save_dir, f"model_{epoch}.pth"), model, optimizer, epoch, best_metrics, rank)
                save_checkpoint(os.path.join(save_dir, f"ema_{epoch}.pth"), ema.ema_model, None, epoch, best_metrics, rank)
                print(f"Epoch {epoch} completed. Train Loss: {train_loss:.4f}")

        if is_distributed():
            dist.broadcast(early_stop, src=0)
        if early_stop.item() == 1:
            break

    if rank == 0: 
        wandb.finish()

        # Save training settings to a txt file for reproducibility
        settings_path = os.path.join(save_dir, "training_settings.txt")
        with open(settings_path, "w") as f:
            # training summary
            f.write(f"Best Epoch: {best_epoch}\n")
            f.write(f"Final Epoch: {epoch}\n")
            f.write("=" * 60 + "\n")

            # config
            write_config(f, cfg)
    cleanup_dist()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    main(load_config(args.config))