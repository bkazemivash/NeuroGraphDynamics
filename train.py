#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Training — Brain Dynamics Model
========================================
Single script that runs on one GPU or many, detected automatically.

Single GPU:
    python train.py -c config.yaml -t data.parquet -s ./ckpt -l ./logs

Multi-GPU (torchrun):
    torchrun --nproc_per_node=4 train.py \\
        -c config.yaml -t data.parquet -s ./ckpt -l ./logs

The script detects the LOCAL_RANK environment variable set by torchrun
and initializes DDP only when found. The training loop is identical in
both cases — only setup, teardown, metric aggregation, logging, and
checkpointing branch on is_distributed().

Author: Behnam Kazemivash
"""

import os
import sys
import time
import logging
import argparse

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from torch.amp import autocast, GradScaler


# --- Distributed helpers -----------------------------------

def is_distributed() -> bool:
    """True when launched via torchrun (LOCAL_RANK is set)."""
    return "LOCAL_RANK" in os.environ


def setup(device: torch.device) -> tuple[torch.device, int, int]:
    """
    Initialize NCCL process group (DDP) or return trivial single-GPU values.
    Returns:
        (device, rank, world_size)
        rank=0, world_size=1 for single-GPU runs.
    """
    if is_distributed():
        rank   = int(os.environ["LOCAL_RANK"])              # 1. read rank first
        torch.cuda.set_device(rank)                         # 2. bind process to GPU
        device = torch.device(f"cuda:{rank}")               # 3. resolve device
        dist.init_process_group("nccl", device_id=device)   # 4. init with known device
        world_size = dist.get_world_size()
    else:
        rank       = 0
        world_size = 1
    return device, rank, world_size


def cleanup() -> None:
    if is_distributed():
        dist.destroy_process_group()


def is_primary(rank: int) -> bool:
    return rank == 0


def barrier() -> None:
    if is_distributed():
        dist.barrier()


def reduce_metrics(metrics: dict, rank: int) -> dict:
    """
    All-reduce metric accumulators across GPUs.
    No-op for single-GPU runs.
    """
    if not is_distributed():
        return metrics
    for phase in metrics:
        for key in ("loss", "acc", "samples"):
            t = torch.tensor(metrics[phase][key], device=rank)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            metrics[phase][key] = t.item()
    return metrics


def wrap_model(model: torch.nn.Module, rank: int) -> torch.nn.Module:
    """Wrap with DDP if distributed, otherwise return as-is."""
    if is_distributed():
        from torch.nn.parallel import DistributedDataParallel as DDP
        return DDP(model, device_ids=[rank])
    return model


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DDP to access raw module for checkpointing."""
    return model.module if is_distributed() else model


def make_sampler(dataset, rank: int, world_size: int, shuffle: bool):
    """Return DistributedSampler for DDP, None for single-GPU."""
    if is_distributed():
        from torch.utils.data.distributed import DistributedSampler
        return DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=42,
        )
    return None


def subject_level_split(
    dataset, val_frac: float = 0.2, seed: int = 42
) -> tuple[Subset, Subset]:
    """
    Split dataset at the subject level to prevent data leakage.

    A subject's samples across all tasks are assigned entirely to train
    or entirely to val — never split across both. This is required for
    HCP data where the same subject contributes samples for each of the
    8 task conditions.

    Args:
        dataset:   DynamicFunctionalConnectivityDataset instance
        val_frac:  Fraction of subjects to assign to validation (default 0.2)
        seed:      Random seed for reproducibility (default 42)

    Returns:
        (train_set, val_set) as torch.utils.data.Subset instances
    """
    subjects = np.array(sorted(dataset.data["Subject_ID"].unique()))
    rng      = np.random.default_rng(seed)
    rng.shuffle(subjects)

    n_val        = int(len(subjects) * val_frac)
    val_subjs    = set(subjects[:n_val])
    train_subjs  = set(subjects[n_val:])

    all_ids   = dataset.data["Subject_ID"].values
    train_idx = [i for i, s in enumerate(all_ids) if s in train_subjs]
    val_idx   = [i for i, s in enumerate(all_ids) if s in val_subjs]

    return Subset(dataset, train_idx), Subset(dataset, val_idx), \
           len(train_subjs), len(val_subjs)


def collate_fn(batch):
    """
    Collate variable-length dFC sequences by zero-padding to batch maximum.

    Zero FC matrices produce near-zero GNN embeddings and do not corrupt
    the trajectory — padding is safe for this model.

    Returns:
        dict: dfc (B, T_max, R, R), labels (B,), lengths (B,),
              ages (B,), genders (B,)
    """
    dfcs, labels, ages, genders, _ = zip(*batch)

    lengths = torch.tensor([d.shape[0] for d in dfcs])
    T_max   = lengths.max().item()
    B, R    = len(dfcs), dfcs[0].shape[-1]

    padded = torch.zeros(B, T_max, R, R)
    for i, dfc in enumerate(dfcs):
        padded[i, :dfc.shape[0]] = dfc

    return {
        "dfc":     padded,
        "labels":  torch.tensor(labels,  dtype=torch.long),
        "lengths": lengths,
        "ages":    torch.tensor(ages,    dtype=torch.float32),
        "genders": torch.tensor(genders, dtype=torch.long),
    }


def main(args):
    sys.path.append(os.path.dirname(__file__))

    from omegaconf import OmegaConf

    from lib.data_io import DynamicFunctionalConnectivityDataset
    from backbone.model import BrainDynamicsModel
    from backbone.losses import ModelLoss

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device, rank, world_size = setup(device)

    conf_path    = os.path.expanduser(args.config)
    dataset_path = os.path.expanduser(args.dataset)
    ckpt_dir     = os.path.expanduser(args.save_dir)
    log_dir      = os.path.expanduser(args.log_dir)

    if not os.path.exists(conf_path):
        raise FileNotFoundError(f"Config not found: {conf_path}")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    conf = OmegaConf.load(conf_path)

    experiment_tag = conf.EXPERIMENT.tag
    save_flag      = conf.EXPERIMENT.save_model
    ckpt_dir       = os.path.join(ckpt_dir, experiment_tag)
    log_dir        = os.path.join(log_dir,  experiment_tag)

    if is_primary(rank):
        os.makedirs(ckpt_dir, exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format="[ %(asctime)s ]  %(levelname)s : %(message)s",
            datefmt="%d-%b-%y %H:%M:%S",
        )

        mode = (f"DDP — {world_size} GPUs" if is_distributed()
                else str(device))
        logging.info(f"Experiment : {experiment_tag}")
        logging.info(f"Mode       : {mode}")

    barrier()

    use_wandb = conf.EXPERIMENT.get("use_wandb", False)
    if use_wandb and is_primary(rank):
        os.makedirs(log_dir,  exist_ok=True)    
        try:
            import wandb
            wandb.init(
                project=conf.EXPERIMENT.get(
                    "wandb_project", "brain-dynamics"
                ),
                name=experiment_tag,
                config=OmegaConf.to_container(conf),
                dir=log_dir,
            )
            logging.info("WandB initialized")
        except ImportError:
            logging.warning("WandB not installed — continuing without it")
            use_wandb = False

    if is_primary(rank):
        logging.info("Loading dataset ...")

    dataset = DynamicFunctionalConnectivityDataset(
        data_file=dataset_path,
        **conf.DATASET,
    )

    # Splits at subject level to prevent leakage — a subject's samples across
    # all 8 task conditions are assigned entirely to train or entirely to val.
    train_set, val_set, n_train_subj, n_val_subj = subject_level_split(
        dataset, val_frac=0.2, seed=42
    )

    if is_primary(rank):
        logging.info(
            f"Dataset: {len(dataset):,} samples | "
            f"Train: {len(train_set):,} ({n_train_subj} subjects) | "
            f"Val: {len(val_set):,} ({n_val_subj} subjects)"
        )

    train_sampler = make_sampler(train_set, rank, world_size, shuffle=True)
    val_sampler   = make_sampler(val_set,   rank, world_size, shuffle=False)

    loader_kwargs = dict(
        batch_size=int(conf.TRAIN.batch_size),
        collate_fn=collate_fn,
        num_workers=int(conf.TRAIN.workers),
        pin_memory=device.type == "cuda",
    )
    dataloaders = {
        "train": DataLoader(
            train_set,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            **loader_kwargs,
        ),
        "val": DataLoader(
            val_set,
            sampler=val_sampler,
            shuffle=False,
            **loader_kwargs,
        ),
    }

    if is_primary(rank):
        logging.info(f"Building model (engine={conf.MODEL.engine}) ...")

    model = BrainDynamicsModel(**conf.MODEL).to(device)
    model = wrap_model(model, rank)

    if is_primary(rank):
        n_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        logging.info(f"Trainable parameters: {n_params:,}")

    # Base lambda_fit from config — annealed per epoch in training loop.
    base_lambda_fit = float(conf.TRAIN.get("lambda_fit", 0.1))

    criterion = ModelLoss(
        lambda_con=float(conf.TRAIN.get("lambda_con",    0.1)),
        lambda_fit=base_lambda_fit,
        lambda_align=float(conf.TRAIN.get("lambda_align", 0.0)),
        lambda_kl=float(conf.TRAIN.get("lambda_kl",      0.01)),
        temperature=float(conf.TRAIN.get("temperature",  0.07)),
    )

    # n_epochs defined here so OneCycleLR can reference it
    n_epochs = int(conf.TRAIN.epochs)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(conf.TRAIN.base_lr),
        weight_decay=float(conf.TRAIN.weight_decay),
    )

    # OneCycleLR: linear warmup (10%) + cosine decay in a single cycle.
    # Stepped once per batch (not per epoch) — see training loop below.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(conf.TRAIN.base_lr),
        epochs=n_epochs,
        steps_per_epoch=len(dataloaders["train"]),
        pct_start=0.1,          # 10% of total steps used for warmup
        anneal_strategy="cos",
    )

    use_amp = conf.TRAIN.get("use_amp", True) and device.type == "cuda"
    scaler  = GradScaler(device="cuda", enabled=use_amp)

    if is_primary(rank):
        eff_batch = (conf.TRAIN.batch_size * world_size
                     if is_distributed() else conf.TRAIN.batch_size)
        logging.info(
            f"LR: {conf.TRAIN.base_lr} | "
            f"Weight decay: {conf.TRAIN.weight_decay} | "
            f"Epochs: {n_epochs} | "
            f"AMP: {use_amp} | "
            f"Effective batch: {eff_batch}"
        )

    best_val_loss = float("inf")
    best_val_acc  = 0.0

    patience   = int(conf.TRAIN.get("patience", 15))
    no_improve = 0

    if is_primary(rank):
        logging.info(f"Early stopping patience: {patience} epochs")

    for epoch in range(n_epochs):
        t_epoch = time.time()

        # Anneal lambda_fit: full value for first 20 epochs (GNN scaffold),
        # then decay to 10% by epoch 100 — giving the ODE geometric guidance
        # early and semantic freedom late as L_align takes over alignment.
        anneal  = max(0.1, 1.0 - max(0, epoch - 20) / 80.0)
        criterion.lambda_fit = base_lambda_fit * anneal

        if is_distributed():
            train_sampler.set_epoch(epoch)

        metrics = {
            phase: {"loss": 0.0, "acc": 0.0, "samples": 0}
            for phase in ("train", "val")
        }

        for phase in ("train", "val"):
            model.train() if phase == "train" else model.eval()

            for batch_idx, batch in enumerate(dataloaders[phase]):
                dfc    = batch["dfc"].to(device,    non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                if (is_primary(rank)
                        and phase == "train"
                        and batch_idx % 100 == 0):
                    n_unique = labels.unique().numel()
                    if n_unique < 3:
                        logging.warning(
                            f"Epoch {epoch+1} batch {batch_idx}: "
                            f"only {n_unique} unique classes — "
                            f"consider increasing batch size."
                        )

                with torch.set_grad_enabled(phase == "train"):
                    with autocast(device_type=device.type, enabled=use_amp):
                        output = model(dfc)
                        if torch.isnan(output.logits).any():
                            logging.warning(
                                f"NaN in logits at epoch {epoch+1} "
                                f"batch {batch_idx} — skipping batch"
                            )
                            continue
                        terms = criterion(output, labels)
                        loss  = terms["loss"]

                    if phase == "train":
                        optimizer.zero_grad(set_to_none=True)
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), max_norm=1.0
                        )
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()   # OneCycleLR steps per batch

                B_actual = labels.size(0)
                acc = (
                    output.logits.argmax(dim=1) == labels
                ).float().mean()
                metrics[phase]["loss"]    += loss.item() * B_actual
                metrics[phase]["acc"]     += acc.item()  * B_actual
                metrics[phase]["samples"] += B_actual

        metrics = reduce_metrics(metrics, rank)

        train_loss = metrics["train"]["loss"] / metrics["train"]["samples"]
        train_acc  = metrics["train"]["acc"]  / metrics["train"]["samples"]
        val_loss   = metrics["val"]["loss"]   / metrics["val"]["samples"]
        val_acc    = metrics["val"]["acc"]    / metrics["val"]["samples"]
        elapsed    = time.time() - t_epoch

        if is_primary(rank):
            logging.info(
                f"Epoch {epoch+1:3d}/{n_epochs} | "
                f"LR: {scheduler.get_last_lr()[0]:.6f} | "
                f"Train  loss: {train_loss:.4f}  acc: {train_acc:.4f} | "
                f"Val    loss: {val_loss:.4f}  acc: {val_acc:.4f} | "
                f"{elapsed:.1f}s"
            )
            term_str = "  ".join(
                f"{k}: {v.item():.4f}"
                for k, v in terms.items()
                if k != "loss"
            )
            logging.info(f"           Loss terms | {term_str}")

            if use_wandb:
                log_dict = {
                    "epoch":      epoch + 1,
                    "train_loss": train_loss,
                    "train_acc":  train_acc,
                    "val_loss":   val_loss,
                    "val_acc":    val_acc,
                    "lr":         scheduler.get_last_lr()[0],
                }
                log_dict.update({k: v.item() for k, v in terms.items()})
                wandb.log(log_dict)

            if save_flag and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc  = val_acc
                no_improve    = 0          # reset counter on improvement

                checkpoint = {
                    "epoch":      epoch,
                    "state_dict": unwrap(model).state_dict(),
                    "optimizer":  optimizer.state_dict(),
                    "scheduler":  scheduler.state_dict(),
                    "scaler":     scaler.state_dict(),
                    "best_acc":   best_val_acc,
                    "config":     OmegaConf.to_container(conf),
                }
                fname = (
                    f"epoch_{epoch+1:03d}_"
                    f"loss{val_loss:.4f}_"
                    f"acc{val_acc:.4f}_"
                    f"{time.strftime('%Y%m%d_%H%M%S')}.pth"
                )
                torch.save(checkpoint, os.path.join(ckpt_dir, fname))
                logging.info(f"Checkpoint saved → {fname}")
            else:
                no_improve += 1
                logging.info(
                    f"No improvement for {no_improve}/{patience} epochs"
                )

        # Broadcast early stopping decision from rank 0 to all ranks 
        # All ranks must agree to break — otherwise DDP hangs waiting for
        # a rank that has already exited the loop.
        stop_signal = torch.tensor(
            1 if no_improve >= patience else 0,
            device=device,
        )
        if is_distributed():
            dist.broadcast(stop_signal, src=0)

        if stop_signal.item() == 1:
            if is_primary(rank):
                logging.info(
                    f"Early stopping triggered at epoch {epoch+1} "
                    f"— no improvement for {patience} epochs"
                )
            break

        barrier()

    if is_primary(rank):
        logging.info(
            f"Training complete | "
            f"Best val loss: {best_val_loss:.4f} | "
            f"Best val acc:  {best_val_acc:.4f}"
        )
        if use_wandb:
            wandb.finish()

    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="Brain Dynamics Model — Training",
        description=(
            "Unified training script. "
            "Runs on a single GPU or multiple GPUs via torchrun."
        ),
        epilog=(
            "Single GPU:\n"
            "  python train.py -c config.yaml -t data.parquet "
            "-s ./ckpt -l ./logs\n\n"
            "Multi-GPU:\n"
            "  torchrun --nproc_per_node=4 train.py "
            "-c config.yaml -t data.parquet -s ./ckpt -l ./logs"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-c", "--config",   required=True,
                        help="Path to OmegaConf YAML config file")
    parser.add_argument("-t", "--dataset",  required=True,
                        help="Path to parquet metadata file")
    parser.add_argument("-s", "--save_dir", required=True,
                        help="Directory for model checkpoints")
    parser.add_argument("-l", "--log_dir",  required=True,
                        help="Directory for log files")
    args = parser.parse_args()

    if os.environ.get("LOCAL_RANK", "0") == "0":
        try:
            from lib.system_info import SystemInfoPrinter
            SystemInfoPrinter().print_info()
        except ImportError:
            pass

    main(args)