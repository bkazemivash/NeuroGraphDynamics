#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Training — Brain Dynamics Model (Project 1 and 2)
========================================
Single script that runs on one GPU or many, detected automatically.

Usage on Multi-GPU (torchrun):
    torchrun --nproc_per_node=4 scripts/train.py \\
        -c config.yaml -t data.parquet -s ./ckpt -l ./logs


Author: Behnam Kazemivash
"""

import os
import sys
import time
import logging
import argparse
import copy
from pathlib import Path

import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from torch.amp import autocast, GradScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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
        for key in sorted(metrics[phase]["terms"]):
            t = torch.tensor(metrics[phase]["terms"][key], device=rank)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            metrics[phase]["terms"][key] = t.item()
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


def make_sampler(dataset, rank: int, world_size: int, shuffle: bool,
                 seed: int = 42):
    """Return DistributedSampler for DDP, None for single-GPU."""
    if is_distributed():
        from torch.utils.data.distributed import DistributedSampler
        return DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
        )
    return None


def subject_level_split(
    dataset, val_frac: float = 0.2, seed: int = 42
) -> tuple[Subset, Subset]:
    """
    Split dataset at the subject level to prevent data leakage.

    Args:
        dataset:   DynamicFunctionalConnectivityDataset instance
        val_frac:  Fraction of subjects to assign to validation (default 0.2)
        seed:      Random seed for reproducibility (default 42)

    Returns:
        (train_set, val_set) as torch.utils.data.Subset instances
    """
    from lib.data_io import subject_split
    train_subjs, val_subjs = subject_split(dataset.data["Subject_ID"], val_frac, seed)

    all_ids   = dataset.data["Subject_ID"].astype(str).values
    train_idx = [i for i, s in enumerate(all_ids) if s in train_subjs]
    val_idx   = [i for i, s in enumerate(all_ids) if s in val_subjs]

    return Subset(dataset, train_idx), Subset(dataset, val_idx), \
           len(train_subjs), len(val_subjs)


def collate_fn(batch):
    """
    Collate variable-length dFC sequences by zero-padding to batch maximum.

    Returns:
        dict: dfc (B, T_max, R, R), labels (B,), lengths (B,),
              ages (B,), genders (B,), and cohorts (B,) when the dataset
              returns a cohort index (several cohorts)
    """
    cohorts = None
    if len(batch[0]) == 6:
        dfcs, labels, ages, genders, _, cohorts = zip(*batch)
    else:
        dfcs, labels, ages, genders, _ = zip(*batch)

    lengths = torch.tensor([d.shape[0] for d in dfcs])
    T_max   = lengths.max().item()
    B, R    = len(dfcs), dfcs[0].shape[-1]

    padded = torch.zeros(B, T_max, R, R)
    for i, dfc in enumerate(dfcs):
        padded[i, :dfc.shape[0]] = dfc

    out = {
        "dfc":     padded,
        "labels":  torch.tensor(labels,  dtype=torch.long),
        "lengths": lengths,
        "ages":    torch.tensor(ages,    dtype=torch.float32),
        "genders": torch.tensor(genders, dtype=torch.long),
    }
    if cohorts is not None:
        out["cohorts"] = torch.tensor(cohorts, dtype=torch.long)
    return out


def main(args):
    from omegaconf import OmegaConf

    from lib.data_io import DynamicFunctionalConnectivityDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device, rank, world_size = setup(device)

    conf_path     = os.path.expanduser(args.config)
    dataset_paths = [os.path.expanduser(p) for p in args.dataset]
    ckpt_dir      = os.path.expanduser(args.save_dir)
    log_dir       = os.path.expanduser(args.log_dir)

    if not os.path.exists(conf_path):
        raise FileNotFoundError(f"Config not found: {conf_path}")
    for dataset_path in dataset_paths:
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    conf = OmegaConf.load(conf_path)

    # 'bdc' = Paper 1 (default) | 'network_dyn' = Paper 2 joint model
    arch = conf.MODEL.get("arch", "bdc")
    if arch not in ("bdc", "network_dyn"):
        raise ValueError(f"Unknown MODEL.arch '{arch}'")
    n_expected = 1 if arch == "bdc" else 2
    if len(dataset_paths) != n_expected:
        raise ValueError(
            f"arch '{arch}' expects {n_expected} dataset path(s), "
            f"got {len(dataset_paths)}"
        )
    model_kwargs = {k: v for k, v in OmegaConf.to_container(conf.MODEL).items()
                    if k != "arch"}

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

    # One parquet → single cohort (Paper 1); several → joint cohorts (Paper 2)
    dataset = DynamicFunctionalConnectivityDataset(
        data_file=dataset_paths[0] if len(dataset_paths) == 1 else dataset_paths,
        **OmegaConf.to_container(conf.DATASET),
    )

    run_seed = conf.TRAIN.get("seed", None)
    if run_seed is not None:
        run_seed = int(run_seed)
        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)
        if is_primary(rank):
            logging.info(f"Run seed : {run_seed}")

    train_set, val_set, n_train_subj, n_val_subj = subject_level_split(
        dataset, val_frac=0.2, seed=42
    )


    if (dataset.crop_len is not None and dataset.crop_mode == "random") \
            or dataset.run_start == "random":
        val_base = copy.copy(dataset)          
        val_base.crop_mode = "onset"
        val_base.run_start = "onset"
        val_set = Subset(val_base, val_set.indices)
        if is_primary(rank):
            logging.info(f"Crop: {dataset.crop_len} of {dataset.max_timepoints} windows "
                         f"(train random start, val onset)")

    if is_primary(rank):
        logging.info(
            f"Dataset: {len(dataset):,} samples | "
            f"Train: {len(train_set):,} ({n_train_subj} subjects) | "
            f"Val: {len(val_set):,} ({n_val_subj} subjects)"
        )

    sampler_seed  = 42 if run_seed is None else run_seed
    train_sampler = make_sampler(train_set, rank, world_size, shuffle=True,
                                 seed=sampler_seed)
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
        logging.info(
            f"Building model (arch={arch}, "
            f"engine={conf.MODEL.get('engine', 'latent_sde')}) ..."
        )

    if arch == "bdc":
        from backbone.model_graph_ode import BrainDynamicsModel
        model = BrainDynamicsModel(**model_kwargs).to(device)
    else:
        from backbone.model_network_sde import NetworkDynamicsClassifier
        model_kwargs.pop("n_classes", None)
        model_kwargs.pop("cohort_classes", None)
        if abs(model_kwargs.get("window_dt", dataset.tr_common)
               - dataset.tr_common) > 1e-9:
            raise ValueError(
                "MODEL.window_dt must equal DATASET.tr_common "
                f"({model_kwargs['window_dt']} vs {dataset.tr_common})"
            )
        model_kwargs["window_dt"] = dataset.tr_common
        model = NetworkDynamicsClassifier(
            n_classes=dataset.n_classes,
            cohort_classes=dataset.cohort_classes,
            **model_kwargs,
        ).to(device)
    model = wrap_model(model, rank)

    if is_primary(rank):
        n_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        logging.info(f"Trainable parameters: {n_params:,}")

    # Base lambda_fit from config — annealed per epoch in training loop.
    base_lambda_fit = float(conf.TRAIN.get("lambda_fit", 0.1))

    if arch == "bdc":
        from backbone.losses import ModelLoss
        criterion = ModelLoss(
            lambda_con=float(conf.TRAIN.get("lambda_con",    0.1)),
            lambda_fit=base_lambda_fit,
            lambda_align=float(conf.TRAIN.get("lambda_align", 0.0)),
            lambda_kl=float(conf.TRAIN.get("lambda_kl",      0.01)),
            temperature=float(conf.TRAIN.get("temperature",  0.07)),
        )
    else:
        from backbone.losses import P2DynLoss
        criterion = P2DynLoss(
            cohort_classes=dataset.cohort_classes,
            lambda_gen=float(conf.TRAIN.get("lambda_gen", 0.1)),
            lambda_rec=float(conf.TRAIN.get("lambda_rec", 1.0)),
            lambda_stat=float(conf.TRAIN.get("lambda_stat", 0.0)),
        )

    n_epochs = int(conf.TRAIN.epochs)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(conf.TRAIN.base_lr),
        weight_decay=float(conf.TRAIN.weight_decay),
    )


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

    select_metric = str(conf.TRAIN.get("select_metric", "loss"))
    best_score    = float("inf")

    patience   = int(conf.TRAIN.get("patience", 15))
    no_improve = 0

    if is_primary(rank):
        logging.info(f"Early stopping patience: {patience} epochs")

    for epoch in range(n_epochs):
        t_epoch = time.time()

        if arch == "bdc":
            anneal  = max(0.1, 1.0 - max(0, epoch - 20) / 80.0)
            criterion.lambda_fit = base_lambda_fit * anneal

        if is_distributed():
            train_sampler.set_epoch(epoch)

        metrics = {
            phase: {"loss": 0.0, "acc": 0.0, "samples": 0, "terms": {}}
            for phase in ("train", "val")
        }

        for phase in ("train", "val"):
            model.train() if phase == "train" else model.eval()

            for batch_idx, batch in enumerate(dataloaders[phase]):
                dfc    = batch["dfc"].to(device,    non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                extra  = {}
                if arch != "bdc":
                    extra["cohorts"] = batch["cohorts"].to(device, non_blocking=True)
                    extra["ages"]    = batch["ages"].to(device, non_blocking=True)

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
                        output = (model(dfc) if arch == "bdc" else
                                  model(dfc, extra["ages"], extra["cohorts"]))
                        if torch.isnan(output.logits).any():
                            logging.warning(
                                f"NaN in logits at epoch {epoch+1} "
                                f"batch {batch_idx} — skipping batch"
                            )
                            continue
                        terms = criterion(output, labels, **extra)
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
                for k, v in terms.items():
                    if k != "loss":
                        metrics[phase]["terms"][k] = (
                            metrics[phase]["terms"].get(k, 0.0)
                            + v.item() * B_actual)

        metrics = reduce_metrics(metrics, rank)

        train_loss = metrics["train"]["loss"] / metrics["train"]["samples"]
        train_acc  = metrics["train"]["acc"]  / metrics["train"]["samples"]
        val_loss   = metrics["val"]["loss"]   / metrics["val"]["samples"]
        val_acc    = metrics["val"]["acc"]    / metrics["val"]["samples"]
        elapsed    = time.time() - t_epoch
        avg_terms  = {
            phase: {k: v / metrics[phase]["samples"]
                    for k, v in metrics[phase]["terms"].items()}
            for phase in ("train", "val")
        }
        if select_metric == "loss":
            score = val_loss
        elif select_metric == "acc":
            score = -val_acc
        else:
            score = avg_terms["val"][select_metric]

        if is_primary(rank):
            logging.info(
                f"Epoch {epoch+1:3d}/{n_epochs} | "
                f"LR: {scheduler.get_last_lr()[0]:.6f} | "
                f"Train  loss: {train_loss:.4f}  acc: {train_acc:.4f} | "
                f"Val    loss: {val_loss:.4f}  acc: {val_acc:.4f} | "
                f"{elapsed:.1f}s"
            )
            for phase in ("train", "val"):
                term_str = "  ".join(
                    f"{k}: {v:.4f}" for k, v in avg_terms[phase].items()
                )
                logging.info(f"     {phase:>5} terms | {term_str}")

            if use_wandb:
                log_dict = {
                    "epoch":      epoch + 1,
                    "train_loss": train_loss,
                    "train_acc":  train_acc,
                    "val_loss":   val_loss,
                    "val_acc":    val_acc,
                    "lr":         scheduler.get_last_lr()[0],
                }
                for phase in ("train", "val"):
                    log_dict.update({f"{phase}_{k}": v
                                     for k, v in avg_terms[phase].items()})
                wandb.log(log_dict)

            if save_flag and score < best_score:
                best_score    = score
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
            f"Best val acc:  {best_val_acc:.4f} | "
            f"selected on val {select_metric}"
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
            "  python scripts/train.py -c config.yaml -t data.parquet "
            "-s ./ckpt -l ./logs\n\n"
            "Multi-GPU:\n"
            "  torchrun --nproc_per_node=4 scripts/train.py "
            "-c config.yaml -t data.parquet -s ./ckpt -l ./logs"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-c", "--config",   required=True,
                        help="Path to OmegaConf YAML config file")
    parser.add_argument("-t", "--dataset",  required=True, nargs="+",
                        help="Parquet metadata file. For MODEL.arch "
                             "'network_dyn': HCP-YA parquet, then "
                             "HCP-Aging parquet")
    # Defaults for -s / -l come from .env (NGD_CKPT_DIR, NGD_LOG_DIR)
    from lib.env import load_env
    load_env()
    ckpt_default = os.environ.get("NGD_CKPT_DIR")
    log_default  = os.environ.get("NGD_LOG_DIR")
    parser.add_argument("-s", "--save_dir", default=ckpt_default,
                        required=ckpt_default is None,
                        help="Directory for model checkpoints "
                             "(default: NGD_CKPT_DIR from .env)")
    parser.add_argument("-l", "--log_dir",  default=log_default,
                        required=log_default is None,
                        help="Directory for log files "
                             "(default: NGD_LOG_DIR from .env)")
    args = parser.parse_args()

    if os.environ.get("LOCAL_RANK", "0") == "0":
        try:
            from lib.system_info import SystemInfoPrinter
            SystemInfoPrinter().print_info()
        except ImportError:
            pass

    main(args)



