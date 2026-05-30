import argparse
import json
import logging
import os
import time
from datetime import datetime

import torch
from tqdm import tqdm

from models import ModelConfig, build_model
from utils import (
    count_parameters,
    create_optimizer,
    format_number,
    load_training_checkpoint,
    save_training_checkpoint,
    setup_logger,
    setup_seed,
)

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)


def is_main_process():
    return True


def create_dataloaders(args):
    from graph_dataset import create_pretrain_dataloaders

    return create_pretrain_dataloaders(
        dataset=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


def _move_targets_to_device(targets, device):
    if targets is None:
        return None
    return {key: value.to(device) for key, value in targets.items()}


def evaluate_pretrain(model, dataloader, device, args):
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Validating"):
            if batch_data is None:
                continue

            graph, x, targets, _, _, _, _ = batch_data

            graph = graph.to(device)
            x = x.to(device)
            targets = _move_targets_to_device(targets, device)

            loss, _, _, _, _, _ = model(graph, x, targets=targets)
            if isinstance(loss, torch.Tensor):
                total_loss += loss.item()
                num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0.0


def pretrain(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    max_epoch,
    args,
    use_scheduler=False,
    std_logger=None,
    checkpoint_dir=None,
    early_stopping=False,
    patience=10,
):
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(os.path.join(checkpoint_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=4)

    scheduler = None
    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epoch, eta_min=1e-5)

    best_val_loss = float("inf")
    patience_counter = 0
    train_start_time = time.perf_counter()

    for epoch in range(max_epoch):
        epoch_start_time = time.perf_counter()
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epoch} [Train]")
        for batch_data in pbar:
            if batch_data is None:
                continue

            batched_graph, x, targets, _batched_labels, _node_idx, _, _ = batch_data

            batched_graph = batched_graph.to(device)
            x = x.to(device)
            targets = _move_targets_to_device(targets, device)

            optimizer.zero_grad()
            loss, _, _, _, _, _ = model(
                batched_graph,
                x,
                targets=targets,
            )

            if isinstance(loss, torch.Tensor):
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                num_batches += 1
                pbar.set_postfix(loss=loss.item())

        avg_train_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        avg_val_loss = evaluate_pretrain(model, val_loader, device, args)

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if checkpoint_dir and is_main_process():
            save_training_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                avg_val_loss,
                best_val_loss,
                checkpoint_dir,
                is_best,
                save_every=10,
            )

        if scheduler is not None:
            scheduler.step()

        epoch_time_sec = time.perf_counter() - epoch_start_time
        if is_main_process() and std_logger:
            std_logger.info(
                f"Epoch {epoch + 1}/{max_epoch} | "
                f"train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} | "
                f"best_val_loss={best_val_loss:.4f} | time={epoch_time_sec:.2f}s"
            )

        if early_stopping and patience_counter >= patience:
            if std_logger:
                std_logger.info(f"Early stopping after {patience} epochs without improvement")
            break

    if checkpoint_dir and is_main_process():
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, "final_model.pt"))

    total_train_time_sec = time.perf_counter() - train_start_time
    if is_main_process() and std_logger:
        std_logger.info(f"Pretraining time: {total_train_time_sec:.2f}s")
        std_logger.info(f"Best validation loss: {best_val_loss:.4f}")

    return model.state_dict(), checkpoint_dir, best_val_loss


def parse_args():
    from graph_dataset import dataset_choices

    parser = argparse.ArgumentParser(description="BRepMAE pretraining")

    parser.add_argument("--dataset", type=str, choices=dataset_choices(), default="combined_pretrain")
    parser.add_argument("--checkpoint_dir", type=str, default=None)

    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--max_epoch", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mask_rate", type=float, default=0.8)

    parser.add_argument("--early_stopping", action="store_true")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--resume_from", type=str, default=None)

    return parser.parse_args()


def main(args):
    from graph_dataset import get_dataset_spec

    spec = get_dataset_spec(args.dataset)
    args.dataset_name = spec.name
    args.attr_stat_path = str(spec.attr_stat_path)
    if args.checkpoint_dir is None:
        args.checkpoint_dir = spec.checkpoint_dir

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu")

    time_str = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name_parts = [
        "pretrain",
        args.dataset_name,
        f"mr{args.mask_rate}",
        time_str,
    ]
    run_name = "-".join(run_name_parts)

    log_dir = os.path.join(args.checkpoint_dir, run_name)
    os.makedirs(log_dir, exist_ok=True)

    std_logger = setup_logger(os.path.join(log_dir, "pretrain.log"))
    std_logger.info(f"Run name: {run_name}")
    std_logger.info(f"Log directory: {log_dir}")

    setup_seed(args.seed)

    train_loader, val_loader = create_dataloaders(args)

    attr_stat_path = args.attr_stat_path
    if not os.path.exists(attr_stat_path):
        raise FileNotFoundError(f"Attribute statistics file not found: {attr_stat_path}")

    with open(attr_stat_path, "r") as f:
        attr_stat = json.load(f)
    args.num_features = len(attr_stat["mean_face_attr"])
    args.edge_attr_dim = len(attr_stat["mean_edge_attr"])
    args.aabb_raw_dim = len(attr_stat["mean_face_aabb"])

    model_config = ModelConfig.from_args(args)
    model = build_model(model_config).to(device)

    total_params, trainable_params = count_parameters(model)
    std_logger.info(f"Params (total/trainable): {format_number(total_params)} / {format_number(trainable_params)}")

    optimizer = create_optimizer(opt="adamw", model=model, lr=args.lr, weight_decay=1e-5)

    if args.resume_from:
        load_training_checkpoint(args.resume_from, model, optimizer)
        std_logger.info(f"Resumed from checkpoint: {args.resume_from}")

    pretrain(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        max_epoch=args.max_epoch,
        args=args,
        use_scheduler=True,
        std_logger=std_logger,
        checkpoint_dir=log_dir,
        early_stopping=args.early_stopping,
        patience=args.patience,
    )


if __name__ == "__main__":
    main(parse_args())
