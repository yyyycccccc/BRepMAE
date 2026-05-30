import argparse
import copy
import logging
import os
import time
from datetime import datetime

import torch
from tqdm import tqdm

from models import ModelConfig, build_model
from models.finetune_model import FinetuneWrapper
from utils import (
    count_parameters,
    create_optimizer,
    format_number,
    save_training_checkpoint,
    setup_logger,
    setup_seed,
)

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)


class WandbLogger:
    def __init__(self, project, args, group=None, name=None):
        import wandb

        config = vars(args).copy()
        config.pop("device", None)
        self.run = wandb.init(project=project, group=group, name=name, config=config)

    def is_valid(self):
        return self.run is not None

    def log(self, stats, step=None):
        if step is None:
            self.run.log(stats)
        else:
            self.run.log(stats, step=int(step))

    def finish(self):
        if self.is_valid():
            self.run.finish()


def setup_device(args):
    args.device = f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu"
    if args.device != "cpu":
        torch.cuda.set_device(args.device)


def create_dataloaders(args):
    from graph_dataset import create_finetune_dataloaders

    return create_finetune_dataloaders(
        dataset=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


def _unpack_batch(batch_data, logger=None):
    batched_graph, node_feat, targets, labels, node_idx, _, _ = batch_data
    return batched_graph, node_feat, targets, labels, node_idx


def _valid_predictions(pred, labels, num_classes, classification_level):
    if classification_level == "node":
        valid_mask = (labels != -1) & (labels >= 0) & (labels < num_classes)
    else:
        valid_mask = (labels >= 0) & (labels < num_classes)
    if valid_mask.sum() == 0:
        return None, None
    return pred[valid_mask], labels[valid_mask]


def evaluate(model, dataloader, device, criterion, num_classes, classification_level="node"):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    num_loss_batches = 0
    confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.long, device=device)

    with torch.no_grad():
        for batch_data in dataloader:
            unpacked = _unpack_batch(batch_data)
            if unpacked is None:
                continue
            batched_graph, node_feat, _targets_dict, labels, _node_idx = unpacked

            batched_graph = batched_graph.to(device)
            node_feat = node_feat.to(device)
            labels = labels.to(device)

            pred = model(batched_graph, node_feat)
            valid_pred, valid_labels = _valid_predictions(pred, labels, num_classes, classification_level)
            if valid_pred is None:
                continue

            loss = criterion(valid_pred, valid_labels)
            total_loss += loss.item()
            num_loss_batches += 1

            predicted = torch.argmax(valid_pred, dim=1)
            total_correct += (predicted == valid_labels).sum().item()
            total_samples += valid_labels.size(0)

            for true_label, pred_label in zip(valid_labels.tolist(), predicted.tolist()):
                if 0 <= true_label < num_classes and 0 <= pred_label < num_classes:
                    confusion_matrix[true_label, pred_label] += 1

    if total_samples == 0:
        return 0.0, 0.0, 0.0

    accuracy = total_correct / total_samples
    avg_loss = total_loss / num_loss_batches if num_loss_batches > 0 else 0.0

    tp = torch.diag(confusion_matrix)
    fp = confusion_matrix.sum(dim=0) - tp
    fn = confusion_matrix.sum(dim=1) - tp
    iou = tp / (tp + fp + fn + 1e-8)
    valid_iou_mask = (tp + fp + fn) > 0
    miou = iou[valid_iou_mask].mean().item() if valid_iou_mask.any() else 0.0
    return avg_loss, accuracy, miou


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    max_epoch,
    num_classes,
    classification_level="node",
    use_scheduler=False,
    std_logger=None,
    wandb_container=None,
    checkpoint_dir=None,
    early_stopping=False,
    patience=10,
):
    best_val_acc = 0.0
    best_model_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    train_start_time = time.perf_counter()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epoch) if use_scheduler else None

    for epoch in range(max_epoch):
        epoch_start_time = time.perf_counter()
        model.train()
        total_loss = 0.0
        num_loss_batches = 0
        epoch_correct = 0
        epoch_samples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epoch}")
        for batch_data in pbar:
            unpacked = _unpack_batch(batch_data, std_logger)
            if unpacked is None:
                continue
            batched_graph, node_feat, _targets_dict, labels, _node_idx = unpacked

            batched_graph = batched_graph.to(device)
            node_feat = node_feat.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            pred = model(batched_graph, node_feat)
            valid_pred, valid_labels = _valid_predictions(pred, labels, num_classes, classification_level)
            if valid_pred is None:
                continue

            loss = criterion(valid_pred, valid_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_loss_batches += 1
            predicted = torch.argmax(valid_pred, dim=1)
            epoch_correct += (predicted == valid_labels).sum().item()
            epoch_samples += valid_labels.size(0)
            current_acc = epoch_correct / epoch_samples if epoch_samples > 0 else 0.0
            pbar.set_postfix(loss=loss.item(), acc=current_acc)

        val_loss, val_acc, val_miou = evaluate(model, val_loader, device, criterion, num_classes, classification_level)
        if scheduler is not None:
            scheduler.step()

        avg_train_loss = total_loss / num_loss_batches if num_loss_batches > 0 else 0.0
        avg_train_acc = epoch_correct / epoch_samples if epoch_samples > 0 else 0.0

        log_data = {
            "lr": optimizer.param_groups[0]["lr"],
            "train/loss": avg_train_loss,
            "train/acc": avg_train_acc,
            "val/loss": val_loss,
            "val/acc": val_acc,
            "val/miou": val_miou,
        }
        if wandb_container and wandb_container.is_valid():
            wandb_container.log(log_data, step=epoch)

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if checkpoint_dir:
            save_training_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                val_acc,
                best_val_acc,
                checkpoint_dir,
                is_best,
                save_every=5,
            )

        epoch_time_sec = time.perf_counter() - epoch_start_time
        if std_logger:
            std_logger.info(
                f"Epoch {epoch + 1}/{max_epoch} | "
                f"train_loss={avg_train_loss:.4f} | train_acc={avg_train_acc:.4f} | "
                f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_miou={val_miou:.4f} | "
                f"best_val_acc={best_val_acc:.4f} | time={epoch_time_sec:.2f}s"
            )
        if early_stopping and patience_counter >= patience:
            if std_logger:
                std_logger.info(f"Early stopping after {patience} epochs without improvement")
            break

    total_train_time_sec = time.perf_counter() - train_start_time
    if std_logger:
        std_logger.info(f"Finetuning time: {total_train_time_sec:.2f}s")
    return best_model_state, best_val_acc


def test(model, test_loader, device, criterion, num_classes, classification_level, std_logger):
    test_loss, test_acc, test_miou = evaluate(model, test_loader, device, criterion, num_classes, classification_level)
    std_logger.info(f"Test: loss={test_loss:.4f} | acc={test_acc:.4f} | miou={test_miou:.4f}")
    return test_loss, test_acc, test_miou


def main_finetune(args):
    from graph_dataset import get_dataset_spec

    spec = get_dataset_spec(args.dataset)
    args.dataset_name = spec.name
    if args.checkpoint_dir is None:
        args.checkpoint_dir = "checkpoints"

    time_str = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name_parts = [
        "finetune",
        args.dataset_name,
        args.dataset,
        args.classification_level,
        f"head{args.head_type}",
        f"lr{args.lr}",
        f"ep{args.max_epoch}",
        time_str,
    ]
    run_name = "-".join(run_name_parts)

    checkpoint_dir = os.path.join(args.checkpoint_dir, f"finetuning-{args.dataset_name}", run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    logger = setup_logger(os.path.join(checkpoint_dir, "finetune.log"))
    logger.info(f"Run name: {run_name}")
    logger.info(f"Checkpoint directory: {checkpoint_dir}")

    setup_seed(args.seed)
    setup_device(args)
    device = torch.device(args.device)

    wandb_container = None
    if args.logging:
        wandb_container = WandbLogger(project=args.wandb_project, group=args.dataset_name, name=run_name, args=args)

    with open(os.path.join(checkpoint_dir, "finetune_config.txt"), "w") as f:
        for arg in vars(args):
            f.write(f"{arg}: {getattr(args, arg)}\n")

    model_config = ModelConfig.from_args(args)
    base_model = build_model(model_config)

    if args.load_pretrain and args.pretrain_path and os.path.exists(args.pretrain_path):
        checkpoint = torch.load(args.pretrain_path, map_location="cpu")
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        if state_dict and list(state_dict.keys())[0].startswith("module."):
            state_dict = {key[7:]: value for key, value in state_dict.items()}
        base_model.load_state_dict(state_dict, strict=False)
        logger.info("Loaded pretrained weights")
    else:
        logger.info("Training from scratch")

    encoder = getattr(base_model, "encoder", None)
    feature_processor = getattr(base_model, "feature_processor", None)
    hidden_dim = getattr(base_model, "hidden_dim", model_config.num_hidden)
    if encoder is None:
        logger.error("Could not extract encoder from the base model")
        return

    finetune_model = FinetuneWrapper(
        encoder=encoder,
        hidden_dim=hidden_dim,
        num_classes=args.num_classes,
        feature_processor=feature_processor,
        encoder_type=model_config.encoder,
        use_virtual_node=True,
        classification_level=args.classification_level,
        fusion_dim=getattr(base_model, "fusion_dim", model_config.num_hidden),
        head_type=args.head_type,
        head_hidden_dim=1024,
        head_dropout=0.5,
    ).to(device)

    if args.freeze_encoder:
        for param in finetune_model.encoder.parameters():
            param.requires_grad = False
        if getattr(finetune_model, "feature_processor", None) is not None:
            for param in finetune_model.feature_processor.parameters():
                param.requires_grad = False

    total_params, trainable_params = count_parameters(finetune_model)
    logger.info(f"Params (total/trainable): {format_number(total_params)} / {format_number(trainable_params)}")

    criterion = torch.nn.CrossEntropyLoss()
    train_loader, val_loader, test_loader = create_dataloaders(args)

    optimizer = create_optimizer(opt="adamw", model=finetune_model, lr=args.lr, weight_decay=1e-4)

    best_model_state, best_val_acc = train(
        model=finetune_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        max_epoch=args.max_epoch,
        num_classes=args.num_classes,
        classification_level=args.classification_level,
        use_scheduler=False,
        std_logger=logger,
        wandb_container=wandb_container,
        checkpoint_dir=checkpoint_dir,
        early_stopping=args.early_stopping,
        patience=args.patience,
    )

    finetune_model.load_state_dict(best_model_state)

    if test_loader is not None:
        test_loss, test_acc, test_miou = test(
            finetune_model,
            test_loader,
            device,
            criterion,
            args.num_classes,
            args.classification_level,
            logger,
        )
    else:
        test_loss, test_acc, test_miou = 0.0, 0.0, 0.0

    best_model_path = os.path.join(checkpoint_dir, f"finetune_best_val{best_val_acc:.4f}_test{test_acc:.4f}.pt")
    torch.save(finetune_model.state_dict(), best_model_path)
    logger.info(f"Saved model: {best_model_path}")

    if wandb_container and wandb_container.is_valid():
        wandb_container.log({
            "test/best_val_acc": best_val_acc,
            "test/loss": test_loss,
            "test/acc": test_acc,
            "test/miou": test_miou,
        })
        wandb_container.finish()


def parse_args():
    from graph_dataset import dataset_choices

    parser = argparse.ArgumentParser(description="BRepMAE finetuning")

    path_group = parser.add_argument_group("Data and paths")
    path_group.add_argument("--dataset", type=str, choices=dataset_choices(), default="mfcad2")
    path_group.add_argument("--pretrain_path", type=str, required=True)
    path_group.add_argument("--no-load-pretrain", dest="load_pretrain", action="store_false")
    path_group.add_argument("--checkpoint_dir", type=str, default=None)

    exec_group = parser.add_argument_group("Execution")
    exec_group.add_argument("--device", type=int, default=0)
    exec_group.add_argument("--seed", type=int, default=0)
    exec_group.add_argument("--batch_size", type=int, default=8)
    exec_group.add_argument("--num_workers", type=int, default=0)

    train_group = parser.add_argument_group("Training")
    train_group.add_argument("--max_epoch", type=int, default=50)
    train_group.add_argument("--lr", type=float, default=0.0005)
    train_group.add_argument("--freeze_encoder", action="store_true")
    train_group.add_argument("--early_stopping", action="store_true")
    train_group.add_argument("--patience", type=int, default=10)

    model_group = parser.add_argument_group("Model")
    model_group.add_argument("--num_classes", type=int, default=25)

    head_group = parser.add_argument_group("Classification head")
    head_group.add_argument("--head_type", type=str, default="mlp3", choices=["linear", "mlp2", "mlp3"])

    other_group = parser.add_argument_group("Other")
    other_group.add_argument("--logging", action="store_true")
    other_group.add_argument("--wandb_project", type=str, default="BRepMAE-finetune")

    classification_group = parser.add_argument_group("Classification")
    classification_group.add_argument("--classification_level", type=str, choices=["node", "graph"], default="node")

    return parser.parse_args()


if __name__ == "__main__":
    main_finetune(parse_args())
