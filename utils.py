import logging
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch import optim as optim

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)


def create_activation(name):
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "prelu":
        return nn.PReLU()
    if name == "selu":
        return nn.SELU()
    if name == "elu":
        return nn.ELU()
    if name == "silu":
        return nn.SiLU()
    if name is None:
        return nn.Identity()
    raise NotImplementedError(f"{name} is not implemented.")


def identity_norm(x):
    def func(x):
        return x
    return func


def create_norm(name):
    if name == "layernorm":
        return nn.LayerNorm
    if name == "batchnorm":
        return nn.BatchNorm1d
    if name == "identity":
        return identity_norm
    return None


def create_optimizer(opt, model, lr, weight_decay):
    opt_name = opt.lower().split("_")[-1]
    opt_args = {"lr": lr, "weight_decay": weight_decay}
    if opt_name == "adam":
        return optim.Adam(model.parameters(), **opt_args)
    if opt_name == "adamw":
        return optim.AdamW(model.parameters(), **opt_args)
    if opt_name == "adadelta":
        return optim.Adadelta(model.parameters(), **opt_args)
    if opt_name == "sgd":
        opt_args["momentum"] = 0.9
        return optim.SGD(model.parameters(), **opt_args)
    raise NotImplementedError(f"Invalid optimizer: {opt}")


def count_parameters(model: nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_number(num: int) -> str:
    return f"{int(num):,}"


def setup_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup_logger(log_file_path):
    log_dir = os.path.dirname(log_file_path)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(log_file_path, mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def save_training_checkpoint(model, optimizer, scheduler, epoch, metric, best_metric, checkpoint_dir, is_best, save_every):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metric": metric,
        "best_metric": best_metric,
    }
    if (epoch + 1) % save_every == 0:
        torch.save(checkpoint, os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch + 1:03d}.pt"))
    if is_best:
        torch.save(checkpoint, os.path.join(checkpoint_dir, "checkpoint_best.pt"))


def load_training_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint
