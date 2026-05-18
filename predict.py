#!/usr/bin/env python3
"""
GMCNet 推理：读取测试 TSV、ESM 缓存与 TorchScript 权重，输出指标与可选预测文件。

投稿包布局:
  data/{task}_test.tsv
  data_cache/{task}_test.npy
  checkpoint/{task}.pt

用法: python predict.py --task ACP
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from data_process import PeptideDataset, build_arrays_from_df, read_tsv

GMCNET_ROOT = os.path.dirname(os.path.abspath(__file__))

TASK_CHOICES = [
    "AMP",
    "antibacterial",
    "antifungal",
    "antiviral",
    "anticancer",
    "anti-mammalian-cells",
    "ACP",
    "AIP",
    "CPP",
    "Bitter",
    "AHT",
]

DEFAULT_MAX_LEN = 50

# Validation-set thresholds used at evaluation (override with --threshold).
TASK_THRESHOLDS = {
    "AMP": 0.64,
    "antibacterial": 0.39,
    "antifungal": 0.50,
    "antiviral": 0.56,
    "anticancer": 0.56,
    "anti-mammalian-cells": 0.10,
    "ACP": 0.43,
    "AIP": 0.63,
    "CPP": 0.40,
    "Bitter": 0.24,
    "AHT": 0.67,
}


def resolve_paths(task: str, root: str | None = None) -> dict[str, str]:
    base = root or GMCNET_ROOT
    tsv_primary = os.path.join(base, "data", "{}_test.tsv".format(task))
    tsv_legacy = os.path.join(base, "data", "anti_mammalian_cells_test.tsv")
    if task == "anti-mammalian-cells" and not os.path.isfile(tsv_primary) and os.path.isfile(tsv_legacy):
        tsv_path = tsv_legacy
    else:
        tsv_path = tsv_primary
    return {
        "checkpoint_pt": os.path.join(base, "checkpoint", "{}.pt".format(task)),
        "tsv": tsv_path,
        "esm_npy": os.path.join(base, "data_cache", "{}_test.npy".format(task)),
    }


def load_model(checkpoint_pt: str, device: torch.device):
    if not os.path.isfile(checkpoint_pt):
        raise FileNotFoundError("缺少 TorchScript 权重: {}".format(checkpoint_pt))
    model = torch.jit.load(checkpoint_pt, map_location=device)
    model.eval()
    return model


def build_loader(tsv_path: str, esm_npy_path: str, max_len: int, batch_size: int) -> DataLoader:
    if not os.path.isfile(esm_npy_path):
        raise FileNotFoundError("ESM 特征缓存不存在: {}".format(esm_npy_path))

    df = read_tsv(tsv_path)
    seq_ids, blosum, global_feats, labels, _ = build_arrays_from_df(df, max_len=max_len)
    esm_feats = np.load(esm_npy_path, mmap_mode="r")
    if esm_feats.shape[0] != len(labels):
        raise ValueError(
            "样本数不一致: TSV {} 条, NPY shape[0]={}".format(len(labels), esm_feats.shape[0])
        )
    esm_feats = np.asarray(esm_feats, dtype=np.float32)

    dataset = PeptideDataset(seq_ids, blosum, global_feats, labels, esm_feats)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)


def compute_metrics(y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.0
    return {
        "ACC": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "PREC": precision_score(y_true, y_pred, zero_division=0),
        "RECALL": recall_score(y_true, y_pred, zero_division=0),
        "AUC": auc,
        "CM": confusion_matrix(y_true, y_pred).tolist(),
    }


@torch.no_grad()
def run_inference(model, loader, device, temperature_scale=1.0):
    all_prob = []
    all_true = []
    for batch in loader:
        seq_ids, blosum, esm_feats, global_feats, y = batch
        seq_ids = seq_ids.to(device)
        blosum = blosum.to(device)
        esm_feats = esm_feats.to(device)
        global_feats = global_feats.to(device)
        logits = model(seq_ids, blosum, esm_feats, global_feats)
        prob = torch.sigmoid(logits / float(temperature_scale)).cpu().numpy()
        all_prob.append(prob)
        all_true.append(y.numpy())
    return np.concatenate(all_prob, axis=0), np.concatenate(all_true, axis=0)


def main():
    parser = argparse.ArgumentParser(description="GMCNet 多任务肽段分类推理")
    parser.add_argument("--task", type=str, required=True, choices=TASK_CHOICES)
    parser.add_argument("--root", type=str, default=GMCNET_ROOT)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_len", type=int, default=-1)
    parser.add_argument("--threshold", type=float, default=-1.0)
    parser.add_argument("--temperature_scale", type=float, default=1.0)
    parser.add_argument("--save_predictions", type=str, default="")
    args = parser.parse_args()

    paths = resolve_paths(args.task, args.root)
    for key in ("tsv", "esm_npy"):
        if not os.path.isfile(paths[key]):
            raise FileNotFoundError("{} 不存在: {}".format(key, paths[key]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(paths["checkpoint_pt"], device)

    max_len = int(args.max_len) if args.max_len > 0 else DEFAULT_MAX_LEN
    if args.threshold >= 0.0:
        thr = float(args.threshold)
        thr_source = "command-line"
    else:
        thr = float(TASK_THRESHOLDS[args.task])
        thr_source = "default"

    loader = build_loader(paths["tsv"], paths["esm_npy"], max_len=max_len, batch_size=args.batch_size)

    print("Task: {}".format(args.task))
    print("Root: {}".format(os.path.abspath(args.root)))
    print("Weights: {}".format(os.path.abspath(paths["checkpoint_pt"])))
    print("Device: {}".format(device))
    print("Samples: {}".format(len(loader.dataset)))
    print("Threshold: {:.3f} ({})".format(thr, thr_source))

    probs, labels = run_inference(model, loader, device, temperature_scale=args.temperature_scale)
    metrics = compute_metrics(labels, probs, thr=thr)
    print(
        "ACC={:.4f} REC={:.4f} PRE={:.4f} F1={:.4f} MCC={:.4f} | AUC={:.4f}".format(
            metrics["ACC"],
            metrics["RECALL"],
            metrics["PREC"],
            metrics["F1"],
            metrics["MCC"],
            metrics["AUC"],
        )
    )
    print("Confusion matrix: {}".format(metrics["CM"]))

    if args.save_predictions.strip():
        out = read_tsv(paths["tsv"]).copy()
        out["probability"] = probs
        out["prediction"] = (probs >= thr).astype(int)
        out_path = os.path.abspath(args.save_predictions)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        out.to_csv(out_path, sep="\t", index=False)
        print("Predictions saved: {}".format(out_path))


if __name__ == "__main__":
    main()
