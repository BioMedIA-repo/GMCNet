"""推理用数据准备：从 TSV 构建序列特征，并与预计算的 ESM 缓存对齐。"""

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
AA_TO_ID = {aa: idx + 1 for idx, aa in enumerate(AA_ORDER)}

BLOSUM_DICT = {
    "A": [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    "R": [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    "N": [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    "D": [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    "C": [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    "Q": [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    "E": [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    "G": [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    "H": [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    "I": [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    "L": [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    "K": [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    "M": [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    "F": [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    "P": [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    "S": [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    "T": [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    "W": [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    "Y": [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    "V": [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
}


def normalize_seq(seq: str) -> str:
    s = (seq or "").strip().upper()
    return "".join(ch for ch in s if ch.isalpha())


def pad_or_trunc(seq: str, max_len=50, keep_head=True):
    s = normalize_seq(seq)
    if len(s) > max_len:
        s = s[:max_len] if keep_head else s[-max_len:]
    if len(s) < max_len:
        s = s + ("X" * (max_len - len(s)))
    return s


def seq_to_ids(seq: str, max_len=50):
    s = pad_or_trunc(seq, max_len=max_len, keep_head=True)
    return [AA_TO_ID.get(ch, 0) for ch in s]


def seq_to_blosum(seq: str, max_len=50):
    s = pad_or_trunc(seq, max_len=max_len, keep_head=True)
    rows = []
    for ch in s:
        rows.append(BLOSUM_DICT[ch] if ch in BLOSUM_DICT else [0] * 20)
    return rows


def seq_to_global_features(seq: str, max_len=50):
    s = normalize_seq(seq)
    valid_len = max(1, min(len(s), max_len))
    clipped = s[:max_len]
    groups = [
        "AILMFWV",
        "STNQYC",
        "KRH",
        "DE",
        "G",
        "P",
        "FWYH",
        "CM",
        "AGST",
        "ILV",
    ]
    feats = [float(valid_len) / float(max_len)]
    for aa_set in groups:
        cnt = sum(1 for ch in clipped if ch in aa_set)
        feats.append(float(cnt) / float(valid_len))
    return feats


def read_tsv(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError("文件不存在: {}".format(path))
    df = pd.read_csv(path, sep="\t")
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("TSV 必须包含 text 与 label 两列: {}".format(path))
    return df[["text", "label"]].copy()


def build_arrays_from_df(df, max_len=50):
    seqs = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).to_numpy(dtype=np.int64)
    seq_ids = np.array([seq_to_ids(s, max_len=max_len) for s in seqs], dtype=np.int64)
    blosum = np.array([seq_to_blosum(s, max_len=max_len) for s in seqs], dtype=np.float32)
    global_feats = np.array(
        [seq_to_global_features(s, max_len=max_len) for s in seqs], dtype=np.float32
    )
    return seq_ids, blosum, global_feats, labels, seqs


class PeptideDataset(Dataset):
    def __init__(self, seq_ids, blosum, global_feats, labels, esm_feats):
        self.seq_ids = torch.tensor(seq_ids, dtype=torch.long)
        self.blosum = torch.tensor(blosum, dtype=torch.float32)
        self.global_feats = torch.tensor(global_feats, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.esm_feats = torch.tensor(esm_feats, dtype=torch.float32)

    def __len__(self):
        return self.seq_ids.size(0)

    def __getitem__(self, idx):
        return (
            self.seq_ids[idx],
            self.blosum[idx],
            self.esm_feats[idx],
            self.global_feats[idx],
            self.labels[idx],
        )
