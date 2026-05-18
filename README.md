# GMCNet — Test-set inference

Reproduces test-set evaluation for 11 peptide classification tasks.

## Directory layout

```
GMCNet/
├── predict.py
├── data_process.py
├── requirements.txt
├── data/
│   └── {task}_test.tsv
├── data_cache/
│   └── {task}_test.npy          # (N, 50, 1280) precomputed ESM features
└── checkpoint/
    └── {task}.pt                # TorchScript weights
```

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.9+. CPU or CUDA.

## Usage

```bash
cd GMCNet
python predict.py --task ACP
python predict.py --task AMP --save_predictions AMP_pred.tsv
```

### Tasks

`AMP`, `antibacterial`, `antifungal`, `antiviral`, `anticancer`, `anti-mammalian-cells`, `ACP`, `AIP`, `CPP`, `Bitter`, `AHT`

### Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--task` | (required) | Task name |
| `--batch_size` | 64 | Batch size |
| `--max_len` | 50 | Sequence length |
| `--threshold` | per-task default in `predict.py` | Classification threshold |
| `--save_predictions` | — | Output TSV with `probability`, `prediction` |

## Data format

- **TSV**: tab-separated, columns `text` (sequence), `label` (0/1)
- **NPY**: float32 array, shape `(N, 50, 1280)`, row order matches TSV
