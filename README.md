# Revenue-Aware Recommendation System

PyTorch implementation for studying loss-level revenue awareness vs post-hoc reranking in recommendation systems. Supports UCI Online Retail, Amazon Beauty, and RetailRocket datasets.

## Setup

```bash
pip install -r requirements.txt
```

## Data

Data files are not included. Download them with:

```bash
python download_data.py
```

This fetches:
- **UCI Online Retail** – from UCI ML Repository
- **Amazon Beauty** (5-core reviews + metadata) – from Stanford SNAP
- **RetailRocket** – manual download from [Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset); place `events.csv` in `data/archive (3)/` or `data/`

## Usage

### Run experiments (full grid search)

```bash
# All datasets
python main_colab.py

# Single dataset
python main_colab.py --dataset uci
python main_colab.py --dataset amazon
python main_colab.py --dataset retailrocket
```

### Quick run (fewer epochs)

```bash
python main_colab.py --max-train 5000 --quick
```

### Generate figures from results

```bash
python plot_results.py
```

Output: `figures/` (Pareto scatter, α sensitivity, revenue heatmap, latency bar).

### Colab

Use `run_on_colab.ipynb` or run `main_colab.py` after mounting Drive and placing data in `data/`.

## Project structure

| File | Description |
|------|-------------|
| `main_colab.py` | Grid search over α, β; 4 algorithms × 4 models |
| `data_utils.py` | Data loaders (UCI, Amazon, RetailRocket) |
| `models.py` | MF, NCF, Hybrid, BPR |
| `losses.py` | RevBCELoss (Eq. 1), RevBPRLoss (Eq. 2) |
| `engine.py` | Training, NDCG/Revenue@K, RWR (Eq. 3) |
| `plot_results.py` | Generate publication figures from results |
| `download_data.py` | Fetch datasets |

## Algorithms

- **Base** – standard loss (BCE/BPR)
- **RevLoss** – revenue-aware loss (α > 0)
- **PostRev** – post-hoc RWR reranking (β > 0)
- **RevLoss+PostRev** – combined

## License

MIT (or as specified for your paper).
