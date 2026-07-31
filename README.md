# ACP-R: Adaptive Contextual Profit-Aware Optimization for Business-Aligned Recommender Systems

PyTorch code for **ACP-R**, an adaptive revenue-aware training framework that learns instance-dependent profit weights \(\alpha_{ui}=\phi(\cdot)\) from user, item, temporal, and business-context features. The repo also includes fixed-\(\alpha\) revenue-aware losses (RevBCE / RevBPR) and post-hoc revenue-weighted reranking (RWR), so loss-level business alignment can be compared against ranking-time heuristics.

**Models:** MF, NCF, Hybrid, BPR  
**Datasets:** UCI Online Retail, Amazon Beauty, RetailRocket  
**Metrics:** NDCG@K and Revenue@K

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

Output: `figures/` (Pareto scatter, α/β sensitivity, revenue heatmap, latency bar, adaptive ablation bars, `best_variant_summary.csv`).


### Adaptive ACP-R experiments

The `acpr/` package implements **ACP-R** (Adaptive Contextual Profit-aware Recommendation):

```bash
# Base vs fixed-alpha vs ACP-R for one model/dataset
python -m acpr.main_acpr --dataset uci --model MF
python -m acpr.main_acpr --dataset retailrocket --model BPR

# Feature ablations for phi(.)
python -m acpr.main_acpr --dataset uci --model MF --no-temporal
python -m acpr.main_acpr --dataset uci --model MF --no-user-emb
python -m acpr.main_acpr --dataset uci --model MF --no-context

# Merge all acpr_*.csv under results/ (also reads legacy phase2_*.csv)
python -m acpr.merge_results
```

Models: `MF`, `NCF`, `Hybrid`, `BPR`. Datasets: `uci`, `amazon`, `retailrocket`.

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
| `acpr/` | ACP-R adaptive training (`alpha_ui = phi(...)`) + merge utilities |
| `download_data.py` | Fetch datasets |

## Algorithms

- **Base** – standard loss (BCE/BPR)
- **RevLoss / RevBPR** – fixed-α revenue-aware loss
- **PostRev** – post-hoc RWR reranking (β > 0)
- **RevLoss+PostRev** – combined
- **ACP-R** (`acpr/`) – instance-dependent α_ui from user/item/temporal/context features

## License

MIT (or as specified for your paper).
