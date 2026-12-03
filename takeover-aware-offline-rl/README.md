# Takeover-Aware Offline Reinforcement Learning for Music Recommendation on Yambda-50M

**Interactive demo:**  https://github.com/Maanasa-N/reinforcement-learning/tree/main/takeover-aware-offline-rl

## Problem

A *takeover* happens when a user is listening to a run of recommended tracks and then picks a song of their own in the same session. On Yambda-50M this happens after 33.2% of recommendation runs (530,579 takeovers). Takeovers show what the user actually wanted at the moment the recommender failed. This project adds that signal to offline RL:

- **A**: a terminal penalty on runs that end in a takeover
- **B**: same-state preference pairs (skipped recommendation ≺ the track the user chose), added to the critic loss
- **C**: an imitation loss on the user's own picks, with extra weight on takeover picks

The scorer is trained with IQL and late-fused with a personal listening-history score.

## Results (test day, NDCG@10)

| Model | Listen+ | Takeover slice |
|---|---|---|
| Sequential rules (SR) | 0.082 | 0.018 |
| Personal History | 0.059 | 0.152 |
| SASRec | 0.036 | 0.026 |
| IQL + A + B + C | 0.100 | 0.142 |
| **IQL + A + B + C + History fusion** | **0.098** | **0.150** |

The fused model beats History by +0.039 on Listen+ (significant) and ties it on the takeover slice. The full test-day results for every method are in `demo/full/final_results.json`.

## Repository layout

| Folder | Contents |
|---|---|
| `notebooks/` | The six notebooks, run in order: 01 data understanding and preprocessing → 02 baselines → 03 RL baselines → 04 takeover ideas → 05 offline estimates → 06 history fusion |
| `Output/` | Saved result tables from each stage: `baselines/` (notebook 02), `rl_runs/` (03–04), `ope/` (05), `fusion/` (06) |
| `demo/` | `app/`: the "Made for you" demo app, online version (results for three listeners precomputed with the trained model). `live/`: the same app run locally with the trained model. `Takeover_RL_Demo.html`: an earlier replay demo. `full/`: test-day results and rankings |
| `figures/` | `design/`: high-level and low-level architecture diagrams. `results/`: dataset analysis figures |

## Running

**Data.** Download Yambda-50M from Hugging Face (`yandex/yambda`, `flat/50m`) and place the parquet files in `Dataset/`. The data is not included in this repository because of its size. The notebooks were run on Kaggle (GPU for SASRec and the RL models).

**Requirements.** Python 3.10+ with `numpy`, `pandas`, `pyarrow>=15`, `scipy`, `torch`, `matplotlib`.

**Demo.**
- Use the interactive demo link above. It opens `demo/app/`, which shows three listeners with answers computed in advance by the trained model.

## Acknowledgement

The base MDP on Yambda follows Matveev et al. (2026, arXiv:2607.02818). Dataset: Yambda-50M by Yandex (arXiv:2505.22238).
