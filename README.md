# Sentinel PPO (sentinel-rl)

**Sentinel PPO** is a Dockerized reinforcement learning training framework for producing **Proximal Policy Optimization (PPO)** models used by **Sentinel Core** as its primary trading decision engine.

This repository is responsible for:

- Defining a deterministic trading environment
- Training PPO agents on historical **1-minute BTC candle data**
- Evaluating trained policies offline
- Producing versioned model artifacts for inference inside Sentinel Core

This project **does not** perform live trading, execution, or orchestration.

---

## Why Reinforcement Learning?

Trading decisions are:

- Sequential
- Path-dependent
- Reward-driven rather than label-driven

Supervised learning requires labeled “correct” actions, which do not exist in markets.  
Reinforcement learning instead optimizes **long-term reward** through interaction with an environment.

---

## Why PPO?

Sentinel uses **Proximal Policy Optimization (PPO)** because it provides:

- Stable policy-gradient learning
- Robustness to noisy reward signals
- Controlled policy updates via clipping
- Strong empirical performance across control problems

PPO has become a standard baseline for modern RL systems.

---

## Authoritative References

All references below are peer-reviewed or institutional:

- Schulman et al., *Proximal Policy Optimization Algorithms*  
  https://arxiv.org/abs/1707.06347

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd Ed.)  
  http://incompleteideas.net/book/the-book.html

- Schulman et al., *Generalized Advantage Estimation*  
  https://arxiv.org/abs/1506.02438

- OpenAI Spinning Up — PPO  
  https://spinningup.openai.com/en/latest/algorithms/ppo.html

---

## Project Structure

```

.
├── configs/                  # Future configuration files
├── data/
│   ├── raw/                  # Raw historical CSV candle data
│   └── processed/            # Reserved for future preprocessing
├── docker/
│   ├── Dockerfile
│   └── requirements.txt
├── docker-compose.yml
├── env/
│   └── trading_env.py        # Custom Gymnasium trading environment
├── models/
│   ├── README.txt
│   ├── ppo_trading_v2.zip
│   └── ppo_trading_v3.zip
├── tb_logs/                  # TensorBoard logs
├── training/
│   ├── train.py              # PPO training script
│   └── evaluate.py           # Offline deterministic evaluation
└── evaluation_equity_curve.jpg

```

---

## Training Data Format (1-Minute Candles)

Training uses **closed 1-minute BTC candles** in CSV format.

### Required Schema

```csv
bucket,open,high,low,close,volume
2026-01-07T14:32:00Z,43921.12,43955.40,43890.01,43910.55,12.381
````

Columns:

| Column   | Description                              |
| -------- | ---------------------------------------- |
| `bucket` | ISO-8601 UTC timestamp (minute boundary) |
| `open`   | Opening price                            |
| `high`   | High price                               |
| `low`    | Low price                                |
| `close`  | Closing price                            |
| `volume` | Traded volume                            |

**Requirements**

* Sorted by time (ascending)
* No missing minutes
* No partial candles
* No indicators required in the CSV

Example dataset:


---

## Trading Environment (`TradingEnv`)

The custom environment is implemented in `env/trading_env.py` using **Gymnasium**.

### Action Space

Discrete:

| Action | Value | Meaning               |
| ------ | ----- | --------------------- |
| HOLD   | `0`   | Take no action        |
| BUY    | `1`   | Enter a long position |
| SELL   | `2`   | Exit a long position  |

Illegal actions (e.g., BUY while already long) are penalized.

---

### Observation Space

The environment exposes a **7-dimensional continuous state vector**:

```
[
  return_1,         # 1-minute return
  return_5,         # 5-minute return
  ema_9 - ema_21,   # EMA spread
  ema_9_slope,      # EMA(9) slope
  ema_21_slope,     # EMA(21) slope
  position,         # 0 = FLAT, 1 = LONG
  unrealized_pnl    # % PnL if holding
]
```

Indicators are computed **inside the environment**, ensuring deterministic behavior between training and evaluation.

---

## Reward Function (v3)

The reward function is **shaped**, not rule-based.

Key components:

* **Flat penalty** to discourage inactivity
* **Entry reward** for momentum-aligned buys
* **PnL-based rewards** on exits
* **Holding cost** to prevent infinite holds
* **Time-accelerating drawdown penalty**
* **Quadratic loss penalty** for deep drawdowns
* **Illegal action penalties**

The intent is to:

* Encourage timely exits
* Penalize holding losing trades
* Avoid reward hacking via over-trading

All reward logic lives entirely inside `TradingEnv`.

---

## PPO Training

Training is implemented in `training/train.py` using **stable-baselines3**.

### Hyperparameters (Current)

* Policy: `MlpPolicy`
* Device: `cuda`
* Timesteps: `100,000`
* `n_steps`: 2048
* `batch_size`: 512
* `gamma`: 0.99
* `gae_lambda`: 0.95
* `ent_coef`: 0.01
* `learning_rate`: 3e-4
* `clip_range`: 0.2

TensorBoard logs are written to `./tb_logs`.

---

## Dockerized Training Workflow

### 1. Build the Container

From the project root:

```bash
docker compose build sentinel-rl
```

### 2. Run the Container

```bash
docker compose run sentinel-rl
```

This drops you into the container shell.

---

### 3. Train a PPO Model

Inside the container:

```bash
python training/train.py
```

Outputs:

* Trained model saved to `models/ppo_trading_v3.zip`
* TensorBoard logs written to `tb_logs/`

---

## Model Evaluation

Evaluation is performed offline using **deterministic policy inference**.

### Run Evaluation

```bash
python training/evaluate.py
```

This script:

* Loads the trained PPO model
* Replays the entire dataset sequentially
* Simulates position entry/exit
* Tracks realized and unrealized equity
* Computes:

  * Final equity
  * Total return
  * Maximum drawdown
  * Action counts
* Saves an equity curve image

---

## Equity Curve (`evaluation_equity_curve.jpg`)

The generated image plots **equity over time** under a deterministic PPO policy.

### How to Interpret the Curve

* **Upward slope** → profitable policy
* **Flat sections** → inactivity or consolidation
* **Sharp drops** → drawdowns or poor exits
* **Smooth growth** → stable trade management
* **High volatility** → over-trading or unstable reward shaping

The curve represents **mark-to-market equity**, including unrealized PnL when a position is open.

This visualization is used to:

* Compare PPO versions
* Detect reward pathologies
* Validate that learning is occurring

---

## Model Artifacts

Saved models live in:

```
models/
├── ppo_trading_v2.zip
├── ppo_trading_v3.zip
```

These artifacts are loaded **read-only** by the Sentinel PPO inference service used in Sentinel Core Phase 2.

---

## Using Models in Sentinel Core

1. Train a model in this repository
2. Copy the `.zip` artifact into the PPO inference service
3. Ensure observation construction matches exactly
4. Restart the PPO service

Any change to:

* observation structure
* reward function
* action semantics

**requires retraining**.

---

## Design Constraints (Intentional)

This repository intentionally avoids:

* Live market data
* Exchange APIs
* Execution logic
* Online learning
* Heuristic trading rules

This separation ensures:

* Safety
* Reproducibility
* Auditability
* Clear responsibility boundaries

---

## License

MIT License
See `LICENSE` for details.