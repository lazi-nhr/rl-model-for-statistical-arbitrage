# AI Agents in Perpetual Futures Markets

Codebase accompanying the master's thesis **"AI Agents in Perpetual Futures Markets."**
The project studies whether reinforcement learning (RL) agents can operate a
**statistical-arbitrage** strategy on cointegrated cryptocurrency perpetual
futures under realistic trading frictions.

This work **builds on a prior project** — an AI trading agent for live
deployment — and extends it on the **research side**: the contribution of this
thesis is a substantially expanded **RL training and evaluation pipeline**. The
inherited deployment stack (live orchestration and execution) is retained here as
context under [`archive/`](archive/) and is not the object of study. The primary
artefact for assessment is the research pipeline under
[`rl_training/`](rl_training/) (data acquisition → feature engineering → RL
training → out-of-sample evaluation).

---

## 1. Repository layout

| Path | Contents |
| --- | --- |
| [`data_acquisition/`](data_acquisition/) | Download scripts for Binance USDⓈ-M perpetual OHLCV and funding rates (CCXT), plus the Hyperliquid asset map used to restrict the universe to cross-venue-tradable instruments. |
| [`data_preprocessing/`](data_preprocessing/) | Pair selection (rolling Engle–Granger cointegration) and the feature-engineering pipeline that builds the per-bar state representation. |
| [`rl_training/`](rl_training/) | **Core pipeline.** Vectorised environment, feature extractor, training/evaluation drivers, the configuration surface (`config.py`), and the end-to-end notebooks `rl_training.ipynb` / `rl_evaluation.ipynb`. |
| [`rl_training/src/`](rl_training/src/) | Library code: `envs/` (the MDP), `features/` (windowed-tensor builder), `models/` (1-D CNN extractor), `training/` (grid trainer + callbacks), `evaluation/` (parallel backtester + metrics/plots). |
| [`rl_training/reports/`](rl_training/reports/) | Out-of-sample results: per-run metric tables (`results_<timestamp>.csv/json`) and comparison-plot trees. |
| [`models/`](models/) | Trained policies, organised to mirror the reports tree (`<beta>/<reward>/<algorithm>/<frequency>/`). |
| [`archive/`](archive/) | Proof-of-concept live-deployment stack (`ai-agent/`, `execution/`), earlier experiments, the project licence, and the final report PDF. |

---

## 2. Research pipeline (`rl_training/`)

### 2.1 Problem formulation

The strategy trades the **beta-hedged spread of a cointegrated asset pair** as a
single tradable instrument. The decision problem is cast as a Markov Decision
Process and solved with policy-gradient and value-based RL.

- **State** — a per-bar feature panel over a rolling lookback window, augmented
  with the agent's current portfolio state and a pair identifier. The cached
  tensors span **25 underlying assets** and **61 candidate cointegrated pairs**,
  with **32 features per bar**. The lookback is frequency-matched (60 bars at
  1 m, 30 at 5 m, 10 at 30 m) so that each window covers a comparable amount of
  wall-clock history.
- **Action** — the signed target exposure to the spread in `[-1, 1]`
  (−1 fully short, +1 fully long, 0 flat). PPO and SAC act on the continuous
  interval; DQN acts on a discretised grid (step 0.2 → 11 levels).
- **Reward** — a configurable family applied per step, all net of transaction
  costs (see §2.4): `basic` (net log-return), `utility` (quadratic mean–variance
  utility, penalising position size), `sharpe` (differential/online Sharpe),
  `drawdown` (return penalised by running drawdown), `sortino` (downside-only
  quadratic penalty), and `meanvar` (penalty on squared gross exposure, inducing
  interior/Kelly-style sizing). The reward function is a swept experimental
  factor rather than a fixed choice.
- **Transitions** — causal by construction: for bar *t* the agent observes the
  window ending at *t* and only then realises the return of the **next** bar.
  This ordering is enforced in the tensor builder and the environment, and is
  the primary guard against look-ahead.

### 2.2 Data and universe

- Source: **Binance USDⓈ-M perpetual futures** (1-minute OHLCV + funding rates)
  via CCXT. The investable universe is restricted to instruments also tradable
  on Hyperliquid, so that any signal is deployable on the live venue.
- Coverage: **1 May 2024 – 30 April 2025**.
- The 1-minute base series is resampled to **5-minute** and **30-minute** bars,
  and the same pipeline is run at each frequency.

### 2.3 Episodes, splits, and leakage control

- **Episodes** are `(pair, trading-day)` segments. Trading the spread for one
  bar between decisions means a full day's segment represents the same calendar
  span across frequencies, keeping 1 m / 5 m / 30 m results comparable.
- **Active-pair selection** keeps only pairs that pass a rolling cointegration
  screen in each window, so the agent is never trained on structurally inactive
  spreads; segments with extreme realised moves are optionally excluded
  (`exclude_outliers`, threshold 0.15).
- **Chronological split**: train **May–Dec 2024**, validation **Jan–Feb 2025**,
  test **Mar–Apr 2025**. A **lookback-sized embargo** purges any validation/test
  sample whose window would reach back into the preceding split, eliminating
  boundary leakage.

### 2.4 Trading frictions

Costs are charged inside the environment on every change in exposure. The fee
schedule is a swept factor — **0.0, 1.7, and 5.0 bps** — spanning a frictionless
benchmark through to a conservative taker-cost regime. An optional
**turnover-control** layer (dead-zone + rebalance-band hysteresis) suppresses
economically negligible rebalances so that measured turnover reflects intentional
trading rather than policy jitter.

### 2.5 Learning algorithms

Three Stable-Baselines3 agents are trained: **PPO**, **SAC**, and **DQN**. All
share a **1-D CNN feature extractor** over the lookback window and observation
normalisation via `VecNormalize` (statistics frozen and replayed at evaluation).
Model selection uses **mean episode log-return on the validation set** —
preferred over annualised metrics, which are numerically unstable on short
(intraday) validation episodes.

### 2.6 Experimental design

Experiments are run as a grid over the following factors (configured in
[`rl_training/config.py`](rl_training/config.py)):

| Factor | Values |
| --- | --- |
| Algorithm | PPO, SAC, DQN |
| Reward function | basic, utility, sharpe, drawdown, sortino, meanvar |
| Frequency | 1 m, 5 m, 30 m |
| Transaction cost | 0.0, 1.7, 5.0 bps |
| Training budget | 50k, 100k, 200k timesteps |

The grid is executed by a parallel trainer (`src/training/train.py`) that
shares the read-only feature tensors across worker processes via memory-mapped
files, keeping memory flat as concurrency scales. Concurrency and a RAM-safety
guard are configurable.

### 2.7 Evaluation protocol

Each trained policy is back-tested sequentially over its held-out test segments
(a position depends on the prior step, so the rollout cannot be batched) using
`deterministic=True` actions and the frozen normalisation statistics. Reported
metrics include final value, CAGR, Sharpe, Sortino, maximum drawdown, Calmar,
volatility, hit ratio, turnover, full action-distribution statistics, and
per-step reward statistics. Policies are benchmarked against three reference
strategies: **cash**, **equal-weight buy-and-hold**, and a **value-weighted
β-hedged** portfolio. Results are written to
[`rl_training/reports/`](rl_training/reports/) as timestamped CSV/JSON tables and
a hierarchical tree of comparison plots.

A central empirical finding is that **transaction costs are the binding
constraint** on high-frequency RL statistical arbitrage: edges that are
attractive frictionless erode quickly as fees rise, and the cost regime
dominates the choice of frequency and reward function.

### 2.8 Reproduction

```bash
cd rl_training
pip install -r requirements.txt
```

- End-to-end run: open and execute [`rl_training/rl_training.ipynb`](rl_training/rl_training.ipynb).
  The full training grid is gated behind an explicit `RUN_FULL_GRID` flag so a
  "Run All" performs the cheap sanity checks without launching hours of training.
- Standalone evaluation / results recovery:
  ```bash
  python run_eval.py                 # all cached frequencies
  python run_eval.py 5m 30m          # restrict to listed frequencies
  REWARD=utility ALGO=PPO,SAC python run_eval.py 1m   # filter the grid
  ```
- All experiment settings (universe, splits, reward parameters, grid factors,
  concurrency) live in [`rl_training/config.py`](rl_training/config.py).

---

## 3. Inherited deployment stack (prior work, archived)

The live-trading agent that this thesis builds on originates from a **separate,
earlier project** and is included here only as context;
[`archive/ai-agent/`](archive/) and [`archive/execution/`](archive/) contain it.
It operates a trained policy live through two artefact-mediated workflows: a
**slow tick** that periodically re-selects tradable pairs (correlation +
Engle–Granger screening → `active_pairs.json`), and a **fast tick** that
reconstructs training-consistent features from live data, runs PPO inference, and
emits an atomic `signal.json`. Order execution is delegated to **Hummingbot**,
which watches `signal.json`, with LangSmith tracing to drive automation rules
(pause, switch pair, retrain). This stack establishes the deployment context but
is **not** part of the present thesis's empirical contribution, which lies in the
training and evaluation pipeline of §2.

---

## Disclaimer

This repository is provided **for research and educational purposes only**. It
does not constitute financial advice, and no component is intended for production
trading without further validation and risk assessment.

---

## License & Contributors

This project is licensed under the MIT License — see [archive/LICENSE](archive/LICENSE).

<details>
<summary><b>View Full Contributor List & Usage Agreement</b></summary>

### Development Team (University of Zurich, IFI)
* **Lazaro N. Hofmann** ([lazi-nhr](https://github.com/lazi-nhr))
* **Lennart P. Eikens** ([Schweikens](https://github.com/Schweikens))
* **Ivan Isaenko** ([ivis-ii](https://github.com/ivis-ii))
* **Arber Fetahu** ([arfeta](https://github.com/arfeta))
* **Zhongjian Yu** ([ernestyu](https://github.com/ernestyu))

### Commercial Usage Agreement
The contributors listed above have collectively agreed to release this repository under the MIT License. By participating in this project, all contributors acknowledge:
1. This code is open-source and available for public use, modification, and distribution.
2. Each individual contributor retains the right to use the logic and code herein for future independent research or commercial ventures.
3. No contributor is entitled to profits, equity, or royalties derived from another contributor's future independent work or business entities built upon this open-source baseline.

</details>
