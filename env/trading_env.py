import gymnasium as gym
import numpy as np
import pandas as pd

FLAT_PENALTY = -0.0002        # cost for doing nothing
ENTRY_REWARD = 0.002         # reward for good entry
HOLDING_COST = -0.002        # small time decay

# v3: make holding losers increasingly painful over time
LOSS_TIME_SCALE = 0.15      # linear time penalty on drawdown
LOSS_QUADRATIC  = 0.40      # extra penalty for deeper drawdown
MAX_TIME_NORM   = 60        # normalize time_in_trade to ~1 hour


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    HOLD = 0
    BUY = 1
    SELL = 2

    def __init__(self, csv_path, window=30):
        super().__init__()

        self.data = pd.read_csv(csv_path, parse_dates=["bucket"])
        self.window = window

        # Precompute returns
        self.data["return_1"] = self.data["close"].pct_change()
        self.data["return_5"] = self.data["close"].pct_change(5)

        # Compute EMAs locally (deterministic)
        self.data["ema_9"] = self.data["close"].ewm(span=9, adjust=False).mean()
        self.data["ema_21"] = self.data["close"].ewm(span=21, adjust=False).mean()

        self.data["ema_9_slope"] = self.data["ema_9"].diff()
        self.data["ema_21_slope"] = self.data["ema_21"].diff()

        self.data.dropna(inplace=True)
        self.data.reset_index(drop=True, inplace=True)

        self.action_space = gym.spaces.Discrete(3)

        # 7-dimensional state vector
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(7,),
            dtype=np.float32,
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.idx = self.window
        self.position = 0          # 0 = FLAT, 1 = LONG
        self.entry_price = None
        self.time_in_trade = 0

        return self._get_obs(), {}

    def _get_obs(self):
        row = self.data.iloc[self.idx]

        unrealized_pnl = 0.0
        if self.position == 1:
            unrealized_pnl = (row.close - self.entry_price) / self.entry_price

        obs = np.array([
            row.return_1,
            row.return_5,
            row.ema_9 - row.ema_21,
            row.ema_9_slope,
            row.ema_21_slope,
            self.position,
            unrealized_pnl,
        ], dtype=np.float32)

        return obs

    def step(self, action):
        done = False
        reward = FLAT_PENALTY if self.position == 0 else 0.0
        info = {}

        row = self.data.iloc[self.idx]

        # Illegal action penalty
        illegal = False
        if action == self.BUY and self.position == 1:
            illegal = True
        if action == self.SELL and self.position == 0:
            illegal = True

        if illegal:
            reward -= 0.2
        else:
            # Execute action
            if action == self.BUY and self.position == 0:
                self.position = 1
                self.entry_price = row.close
                self.time_in_trade = 0

                # Reward momentum-aligned entries
                if row.ema_9_slope > row.ema_21_slope:
                    reward += ENTRY_REWARD


            elif action == self.SELL and self.position == 1:
                pnl = (row.close - self.entry_price) / self.entry_price
                reward += pnl
                self.position = 0
                self.entry_price = None
                self.time_in_trade = 0

        # Holding penalty & drawdown shaping (v3)
        if self.position == 1:
            unrealized = (row.close - self.entry_price) / self.entry_price

            # Keep a small incentive for profitable holds
            reward += unrealized * 0.05

            # Penalize drawdown
            drawdown = max(0.0, -unrealized)

            # Time-accelerating penalty: the longer you're down, the worse it gets
            t = min(1.0, self.time_in_trade / MAX_TIME_NORM)
            reward -= drawdown * (0.20 + LOSS_TIME_SCALE * t)

            # Extra penalty for deeper losses (discourages "ride it to -2%")
            reward -= (drawdown ** 2) * LOSS_QUADRATIC

            # Small general holding cost (keep it small so it doesn't force churn)
            reward += HOLDING_COST

            self.time_in_trade += 1


        self.idx += 1
        if self.idx >= len(self.data) - 1:
            done = True

        return self._get_obs(), reward, done, False, info
