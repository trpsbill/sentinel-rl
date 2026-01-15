import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from env.trading_env import TradingEnv

DATA_PATH = "data/raw/btc_1m_1min_v2.csv"
MODEL_DIR = "models"
MODEL_NAME = "ppo_trading_v3"

TOTAL_TIMESTEPS = 100_000  # start small, increase later


def make_env():
    def _init():
        env = TradingEnv(DATA_PATH)
        env = Monitor(env)
        return env
    return _init


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    env = DummyVecEnv([make_env()])

    model = PPO(
        policy="MlpPolicy",
        env=env,
        device="cuda",                # force GPU
        verbose=1,
        n_steps=2048,
        batch_size=512,
        gae_lambda=0.95,
        gamma=0.99,
        ent_coef=0.01,
        learning_rate=3e-4,
        clip_range=0.2,
        tensorboard_log="./tb_logs",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model_path = os.path.join(MODEL_DIR, MODEL_NAME)
    model.save(model_path)

    print(f"✅ Model saved to {model_path}")


if __name__ == "__main__":
    main()
