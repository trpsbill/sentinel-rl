import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from env.trading_env import TradingEnv

DATA_PATH = "data/raw/btc_1m_1min_v2.csv"
MODEL_PATH = "models/ppo_trading_v3.zip"
OUTPUT_IMAGE = "evaluation_equity_curve.jpg"


def main():
    # --- Load environment and model ---
    env = TradingEnv(DATA_PATH)
    obs, _ = env.reset()

    model = PPO.load(MODEL_PATH, device="cuda")

    # --- Evaluation state ---
    equity = 1.0
    equity_curve = []

    position = 0          # 0 = FLAT, 1 = LONG
    entry_price = None

    actions = []
    done = False

    # --- Replay loop ---
    while not done:
        action, _ = model.predict(obs, deterministic=True)

        # Price BEFORE step
        prev_price = env.data.iloc[env.idx].close

        obs, reward, done, _, _ = env.step(action)

        # Price AFTER step
        curr_price = env.data.iloc[env.idx].close

        # --- Position state machine ---
        if action == env.BUY and position == 0:
            position = 1
            entry_price = curr_price

        elif action == env.SELL and position == 1:
            pnl = (curr_price - entry_price) / entry_price
            equity *= (1.0 + pnl)
            position = 0
            entry_price = None

        # --- Mark-to-market equity ---
        if position == 1:
            unrealized = (curr_price - entry_price) / entry_price
            equity_curve.append(equity * (1.0 + unrealized))
        else:
            equity_curve.append(equity)

        actions.append(int(action))

    # --- Post-run analysis ---
    df = pd.DataFrame({
        "equity": equity_curve,
        "action": actions,
    })

    total_return = equity_curve[-1] - 1.0
    max_drawdown = ((df.equity / df.equity.cummax()) - 1.0).min()
    action_counts = df.action.value_counts().sort_index()

    print("===== Evaluation Results =====")
    print(f"Final equity: {equity_curve[-1]:.4f}")
    print(f"Total return: {total_return:.4f}")
    print(f"Max drawdown: {max_drawdown:.4f}")
    print("Action counts:")
    print(action_counts)

    # --- Save equity curve to JPG ---
    plt.figure(figsize=(10, 4))
    plt.plot(df.equity)
    plt.title("Equity Curve (Deterministic PPO Policy)")
    plt.xlabel("Step")
    plt.ylabel("Equity")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=150)
    plt.close()

    print(f"📈 Equity curve saved to {OUTPUT_IMAGE}")


if __name__ == "__main__":
    main()
