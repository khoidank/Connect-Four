# experiments/plot_charts.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("logs/charts", exist_ok=True)


def plot_all_charts():
    # 1. Biểu đồ Đường cong học tập RL (nếu có)
    rl_csv = "logs/rl_learning_curve.csv"
    if os.path.exists(rl_csv):
        df_rl = pd.read_csv(rl_csv)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
        ax.plot(df_rl["episode"], df_rl["win_rate_vs_heuristic"] * 100, marker="o", lw=2, color="#1D4ED8")
        ax.set_title("Đường cong học tập Self-Play RL (Win Rate vs Heuristic)", fontweight="bold")
        ax.set_xlabel("Episode huấn luyện")
        ax.set_ylabel("Tỷ lệ thắng (%)")
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("logs/charts/learning_curve_rl.png")
        plt.close()

    # 2. Biểu đồ Ablation Alpha-Beta
    ab1_csv = "logs/ablation_alphabeta.csv"
    if os.path.exists(ab1_csv):
        df_ab1 = pd.read_csv(ab1_csv)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
        for mode, grp in df_ab1.groupby("Mode"):
            ax.plot(grp["Depth"], grp["Avg_Nodes_Expanded"], marker="s", lw=2, label=mode)
        ax.set_yscale("log")
        ax.set_title("So sánh số nút mở rộng: Pure Minimax vs Alpha-Beta (Thang Log)", fontweight="bold")
        ax.set_xlabel("Độ sâu tìm kiếm (Depth)")
        ax.set_ylabel("Số nút mở rộng trung bình (Log scale)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("logs/charts/ablation_alphabeta.png")
        plt.close()

    # 3. Biểu đồ Ablation MCTS Rollouts
    ab2_csv = "logs/ablation_mcts.csv"
    if os.path.exists(ab2_csv):
        df_ab2 = pd.read_csv(ab2_csv)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
        df_ab2["Type"] = df_ab2["Agent"].apply(lambda x: "Mixed MCTS (Cấp 7)" if "Level 7" in x else "Pure MCTS (Cấp 4)")
        for t, grp in df_ab2.groupby("Type"):
            ax.plot(grp["Rollouts"], grp["Score"] * 100, marker="o", lw=2, label=t)
        ax.set_title("Hiệu năng theo ngân sách Rollout: Pure MCTS vs Mixed MCTS", fontweight="bold")
        ax.set_xlabel("Số lượt mô phỏng mỗi nước đi (Rollouts)")
        ax.set_ylabel("Điểm thi đấu Score (%)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("logs/charts/ablation_mcts_rollouts.png")
        plt.close()

    print("Đã xuất toàn bộ biểu đồ vào thư mục logs/charts/!")


if __name__ == "__main__":
    plot_all_charts()