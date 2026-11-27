import os
import csv
import time
import numpy as np
from env.game_env import ConnectFourEnv
from agents.minimax_agent import MinimaxAgent
from agents.mcts_agent import MCTSAgent
from agents.alphago_agent import AlphaGoAgent
from agents.heuristic_agent import HeuristicAgent
from experiments.tournament import play_single_game, wilson_score_interval


def ablation_alpha_beta(log_dir: str = "logs"):
    """Thí nghiệm 1: Đo hiệu quả cắt giảm số nút của Alpha-Beta theo độ sâu."""
    os.makedirs(log_dir, exist_ok=True)
    out_csv = os.path.join(log_dir, "ablation_alphabeta.csv")

    # Tạo 10 thế cờ khai cuộc/trung cuộc mẫu để đo công bằng
    sample_envs = []
    rng_env = ConnectFourEnv()
    for seed_moves in [[3], [3, 3], [3, 2, 4], [3, 3, 2, 4], [2, 3, 3, 4, 2]]:
        rng_env.reset()
        for m in seed_moves:
            rng_env.step(m)
        sample_envs.append(rng_env.clone())

    rows = []
    for depth in [2, 3, 4, 5]:
        for use_ab in [False, True]:
            # Bỏ qua Pure Minimax depth 5 nếu quá chậm (>15s/nước)
            if not use_ab and depth >= 5:
                continue
            agent = MinimaxAgent(depth=depth, use_alpha_beta=use_ab)
            nodes_list, times_ms = [], []
            for env in sample_envs:
                t0 = time.perf_counter()
                agent.select_action(env)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                nodes_list.append(agent.get_metrics()["nodes_expanded"])

            mode = "Alpha-Beta" if use_ab else "Pure Minimax"
            rows.append([depth, mode, round(np.mean(nodes_list), 1), round(np.mean(times_ms), 2)])
            print(f"[Ablation 1] Depth={depth} | {mode:12s} | Avg Nodes={np.mean(nodes_list):8.1f} | Avg Time={np.mean(times_ms):7.2f} ms")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Depth", "Mode", "Avg_Nodes_Expanded", "Avg_Time_ms"])
        writer.writerows(rows)


def ablation_mcts_rollouts(games: int = 60, log_dir: str = "logs"):
    """Thí nghiệm 2: So sánh Pure MCTS và Mixed MCTS (AlphaGo) theo số rollout."""
    os.makedirs(log_dir, exist_ok=True)
    out_csv = os.path.join(log_dir, "ablation_mcts.csv")
    opponent = HeuristicAgent(seed=42)
    env = ConnectFourEnv()
    has_nn = os.path.exists("checkpoints/policy_rl.pt")

    rows = []
    for n_rollouts in [50, 150, 300, 600]:
        agents_to_test = [MCTSAgent(num_rollouts=n_rollouts, seed=42)]
        if has_nn:
            agents_to_test.append(AlphaGoAgent(model_path="checkpoints/policy_rl.pt", num_rollouts=n_rollouts, seed=42))

        for ag in agents_to_test:
            wins, draws, latencies = 0, 0, []
            for g in range(games):
                red_ag, yel_ag = (ag, opponent) if g < games // 2 else (opponent, ag)
                res = play_single_game(env, red_ag, yel_ag)
                if g < games // 2:
                    latencies.extend(res["red_latencies"])
                    if res["winner"] == 1:
                        wins += 1
                    elif res["winner"] == 0:
                        draws += 1
                else:
                    latencies.extend(res["yellow_latencies"])
                    if res["winner"] == -1:
                        wins += 1
                    elif res["winner"] == 0:
                        draws += 1

            score = (wins + 0.5 * draws) / games
            ci_l, ci_h = wilson_score_interval(wins + 0.5 * draws, games)
            rows.append([ag.name, n_rollouts, games, wins, draws, round(score, 4), f"[{ci_l:.3f}, {ci_h:.3f}]", round(np.mean(latencies), 2)])
            print(f"[Ablation 2] {ag.name} | Rollouts={n_rollouts} | Score={score:.3f} | Avg={np.mean(latencies):.1f} ms")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Agent", "Rollouts", "Games", "Wins", "Draws", "Score", "Wilson_95_CI", "Avg_Latency_ms"])
        writer.writerows(rows)


if __name__ == "__main__":
    ablation_alpha_beta()
    ablation_mcts_rollouts(games=60)