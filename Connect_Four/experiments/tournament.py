# experiments/tournament.py
import os
import time
import math
import csv
import numpy as np
from itertools import combinations

from env.game_env import ConnectFourEnv
from config import PLAYER_RED, PLAYER_YELLOW
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.minimax_agent import MinimaxAgent
from agents.mcts_agent import MCTSAgent
from agents.nn_agent import NNAgent
from agents.rl_agent import RLAgent
from agents.alphago_agent import AlphaGoAgent


def wilson_score_interval(wins: float, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = wins / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half_width = (z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total)) / denom
    return round(max(0.0, center - half_width), 4), round(min(1.0, center + half_width), 4)


def play_single_game(env: ConnectFourEnv, red_agent, yellow_agent) -> dict:
    env.reset()
    latencies = {PLAYER_RED: [], PLAYER_YELLOW: []}
    search_costs = {PLAYER_RED: [], PLAYER_YELLOW: []}
    move_history = []

    while not env.is_terminal():
        player = env.current_player
        agent = red_agent if player == PLAYER_RED else yellow_agent

        t0 = time.perf_counter()
        action = agent.select_action(env)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        latencies[player].append(dt_ms)
        metrics = agent.get_metrics()
        cost = metrics.get("nodes_expanded", metrics.get("rollouts_executed", 1))
        search_costs[player].append(cost)

        move_history.append(str(action))
        env.step(action)

    return {
        "winner": env.winner,  # 1: Red, -1: Yellow, 0: Draw
        "total_moves": env.move_count,
        "moves_str": "".join(move_history),
        "red_latencies": latencies[PLAYER_RED],
        "yellow_latencies": latencies[PLAYER_YELLOW],
        "red_costs": search_costs[PLAYER_RED],
        "yellow_costs": search_costs[PLAYER_YELLOW],
    }


def run_round_robin(agents: list, games_per_pair: int = 100, log_dir: str = "logs"):
    """Chạy giải đấu vòng tròn cân bằng 50% đi trước - 50% đi sau."""
    os.makedirs(log_dir, exist_ok=True)
    env = ConnectFourEnv()

    match_log_path = os.path.join(log_dir, "tournament_matches.csv")
    summary_log_path = os.path.join(log_dir, "tournament_summary.csv")

    with open(match_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "pair", "game_idx", "red_agent", "yellow_agent",
            "winner", "total_moves", "red_avg_ms", "yellow_avg_ms", "moves_sequence"
        ])

    summary_rows = []
    half_games = games_per_pair // 2

    for agent_a, agent_b in combinations(agents, 2):
        print(f"\n>>> Đang thi đấu: [{agent_a.name}] vs [{agent_b.name}] ({games_per_pair} ván)...")
        stats = {
            agent_a.name: {"wins": 0, "draws": 0, "losses": 0, "latencies": [], "costs": [], "red_wins": 0, "yellow_wins": 0},
            agent_b.name: {"wins": 0, "draws": 0, "losses": 0, "latencies": [], "costs": [], "red_wins": 0, "yellow_wins": 0},
        }

        for g in range(games_per_pair):
            if g < half_games:
                red_ag, yellow_ag = agent_a, agent_b
            else:
                red_ag, yellow_ag = agent_b, agent_a

            res = play_single_game(env, red_ag, yellow_ag)

            stats[red_ag.name]["latencies"].extend(res["red_latencies"])
            stats[yellow_ag.name]["latencies"].extend(res["yellow_latencies"])
            stats[red_ag.name]["costs"].extend(res["red_costs"])
            stats[yellow_ag.name]["costs"].extend(res["yellow_costs"])

            if res["winner"] == PLAYER_RED:
                stats[red_ag.name]["wins"] += 1
                stats[red_ag.name]["red_wins"] += 1
                stats[yellow_ag.name]["losses"] += 1
            elif res["winner"] == PLAYER_YELLOW:
                stats[yellow_ag.name]["wins"] += 1
                stats[yellow_ag.name]["yellow_wins"] += 1
                stats[red_ag.name]["losses"] += 1
            else:
                stats[red_ag.name]["draws"] += 1
                stats[yellow_ag.name]["draws"] += 1

            with open(match_log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    f"{agent_a.name} vs {agent_b.name}", g + 1,
                    red_ag.name, yellow_ag.name, res["winner"], res["total_moves"],
                    round(np.mean(res["red_latencies"]), 2),
                    round(np.mean(res["yellow_latencies"]), 2),
                    res["moves_str"]
                ])

        for ag_main, ag_opp in [(agent_a, agent_b), (agent_b, agent_a)]:
            s = stats[ag_main.name]
            points = s["wins"] + 0.5 * s["draws"]
            score = points / games_per_pair
            ci_low, ci_high = wilson_score_interval(points, games_per_pair)
            avg_ms = float(np.mean(s["latencies"]))
            p95_ms = float(np.percentile(s["latencies"], 95))
            avg_cost = float(np.mean(s["costs"]))

            summary_rows.append([
                ag_main.name, ag_opp.name, games_per_pair,
                s["wins"], s["draws"], s["losses"],
                round(score, 4), f"[{ci_low:.3f}, {ci_high:.3f}]",
                round(avg_ms, 2), round(p95_ms, 2), round(avg_cost, 1),
                s["red_wins"], s["yellow_wins"]
            ])
            print(f"   - {ag_main.name}: W={s['wins']} D={s['draws']} L={s['losses']} | Score={score:.3f} {ci_low, ci_high} | Avg={avg_ms:.1f}ms (p95={p95_ms:.1f}ms)")

    with open(summary_log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Agent", "Opponent", "Games", "Wins", "Draws", "Losses",
            "Score", "Wilson_95_CI", "Avg_Latency_ms", "P95_Latency_ms",
            "Avg_Nodes_or_Rollouts", "Wins_As_Red", "Wins_As_Yellow"
        ])
        writer.writerows(summary_rows)

    print(f"\nHoàn tất giải đấu! Đã lưu kết quả tại {summary_log_path}")


if __name__ == "__main__":
    participants = [
        RandomAgent(seed=42),
        HeuristicAgent(seed=42),
        MinimaxAgent(depth=4, use_alpha_beta=True),
        MCTSAgent(num_rollouts=400, seed=42),
    ]
    # Tự động nạp thêm Cấp 5, 6, 7 nếu đã huấn luyện xong checkpoint
    if os.path.exists("checkpoints/policy_sl.pt"):
        participants.append(NNAgent(model_path="checkpoints/policy_sl.pt"))
    if os.path.exists("checkpoints/policy_rl.pt"):
        participants.append(RLAgent(model_path="checkpoints/policy_rl.pt"))
        participants.append(AlphaGoAgent(model_path="checkpoints/policy_rl.pt", num_rollouts=300, seed=42))

   
    run_round_robin(participants, games_per_pair=100)