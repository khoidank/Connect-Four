from env.game_env import ConnectFourEnv
from agents.minimax_agent import MinimaxAgent


def run_cli_game():
    env = ConnectFourEnv()
    ai = MinimaxAgent(depth=4, use_alpha_beta=True)
    env.render()

    while not env.is_terminal():
        if env.current_player == 1:
            try:
                col = int(input(f"Chọn cột hợp lệ {env.legal_actions()}: "))
                env.step(col)
            except ValueError as e:
                print(f"Lỗi: {e}")
                continue
        else:
            col = ai.select_action(env)
            print(f"\nAI ({ai.name}) chọn cột: {col}")
            env.step(col)
        env.render()