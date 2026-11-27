import sys
from ui.pygame_ui import ConnectFourPygameUI
from ui.cli_ui import run_cli_game


if __name__ == "__main__":
    if "--cli" in sys.argv:
        run_cli_game()
    else:
        app = ConnectFourPygameUI()
        app.run()