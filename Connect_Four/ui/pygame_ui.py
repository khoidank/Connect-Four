import os
import sys
import time
import pygame

from config import ROWS, COLS, EMPTY, PLAYER_RED, PLAYER_YELLOW
from env.game_env import ConnectFourEnv
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.minimax_agent import MinimaxAgent
from agents.mcts_agent import MCTSAgent
from agents.nn_agent import NNAgent
from agents.rl_agent import RLAgent
from agents.alphago_agent import AlphaGoAgent


COLOR_BG = (15, 23, 42)       
COLOR_BOARD = (30, 64, 175)      
COLOR_EMPTY = (241, 245, 249)    
COLOR_RED = (220, 38, 38)        
COLOR_YELLOW = (250, 204, 21)  
COLOR_TEXT = (248, 250, 252)
COLOR_BTN = (51, 65, 85)
COLOR_BTN_HOVER = (71, 85, 105)
COLOR_ACCENT = (16, 185, 129)

CELL_SIZE = 85
RADIUS = int(CELL_SIZE * 0.41)
TOP_BAR = 135
SIDE_PANEL = 290
WIDTH = COLS * CELL_SIZE + SIDE_PANEL
HEIGHT = ROWS * CELL_SIZE + TOP_BAR


def load_available_agents() -> list:
    """Khởi tạo danh sách các tác tử AI có sẵn."""
    agents = [
        RandomAgent(seed=42),
        HeuristicAgent(seed=42),
        MinimaxAgent(depth=4, use_alpha_beta=True),
        MCTSAgent(num_rollouts=400, seed=42),
    ]
    if os.path.exists("checkpoints/policy_sl.pt"):
        agents.append(NNAgent(model_path="checkpoints/policy_sl.pt"))
    if os.path.exists("checkpoints/policy_rl.pt"):
        agents.append(RLAgent(model_path="checkpoints/policy_rl.pt"))
        agents.append(AlphaGoAgent(model_path="checkpoints/policy_rl.pt", num_rollouts=300, seed=42))
    return agents


class ConnectFourPygameUI:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Connect Four (7x6) — Multi-Level Game AI")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("segoeui", 22, bold=True)
        self.font_med = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_small = pygame.font.SysFont("segoeui", 14)

        self.env = ConnectFourEnv()
        self.agents = load_available_agents()

     
        self.modes = ["Human vs AI", "AI vs Human", "AI vs AI"]
        self.mode_idx = 0
        self.red_ai_idx = 2    
        self.yellow_ai_idx = 3  

        self.hover_col = 3
        self.last_ai_time_ms = 0.0
        self.status_msg = "Lượt của Quân Đỏ"

    def _is_human_turn(self) -> bool:
        if self.env.is_terminal():
            return False
        mode = self.modes[self.mode_idx]
        if mode == "Human vs AI":
            return self.env.current_player == PLAYER_RED
        elif mode == "AI vs Human":
            return self.env.current_player == PLAYER_YELLOW
        return False

    def _get_current_ai(self):
        if self.env.current_player == PLAYER_RED:
            return self.agents[self.red_ai_idx]
        return self.agents[self.yellow_ai_idx]

    def _draw_button(self, rect: pygame.Rect, text: str, active: bool = False):
        mouse_pos = pygame.mouse.get_pos()
        color = COLOR_ACCENT if active else (COLOR_BTN_HOVER if rect.collidepoint(mouse_pos) else COLOR_BTN)
        pygame.draw.rect(self.screen, color, rect, border_radius=8)
        pygame.draw.rect(self.screen, (148, 163, 184), rect, width=1, border_radius=8)
        lbl = self.font_small.render(text, True, COLOR_TEXT)
        self.screen.blit(lbl, lbl.get_rect(center=rect.center))

    def _draw_board(self):
        self.screen.fill(COLOR_BG)

        if self.env.is_terminal():
            if self.env.winner == PLAYER_RED:
                self.status_msg = "KẾT THÚC: QUÂN ĐỎ THẮNG!"
                status_color = COLOR_RED
            elif self.env.winner == PLAYER_YELLOW:
                self.status_msg = "KẾT THÚC: QUÂN VÀNG THẮNG!"
                status_color = COLOR_YELLOW
            else:
                self.status_msg = "KẾT THÚC: HÒA!"
                status_color = COLOR_ACCENT
        else:
            if self.env.current_player == PLAYER_RED:
                self.status_msg = "Lượt: QUÂN ĐỎ (Đi trước)"
                status_color = COLOR_RED
            else:
                self.status_msg = "Lượt: QUÂN VÀNG (Đi sau)"
                status_color = COLOR_YELLOW

        lbl_status = self.font_title.render(self.status_msg, True, status_color)
        self.screen.blit(lbl_status, (25, 18))

        if self._is_human_turn() and 0 <= self.hover_col < COLS:
            cx = self.hover_col * CELL_SIZE + CELL_SIZE // 2
            cy = TOP_BAR - CELL_SIZE // 2 + 5
            preview_color = COLOR_RED if self.env.current_player == PLAYER_RED else COLOR_YELLOW
            pygame.draw.circle(self.screen, preview_color, (cx, cy), RADIUS)

        board_rect = pygame.Rect(0, TOP_BAR, COLS * CELL_SIZE, ROWS * CELL_SIZE)
        pygame.draw.rect(self.screen, COLOR_BOARD, board_rect, border_radius=12)

        for r in range(ROWS):
            for c in range(COLS):
                cx = c * CELL_SIZE + CELL_SIZE // 2
                cy = TOP_BAR + r * CELL_SIZE + CELL_SIZE // 2
                val = self.env.board.grid[r, c]
                if val == PLAYER_RED:
                    color = COLOR_RED
                elif val == PLAYER_YELLOW:
                    color = COLOR_YELLOW
                else:
                    color = COLOR_EMPTY
                pygame.draw.circle(self.screen, color, (cx, cy), RADIUS)


                if self.env.last_move == (r, c):
                    pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), RADIUS // 3, width=3)

   
        px = COLS * CELL_SIZE + 20
        pw = SIDE_PANEL - 40

        self.screen.blit(self.font_med.render("CHẾ ĐỘ CHƠI:", True, COLOR_TEXT), (px, 25))
        self.btn_mode = pygame.Rect(px, 52, pw, 36)
        self._draw_button(self.btn_mode, f"Chế độ: {self.modes[self.mode_idx]}", active=True)

        self.screen.blit(self.font_med.render("AI QUÂN ĐỎ (Đi trước):", True, COLOR_RED), (px, 108))
        self.btn_red_ai = pygame.Rect(px, 135, pw, 38)
        self._draw_button(self.btn_red_ai, self.agents[self.red_ai_idx].name)

        self.screen.blit(self.font_med.render("AI QUÂN VÀNG (Đi sau):", True, COLOR_YELLOW), (px, 192))
        self.btn_yel_ai = pygame.Rect(px, 219, pw, 38)
        self._draw_button(self.btn_yel_ai, self.agents[self.yellow_ai_idx].name)


        info_y = 285
        self.screen.blit(self.font_small.render(f"Tổng số nước đã đi: {self.env.move_count} / 42", True, COLOR_TEXT), (px, info_y))
        self.screen.blit(self.font_small.render(f"Thời gian AI nghĩ: {self.last_ai_time_ms:.1f} ms", True, COLOR_TEXT), (px, info_y + 26))


        self.btn_restart = pygame.Rect(px, HEIGHT - 70, pw, 44)
        self._draw_button(self.btn_restart, "CHƠI LẠI (RESTART)", active=True)

    def run(self):
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.MOUSEMOTION:
                    mx, _ = event.pos
                    if mx < COLS * CELL_SIZE:
                        self.hover_col = mx // CELL_SIZE

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    pos = event.pos
                    if self.btn_restart.collidepoint(pos):
                        self.env.reset()
                        self.last_ai_time_ms = 0.0
                    elif self.btn_mode.collidepoint(pos):
                        self.mode_idx = (self.mode_idx + 1) % len(self.modes)
                        self.env.reset()
                    elif self.btn_red_ai.collidepoint(pos):
                        self.red_ai_idx = (self.red_ai_idx + 1) % len(self.agents)
                    elif self.btn_yel_ai.collidepoint(pos):
                        self.yellow_ai_idx = (self.yellow_ai_idx + 1) % len(self.agents)
                    elif self._is_human_turn() and pos[0] < COLS * CELL_SIZE and pos[1] >= TOP_BAR:
                        col = pos[0] // CELL_SIZE
                        if col in self.env.legal_actions():
                            self.env.step(col)

            self._draw_board()
            pygame.display.flip()


            if not self.env.is_terminal() and not self._is_human_turn():
                pygame.time.delay(180) 
                ai_agent = self._get_current_ai()
                t0 = time.perf_counter()
                action = ai_agent.select_action(self.env)
                self.last_ai_time_ms = (time.perf_counter() - t0) * 1000.0
                self.env.step(action)

            self.clock.tick(60)

        pygame.quit()
        sys.exit()