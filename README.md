# Connect Four AI ($7 \times 6$) — Game AI Đa cấp độ

# Họ và tên: Trương Hoàng Đăng Khôi

# MSSV: 3124720035 - Lớp: DNT1241

# Giảng viên hướng dẫn: Thầy Đỗ Như Tài

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Pytest](https://img.shields.io/badge/Tests-Pytest-green.svg)](https://docs.pytest.org/)
[![Pygame](https://img.shields.io/badge/UI-Pygame%20%7C%20CLI-orange.svg)](https://www.pygame.org/)

Đồ án học phần **Trí tuệ Nhân tạo Nâng cao**: Xây dựng môi trường trò chơi chuẩn hóa và hệ thống các tác tử AI đa cấp độ cho trò chơi đối kháng tổng bằng không **Connect Four ($7 \times 6$)**, trải dài từ thuật toán tìm kiếm truyền thống đến Học sâu (Supervised Learning), Học tăng cường tự chơi (Self-Play RL) và Tìm kiếm cây kết hợp Mạng nơ-ron (AlphaGo-inspired).

---

## 1. Tổng quan Đồ án & Bài toán

- **Môi trường trò chơi:** Bàn cờ lưới dọc gồm $6$ hàng $\times$ $7$ cột ($42$ ô), quân cờ rơi xuống vị trí trống thấp nhất theo trọng lực. Hai người chơi luân phiên thả quân: **Quân Đỏ (`1`, đi trước)** và **Quân Vàng (`-1`, đi sau)**.
- **Tính chất bài toán:** Quan sát đầy đủ , xác định (deterministic), luân phiên (turn-based) và có tổng bằng không (zero-sum).

---

## 2. Cấu trúc Thư mục Dự án

```text
Connect_Four/
├── README.md                  # Tài liệu mô tả đồ án và hướng dẫn vận hành
├── requirements.txt           # Danh sách các thư viện phụ thuộc
├── config.py                  # Cấu hình chung (kích thước bàn 7x6, hằng số, tham số thực nghiệm)
├── main.py                    # Điểm khởi chạy chính (Demo giao diện Pygame hoặc CLI)
│
├── env/                       # Lõi môi trường trò chơi (Game Engine)
│   ├── __init__.py
│   ├── board.py               # Quản lý ma trận bàn cờ 6x7, luật trọng lực, kiểm tra thắng O(1)
│   └── game_env.py            # Lớp môi trường chuẩn hóa API (reset, step, clone, legal_actions...)
│
├── ui/                        # Giao diện tương tác người dùng
│   ├── __init__.py
│   ├── cli_ui.py              # Giao diện dòng lệnh (Terminal)
│   └── pygame_ui.py           # Giao diện đồ họa Pygame (Human vs AI, AI vs Human, AI vs AI)
│
├── agents/                    # Hệ thống các tác tử AI đa cấp độ (Cấp 1 – Cấp 7/8)
│   ├── __init__.py
│   ├── base_agent.py          # Lớp trừu tượng chuẩn hóa giao diện select_action(env)
│   ├── random_agent.py        # Cấp 1: Random Agent (Baseline)
│   ├── heuristic_agent.py     # Cấp 2: Rule-based / Heuristic Look-ahead
│   ├── minimax_agent.py       # Cấp 3: Minimax + Alpha-Beta Pruning + Position Evaluation
│   ├── mcts_agent.py          # Cấp 4: Monte Carlo Tree Search (UCT)
│   ├── nn_agent.py            # Cấp 5: Supervised Learning Policy CNN
│   ├── rl_agent.py            # Cấp 6: Self-Play Reinforcement Learning (Policy Gradient)
│   └── alphago_agent.py       # Cấp 7: Mixed MCTS (AlphaGo-inspired)
│
├── training/                  # Quy trình sinh dữ liệu và huấn luyện mô hình
│   ├── __init__.py
│   ├── generate_data.py       # Sinh dữ liệu ván đấu chuẩn từ Expert Agents (Minimax + MCTS)
│   ├── train_sl.py            # Huấn luyện Supervised Policy Network (Cấp 5)
│   └── train_rl.py            # Huấn luyện Self-Play Policy Gradient (Cấp 6)
│
├── checkpoints/               # Lưu trữ trọng số mô hình (.pt / .pth / .h5) đã huấn luyện
├── tests/                     # Kiểm thử tự động (Unit Tests)
│   ├── __init__.py
│   ├── test_env.py            # Kiểm thử luật rơi quân, cột đầy, thắng 4 hướng, hòa, clone()
│   └── test_agents.py         # Kiểm thử tính hợp lệ nước đi và thời gian phản hồi các Agent
│
├── experiments/               # Đánh giá thực nghiệm & Phân tích khoa học
│   ├── __init__.py
│   ├── tournament.py          # Giải đấu vòng tròn (Round-Robin) cân bằng lượt đi 50/50
│   ├── ablation.py            # Thí nghiệm cắt bỏ (Alpha-Beta bật/tắt, ngân sách Rollout MCTS)
│   └── analyze_results.ipynb  # Notebook thống kê, tính khoảng tin cậy Wilson 95% và vẽ biểu đồ
│
└── logs/                      # Lưu dữ liệu log thi đấu thô (.csv, .json) và learning curves
```

---

## 3. Hệ thống Các Cấp độ Tác tử AI

| Cấp độ    | Tên Tác tử           | Tệp mã nguồn                | Cơ chế thuật toán chính                                                                                                                  |
| :-------- | :------------------- | :-------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------- |
| **Cấp 1** | Random Agent         | `agents/random_agent.py`    | Chọn ngẫu nhiên phân bố đều trong tập cột hợp lệ `legal_actions()`, làm mốc chuẩn baseline.                                              |
| **Cấp 2** | Heuristic Agent      | `agents/heuristic_agent.py` | Suy luận luật ưu tiên: thắng ngay lập tức, chặn thua ngay, tránh nước tự sát, bẫy tấn công đôi (_Double Attack_), ưu tiên cột trung tâm. |
| **Cấp 3** | Minimax + Alpha-Beta | `agents/minimax_agent.py`   | Tìm kiếm cây đối kháng giới hạn độ sâu (`depth=4`), sắp xếp nước đi từ giữa ra biên, cắt tỉa Alpha-Beta và lượng giá 69 cửa sổ 4 ô.      |
| **Cấp 4** | MCTS (UCT)           | `agents/mcts_agent.py`      | Tìm kiếm thống kê 4 pha (_Selection UCT, Expansion, Rollout, Backpropagation_) theo ngân sách rollout hoặc giới hạn thời gian.           |
| **Cấp 5** | Supervised Policy NN | `agents/nn_agent.py`        | Mạng tích chập `PolicyCNN` (`Conv2D 4×4` + `Dense`) học từ dữ liệu chuyên gia, tích hợp _Action Masking_ loại bỏ cột đầy.                |
| **Cấp 6** | Self-Play RL Agent   | `agents/rl_agent.py`        | Tinh chỉnh mạng Policy thông qua tự chơi (_Self-Play_) bằng thuật toán Policy Gradient với hệ số chiết khấu $\gamma = 0.95$.             |
| **Cấp 7** | Mixed MCTS (AlphaGo) | `agents/alphago_agent.py`   | Kết hợp xác suất tiên nghiệm $P(a \mid s)$ từ mạng Policy vào công thức chọn nút của MCTS để định hướng tìm kiếm.                        |

---

## 4. Hướng dẫn Cài đặt Môi trường

**Yêu cầu hệ thống:** Python `3.10` trở lên.

1. **Sao chép kho mã nguồn (Clone repository):**

   ```bash
   git clone https://github.com/khoidank/Connect-Four.git
   cd Connect-Four/Connect_Four
   ```

2. **Tạo và kích hoạt môi trường ảo (khuyến nghị):**
   - Trên **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - Trên **macOS / Linux**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Cài đặt các thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 5. Hướng dẫn Chạy Code & Tái lập Quy trình

### 5.1. Chạy Kiểm thử Tự động (Unit Tests)

Xác minh tính đúng đắn của lõi môi trường (luật trọng lực, thắng 4 hướng, hòa, nhân bản trạng thái `clone()`) và các tác tử tìm kiếm:

```bash
pytest -v
```

### 5.2. Khởi chạy Giao diện Demo Trò chơi

- **Giao diện đồ họa Pygame (Hỗ trợ Human vs AI, AI vs Human, AI vs AI):**

  ```bash
  python main.py
  ```

  _Hướng dẫn thao tác:_ Di chuột để xem trước cột thả quân và nhấp chuột trái để đánh; sử dụng bảng điều khiển hoặc phím tắt `R` để chơi lại ván mới.

- **Giao diện dòng lệnh (CLI) để kiểm tra nhanh:**
  ```bash
  python main.py --cli
  ```

### 5.3. Chạy Giải đấu Đối kháng & Thí nghiệm Cắt bỏ (Evaluation & Ablation)

1. **Chạy giải đấu vòng tròn (Round-Robin Tournament):**
   Tổ chức thi đấu chéo giữa các cấp độ AI (tối thiểu 100 ván/cặp, chia đều 50% đi trước Đỏ – 50% đi sau Vàng, kiểm soát ngân sách tính toán và random seeds):

   ```bash
   python -m experiments.tournament --games-per-pair 100 --time-limit 1.0 --output logs/tournament_results.csv
   ```

2. **Chạy thí nghiệm phân tích cắt bỏ (Ablation Analysis):**
   Đánh giá tác động của cắt tỉa Alpha-Beta theo độ sâu và số lượng rollout trong MCTS:

   ```bash
   python -m experiments.ablation --output logs/ablation_results.csv
   ```

3. **Tổng hợp số liệu & Vẽ biểu đồ:**
   Mở tệp `experiments/analyze_results.ipynb` bằng Jupyter Notebook hoặc VS Code và chạy toàn bộ các ô lệnh để xuất ma trận đối đầu, đường cong học tập (Learning Curves) và khoảng tin cậy thống kê (Wilson Score 95% CI).

---
