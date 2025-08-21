# tic_tac_toe_qlearning.py
# ------------------------------------------------------------
# Tabular Q-learning for Tic-Tac-Toe (self-play training).
# No external dependencies. Python 3.8+ recommended.
#
# Usage:
#   python tic_tac_toe_qlearning.py
#
# Features:
# - Self-play Q-learning
# - Evaluate vs. random opponent (agent alternates playing X/O)
# - Optional human vs. agent game in console
#
# Teaching notes:
# - Rewards: +1 (win), -1 (loss), 0 (draw/nonterminal step)
# - γ < 1 propagates terminal rewards backwards
# - ε decays during training to shift from exploration to exploitation
# ------------------------------------------------------------

import random
import pickle
from collections import defaultdict
from typing import List, Tuple, Dict, Optional

# --------------------------
# Environment
# --------------------------

class TicTacToe:
    def __init__(self):
        self.reset()

    def reset(self) -> str:
        # Board is a list of 9: 'X', 'O', or ' '
        self.board = [' '] * 9
        self.current_player = 'X'  # X always starts
        return self.state()

    def state(self) -> str:
        return ''.join(self.board)

    def available_actions(self, board: Optional[List[str]] = None) -> List[int]:
        b = self.board if board is None else board
        return [i for i, v in enumerate(b) if v == ' ']

    def step(self, action: int) -> Tuple[str, int, bool]:
        """Apply current_player's action; return (next_state, reward, done).
        Reward is assigned at terminal: +1 for the mover if win, -1 if loss, 0 draw.
        For non-terminal steps, reward=0.
        """
        if self.board[action] != ' ':
            # Illegal move (should not happen if caller respects available_actions).
            # Penalize with immediate loss for the mover to make the lesson clear.
            self.board[action] = self.current_player
            reward = -1
            done = True
            return (self.state(), reward, done)

        self.board[action] = self.current_player

        winner = check_winner(self.board)
        if winner is not None:
            done = True
            if winner == self.current_player:
                reward = +1
            elif winner == 'D':  # draw
                reward = 0
            else:
                reward = -1
            return (self.state(), reward, done)

        # Switch player and continue
        self.current_player = other(self.current_player)
        return (self.state(), 0, False)

def other(p: str) -> str:
    return 'O' if p == 'X' else 'X'

def check_winner(board: List[str]) -> Optional[str]:
    lines = [
        (0,1,2), (3,4,5), (6,7,8),  # rows
        (0,3,6), (1,4,7), (2,5,8),  # cols
        (0,4,8), (2,4,6)            # diags
    ]
    for a,b,c in lines:
        if board[a] != ' ' and board[a] == board[b] == board[c]:
            return board[a]  # 'X' or 'O'
    if ' ' not in board:
        return 'D'  # draw
    return None

# --------------------------
# Q-learning Agent
# --------------------------

class QLearningAgent:
    def __init__(self,
                 alpha: float = 0.6,
                 gamma: float = 0.95,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.02,
                 epsilon_decay: float = 0.9995):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        # Q[state][action] -> value
        self.Q: Dict[str, Dict[int, float]] = defaultdict(lambda: defaultdict(float))

    def choose_action(self, state: str, legal_actions: List[int]) -> int:
        # ε-greedy policy
        if random.random() < self.epsilon:
            return random.choice(legal_actions)
        q_s = self.Q[state]
        max_q = max((q_s[a] for a in legal_actions), default=0.0)
        best = [a for a in legal_actions if q_s[a] == max_q]
        return random.choice(best)

    def update(self,
               s: str, a: int, r: float, s_next: str,
               legal_next: List[int], done: bool) -> None:
               
        qsa = self.Q[s][a]
        if done or not legal_next:
            target = r
        else:
            max_next = max((self.Q[s_next][an] for an in legal_next), default=0.0)
            target = r + self.gamma * max_next
        self.Q[s][a] = (1 - self.alpha) * qsa + self.alpha * target

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def set_greedy(self):
        self.epsilon = 0.0

# --------------------------
# Training (Self-play)
# --------------------------

def train_self_play(episodes: int = 30000,
                    alpha: float = 0.6,
                    gamma: float = 0.95,
                    epsilon: float = 1.0,
                    epsilon_min: float = 0.02,
                    epsilon_decay: float = 0.9995,
                    seed: Optional[int] = 42) -> QLearningAgent:
    if seed is not None:
        random.seed(seed)

    env = TicTacToe()
    agent = QLearningAgent(alpha, gamma, epsilon, epsilon_min, epsilon_decay)

    for _ in range(episodes):
        s = env.reset()
        done = False

        while not done:
            legal = env.available_actions()
            a = agent.choose_action(s, legal)
            s_next, r, done = env.step(a)
            legal_next = env.available_actions() if not done else []
            agent.update(s, a, r, s_next, legal_next, done)
            s = s_next

        agent.decay_epsilon()

    return agent

# --------------------------
# Evaluation & Play
# --------------------------

def play_vs_random(agent: QLearningAgent, games: int = 1000, seed: Optional[int] = 123) -> Tuple[int,int,int]:
    """Return (wins, draws, losses) for agent vs. random.
    Agent alternates: plays 'X' on even-indexed games, 'O' on odd-indexed games.
    """
    if seed is not None:
        random.seed(seed)

    wins = draws = losses = 0
    env = TicTacToe()
    saved_eps = agent.epsilon
    agent.set_greedy()

    for g in range(games):
        s = env.reset()
        # Agent plays as 'X' on even games, 'O' on odd games
        agent_mark = 'X' if g % 2 == 0 else 'O'

        done = False
        while not done:
            legal = env.available_actions()
            if env.current_player == agent_mark:
                # Agent move
                a = agent.choose_action(s, legal)
                s, r, done = env.step(a)
            else:
                # Random opponent move
                a = random.choice(legal)
                s, r_op, done = env.step(a)

        outcome = check_winner(list(s))
        if outcome == 'D':
            draws += 1
        elif outcome == agent_mark:
            wins += 1
        else:
            losses += 1

    agent.epsilon = saved_eps
    return wins, draws, losses

def human_vs_agent(agent: QLearningAgent, human_mark: str = 'O'):
    """Play one game in the console. Human plays 'O' by default (agent 'X' starts)."""
    env = TicTacToe()
    saved_eps = agent.epsilon
    agent.set_greedy()

    s = env.reset()
    done = False
    print("\nHuman plays '{}'. Positions are 0..8 as:\n"
          "0|1|2\n-+-+-\n3|4|5\n-+-+-\n6|7|8\n".format(human_mark))

    def print_board(b):
        print(f"{b[0]}|{b[1]}|{b[2]}\n-+-+-\n{b[3]}|{b[4]}|{b[5]}\n-+-+-\n{b[6]}|{b[7]}|{b[8]}")

    print_board(list(s))
    while not done:
        if env.current_player != human_mark:
            # Agent move
            legal = env.available_actions()
            a = agent.choose_action(s, legal)
            s, r, done = env.step(a)
            print("\nAgent moves to", a)
            print_board(list(s))
        else:
            # Human move
            legal = env.available_actions()
            move = None
            while move not in legal:
                try:
                    move = int(input(f"\nYour move (legal {legal}): "))
                except Exception:
                    move = None
            s, r_h, done = env.step(move)
            print_board(list(s))

    outcome = check_winner(list(s))
    if outcome == 'D':
        print("\nResult: Draw.")
    else:
        print(f"\nWinner: {outcome}")
    agent.epsilon = saved_eps

# --------------------------
# Optional: Save/Load Q-table
# --------------------------

def save_agent(agent: QLearningAgent, path: str = "tictactoe_q.pkl"):
    data = {
        "Q": {s: dict(aq) for s, aq in agent.Q.items()},
        "alpha": agent.alpha,
        "gamma": agent.gamma,
        "epsilon": agent.epsilon,
        "epsilon_min": agent.epsilon_min,
        "epsilon_decay": agent.epsilon_decay
    }
    with open(path, "wb") as f:
        pickle.dump(data, f)

def load_agent(path: str = "tictactoe_q.pkl") -> QLearningAgent:
    with open(path, "rb") as f:
        data = pickle.load(f)
    agent = QLearningAgent(
        alpha=data["alpha"],
        gamma=data["gamma"],
        epsilon=data["epsilon"],
        epsilon_min=data["epsilon_min"],
        epsilon_decay=data["epsilon_decay"]
    )
    agent.Q = defaultdict(lambda: defaultdict(float))
    for s, inner in data["Q"].items():
        agent.Q[s] = defaultdict(float, inner)
    return agent

# --------------------------
# Main script
# --------------------------

def main():
    # Hyperparameters (good defaults for class demo)
    EPISODES   = 10_000
    ALPHA      = 0.5     # keep fixed if you must
    GAMMA      = 0.5
    EPS        = 1.0
    EPS_MIN    = 0.1
    EPS_DECAY  = 0.99   # ε ≈ 0.01 around ~200k episodes

    print(f"Training self-play for {EPISODES} episodes...")
    agent = train_self_play(EPISODES, ALPHA, GAMMA, EPS, EPS_MIN, EPS_DECAY)

    print("Evaluating vs random for 1000 games (agent alternates X/O)...")
    w, d, l = play_vs_random(agent, games=1000)
    print(f"Results vs random: {w} wins, {d} draws, {l} losses")

    # Uncomment to save:
    # save_agent(agent)

    # Optional: play a console game
    ans = input("Play against the agent now? [y/N]: ").strip().lower()
    if ans == 'y':
        # Human as 'O' so agent (X) starts; change to 'X' to let human start.
        human_vs_agent(agent, human_mark='O')

if __name__ == "__main__":
    main()
