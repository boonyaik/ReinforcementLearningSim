from OBY_RLSim import OBY_RLSim
import random
from collections import deque, defaultdict

# ---------------- Config ----------------
EPSILON = 0.10           # ε-greedy exploration
SEQ_LEN = 3              # learn Q over sequences of length L (e.g., "AAA")
ACTIONS = ["A", "B", "C"]
PAD = "_"                # padding symbol before enough history is observed
ROUNDS = 100
STARTING_BALANCE = 50

# ---------------- Helpers ----------------
def make_seq_key(history_tail, action):
    """
    history_tail: deque/list of length SEQ_LEN-1 with prior actions (or PAD)
    action: candidate next action ("A","B","C")
    returns a string of length SEQ_LEN, e.g., "A_B", "__A", "BAC"
    """
    return "".join(history_tail) + action

def select_action_eps_greedy(Q, history_tail, epsilon=EPSILON):
    """ε-greedy over Q(sequence) for each candidate next action."""
    if random.random() < epsilon:
        return random.choice(ACTIONS)

    # Score each possible next action by its sequence-Q
    scores = {}
    for a in ACTIONS:
        seq = make_seq_key(history_tail, a)
        scores[a] = Q.get(seq, 0.0)

    max_q = max(scores.values())
    best = [a for a, v in scores.items() if v == max_q]
    return random.choice(best)

def td0_update_sequence(Q, N, seq_key, r):
    """TD(0) sample-average update for a sequence key."""
    N[seq_key] += 1
    alpha = 1.0 / N[seq_key]       
    Q[seq_key] = Q.get(seq_key, 0.0) + alpha * (r - Q.get(seq_key, 0.0))

# ---------------- Run ----------------
if __name__ == "__main__":

    game = OBY_RLSim("oby_rlsim_config.dat", starting_balance=STARTING_BALANCE)

    # Sequence-value tables: Q over length-L sequences, counts N likewise
    Q = {}                                   # e.g., Q["AAB"] = estimated expected net gain
    N = defaultdict(int)

    # Maintain last L-1 actions as the state/history
    history = deque([PAD] * (SEQ_LEN - 1), maxlen=SEQ_LEN - 1)

    for t in range(1, ROUNDS + 1):
        a = select_action_eps_greedy(Q, history, EPSILON)
        balance, res = game.pull(a)

        if res is None:
            print(f"Round {t:02d} | Skipped (insufficient funds).")
            break

        r = float(res["net_gain"])  # learn on net gain (profit after cost)

        # Build the sequence key from (history + chosen action)
        seq_key = make_seq_key(history, a)

        # TD(0) update for this sequence
        td0_update_sequence(Q, N, seq_key, r)

        # Advance history with the action just taken
        history.append(a)

        # For visibility: show the three sequence-Qs reachable from current history
        probe = {x: Q.get(make_seq_key(history, x), 0.0) for x in ACTIONS}

        print(
            f"t={t:03d} | a={a} | reward={res['reward']:.2f} | net={r:.2f} | bal={res['balance']:.2f} | "
            f"seq={seq_key} | Q(seq)={Q[seq_key]:.3f} (N={N[seq_key]}) | "
            f"next-Qs (from hist {''.join(history)}): A={probe['A']:.3f}, B={probe['B']:.3f}, C={probe['C']:.3f}"
        )

    # Example: print a few learned sequence values (including 'AAA' if visited)
    print("\nSample learned Q over sequences:")
    for key in sorted(Q.keys()):
        if N[key] >= 1:
            print(f"  {key}: Q={Q[key]:.4f}, N={N[key]}")
