import random

levers = {
    "A": {"cost": 2,  "reward_mean": 4,  "reward_std": 2},
    "B": {"cost": 5,  "reward_mean": 9,  "reward_std": 7},
    "C": {"cost": 10, "reward_mean": 15, "reward_std": 8}
}

# ---------------- Environment ----------------
def pull_lever(lever, balance):
    """Simulate pulling a lever and return (updated_balance, result|None)."""
    cost = levers[lever]["cost"]
    if balance < cost:
        return balance, None

    balance -= cost
    reward = random.gauss(levers[lever]["reward_mean"], levers[lever]["reward_std"])
    balance += reward

    result = {
        "lever": lever,
        "cost": cost,
        "reward": reward,
        "net_gain": reward - cost,
        "balance": balance
    }
    return balance, result


# ---------------- TD(0) Bandit (Q only) ----------------
def select_action(q):
    EPSILON = 0.5
    """ε-greedy over Q."""
    if random.random() < EPSILON:
        return random.choice(["A", "B", "C"])
    # argmax with random tie-break
    max_q = max(q.values())
    best = [a for a, v in q.items() if v == max_q]
    return random.choice(best)

def td0_update(q, action, r):
    alpha = 0.1
    q[action] = q[action] + alpha * (r - q[action])

# ---------------- Run ----------------
if __name__ == "__main__":
    
    balance = 50
    # Q(s) for 3 actions only
    Q = {"A": 100.0, "B": 100.0, "C": 100.0}

    for t in range(1, 50 + 1):
        a = select_action(Q)
        balance, res = pull_lever(a, balance)

        if res is None:
            print(f"Round {t:02d} | Skipped (insufficient funds). Balance={balance:.2f}")
            break

        r = res["net_gain"]  # learn on net gain
        td0_update(Q, a, r)

        print(
            f"Round {t:02d} | Lever={a} | Cost={res['cost']:.2f} "
            f"Reward={res['reward']:.2f} | Net={r:.2f} | Balance={res['balance']:.2f} | "
            f"Q(A)={Q['A']:.3f} Q(B)={Q['B']:.3f} Q(C)={Q['C']:.3f}"
        )

    print("\nFinal Q estimates (net gain):")
    for a in ["A", "B", "C"]:
        print(f"  {a}: Q={Q[a]:.4f}")
