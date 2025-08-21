import random

# Starting amount
global balance
balance = 30  # you can change this

# Define the levers
# Format: lever_name: {"cost": cost_amount, "reward_mean": mean_reward, "reward_std": reward_variation}
levers = {
    "A": {"cost": 2, "reward_mean": 3, "reward_std": 1},
    "B": {"cost": 5, "reward_mean": 7, "reward_std": 6},
    "C": {"cost": 10, "reward_mean": 13, "reward_std": 14}
}

def pull_lever(lever, balance):
    """Simulate pulling a lever and return updated balance and results."""
    if lever not in levers:
        raise ValueError(f"Invalid lever: {lever}")
    
    cost = levers[lever]["cost"]

    # Check if enough balance
    if balance < cost:
        print(f"Not enough balance to pull lever {lever}.")
        return balance, None

    # Deduct cost
    balance -= cost

    # Calculate reward
    reward = random.gauss(levers[lever]["reward_mean"], levers[lever]["reward_std"])
    balance += reward

    # Prepare result
    result = {
        "lever": lever,
        "cost": cost,
        "reward": round(reward, 2),
        "net_gain": round(reward - cost, 2),
        "balance": round(balance, 2)
    }

    return balance, result

# Example simulation
if __name__ == "__main__":
    rounds = 10

    for i in range(rounds):
        choice = "C"
        balance, result = pull_lever(choice, balance)
        if result:
            print(f"Round {i+1} | Pulled Lever {result['lever']} | Cost={result['cost']} "
                  f"Reward={result['reward']} | Net={result['net_gain']} | Balance={result['balance']}")
        else:
            print(f"Round {i+1} skipped due to insufficient funds.")
