import numpy as np

# ---------- Simple Environment ----------
class RoadEnv:
    def __init__(self, target_speed=20.0, slope_range=(-5, 5), steps=50):
        self.target_speed = target_speed
        self.slope_range = slope_range
        self.steps = steps
        self.reset()

    def reset(self):
        self.speed = np.random.uniform(15, 25)  # start near target
        self.t = 0
        return self._state()

    def _state(self):
        # State is slope
        slope = np.random.uniform(*self.slope_range)
        return np.array([slope], dtype=np.float32)

    def step(self, action):
        slope = self.state[0]
        accel = 0.5 if action == 1 else -0.5  # Go or Stop effect
        slope_effect = -0.05 * slope          # uphill slows, downhill speeds
        self.speed += accel + slope_effect
        self.speed = max(0, self.speed)

        error = abs(self.speed - self.target_speed)
        reward = -error  # higher reward when close to target

        self.t += 1
        done = (self.t >= self.steps)
        self.state = self._state()
        return self.state, reward, done

# ---------- Policy ----------
def softmax(z):
    z -= np.max(z)
    e = np.exp(z)
    return e / (np.sum(e) + 1e-8)

class Policy:
    def __init__(self):
        self.W = np.random.randn(2, 1) * 0.01  # 1D slope → 2 actions
        self.b = np.zeros(2)

    def probs(self, state):
        return softmax(self.W @ state + self.b)

    def sample(self, state):
        p = self.probs(state)
        return np.random.choice(len(p), p=p), p

    def grad_logpi(self, state, action):
        p = self.probs(state)
        onehot = np.zeros_like(p)
        onehot[action] = 1
        diff = onehot - p
        grad_W = diff[:, None] @ state[None, :]
        grad_b = diff
        return grad_W, grad_b

# ---------- REINFORCE ----------
def train(env, policy, episodes=500, gamma=0.99, lr=0.01):
    for ep in range(episodes):
        states, actions, rewards = [], [], []
        state = env.reset()
        env.state = state
        done = False
        while not done:
            action, _ = policy.sample(state)
            next_state, reward, done = env.step(action)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            state = next_state

        # Compute returns
        G = 0
        returns = []
        for r in reversed(rewards):
            G = r + gamma * G
            returns.append(G)
        returns.reverse()
        returns = np.array(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Policy update
        dW = np.zeros_like(policy.W)
        db = np.zeros_like(policy.b)
        for s, a, Gt in zip(states, actions, returns):
            gW, gb = policy.grad_logpi(s, a)
            dW += Gt * gW
            db += Gt * gb
        policy.W += lr * dW
        policy.b += lr * db

        if ep % 50 == 0:
            print(f"Episode {ep}, avg reward: {np.mean(rewards):.3f}")

# ---------- Run ----------
env = RoadEnv()
policy = Policy()
train(env, policy)

# Test
state = env.reset()
env.state = state
done = False
while not done:
    action, p = policy.sample(state)
    print(f"Slope: {state[0]:+.2f}, Action: {'Go' if action==1 else 'Stop'}, p={p}")
    state, _, done = env.step(action)
