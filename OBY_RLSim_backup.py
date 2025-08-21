import pickle
import random
from collections import deque
from copy import deepcopy
from typing import Dict, Tuple, Optional, Any, Iterable

class OBY_RLSim:
    """
    Bandit game with:
      - Hidden lever parameters loaded from a binary pickle (dict-based)
      - Sequence-dependent rules that temporarily override lever params
      - Scopes: 'next_pull_only' (auto-clear) or 'session' (persist)
      - Optional rule priorities (higher priority applied later, winning conflicts)
    """
    def __init__(self, config_path: str, starting_balance: float = 50.0):
        with open(config_path, "rb") as f:
            cfg = pickle.load(f)

        self.base_levers: Dict[str, Dict[str, float]] = dict(cfg["levers"])
        self.rules = list(cfg.get("rules", []))
        self.history_len = int(cfg.get("history_len", 3))
        self.balance = float(starting_balance)

        # Validate rule shapes minimally
        for r in self.rules:
            if "pattern" not in r or "effect" not in r:
                raise ValueError(f"Rule missing 'pattern' or 'effect': {r}")
            # Normalize pattern to tuple
            if not isinstance(r["pattern"], (list, tuple)):
                raise ValueError(f"Rule 'pattern' must be list/tuple: {r}")
            r["pattern"] = tuple(r["pattern"])
            # Default scope/priority
            r.setdefault("scope", "next_pull_only")
            r.setdefault("priority", 0)

        # Sort rules by priority ascending, but we apply IN ORDER and then re-apply
        # higher priority (so they end up winning conflicts).
        self.rules.sort(key=lambda x: x.get("priority", 0))

        # Keep rolling history of recent lever choices
        self.history = deque(maxlen=self.history_len)

        # Temporary overrides (e.g., {"C": {"reward_mean": 30, ...}})
        self.temp_overrides: Dict[str, Dict[str, float]] = {}
        self.clear_overrides_next = False  # for 'next_pull_only'

    # ---------- Internal helpers ----------
    def _iter_rules(self) -> Iterable[Dict[str, Any]]:
        """Yield rules in ascending priority (higher priority applied later)."""
        for r in self.rules:
            yield r

    def _apply_effect(self, effect: Dict[str, Dict[str, float]]):
        """
        Apply effect dict onto temp_overrides.
        For conflicts, later applications overwrite.
        """
        for lever, override in effect.items():
            base = self.temp_overrides.get(lever, {})
            # Override replaces keys; if you want additive logic, implement here.
            merged = dict(base)
            merged.update(override)
            self.temp_overrides[lever] = merged

    def _evaluate_rules(self):
        """
        Evaluate rules against current history. Handles clearing of 'next_pull_only'
        overrides that were set in the previous turn.
        """
        # Clear transient overrides if they were set for just one pull earlier
        if self.clear_overrides_next:
            self.temp_overrides.clear()
            self.clear_overrides_next = False

        recent = tuple(self.history)

        # Accumulate effects from all matching rules; higher priority rules (later)
        # will overwrite conflicting keys naturally by order of application.
        matched_any = False
        local_overrides: Dict[str, Dict[str, float]] = {}

        # Temporarily collect to maintain priority behavior
        for rule in self._iter_rules():
            pat = rule["pattern"]
            if len(recent) >= len(pat) and recent[-len(pat):] == pat:
                matched_any = True
                # Apply in place onto local_overrides
                for lever, override in rule["effect"].items():
                    current = local_overrides.get(lever, {})
                    new_params = dict(current)
                    new_params.update(override)
                    local_overrides[lever] = new_params

                if rule.get("scope", "next_pull_only") == "next_pull_only":
                    # Mark that we should clear AFTER the next pull
                    self.clear_overrides_next = True

        # Commit local overrides if any matched
        if matched_any:
            # merge into self.temp_overrides (session overrides may accumulate)
            for lever, override in local_overrides.items():
                existing = self.temp_overrides.get(lever, {})
                merged = dict(existing)
                merged.update(override)
                self.temp_overrides[lever] = merged

    def _current_lever_params(self, lever: str) -> Dict[str, float]:
        params = deepcopy(self.base_levers[lever])
        if lever in self.temp_overrides:
            params.update(self.temp_overrides[lever])
        return params

    # ---------- Public API ----------
    def pull(self, lever: str) -> Tuple[float, Optional[Dict[str, float]]]:
        lever = str(lever).upper()
        if lever not in self.base_levers:
            raise ValueError(f"Invalid lever: {lever}. Valid: {list(self.base_levers)}")

        # Evaluate sequence rules based on current history (before the new pull)
        self._evaluate_rules()

        # Resolve parameters (with any temp overrides)
        params = self._current_lever_params(lever)
        cost = float(params["cost"])

        # Check funds
        if self.balance < cost:
            return self.balance, None

        # Pay cost, get stochastic reward, update balance
        self.balance -= cost
        reward = random.gauss(float(params["reward_mean"]), float(params["reward_std"]))
        self.balance += reward

        # Update history AFTER the pull
        self.history.append(lever)

        result = {
            "lever": lever,
            "cost": round(cost, 2),
            "reward": round(reward, 2),
            "net_gain": round(reward - cost, 2),
            "balance": round(self.balance, 2),
        }
        return self.balance, result

    def get_balance(self) -> float:
        return self.balance

    def get_history(self) -> Tuple[str, ...]:
        return tuple(self.history)

    def clear_session_overrides(self):
        """Manually clear all overrides (useful if you applied session-scoped rules)."""
        self.temp_overrides.clear()
        self.clear_overrides_next = False

if __name__ == "__main__":
    # Demonstration: A, A, C triggers the boost on C (per default rule).
    game = OBY_RLSim("bandit_config.dat", starting_balance=50)

    sequence = ["A", "A", "C", "A", "A","C"]
    for i, choice in enumerate(sequence, 1):
        bal, res = game.pull(choice)
        if res:
            print(f"Round {i:02d} | Lever {res['lever']} | Cost={res['cost']} "
                  f"Reward={res['reward']} | Net={res['net_gain']} | Balance={res['balance']}")
        else:
            print(f"Round {i:02d} | Skipped {choice}: insufficient funds")
