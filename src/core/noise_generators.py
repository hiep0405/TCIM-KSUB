import numpy as np
from src.core.k_submodular import KSubmodularFunction, KSubmodularState

class NoisyFunction(KSubmodularFunction):
    """
    Wraps a base k-submodular function f to create an approximately
    k-submodular function F with noise of type:
    - AG: Adversarial Generation
    - MaxG: Max-element noise
    - MeanG: Mean-element noise
    """
    def __init__(self, f: KSubmodularFunction, epsilon: float, noise_type: str, V: set = None, x_greedy_f: KSubmodularState = None, seed: int = None):
        self.f = f
        self.epsilon = epsilon
        self.noise_type = noise_type
        self.V = V
        self.x_greedy_f = x_greedy_f
        self.rng = np.random.RandomState(seed)
        self.cache = {}

        self.xi_elements = {}
        if self.noise_type in ["MaxG", "MeanG"]:
            if V is None:
                raise ValueError("Ground set V must be provided for MaxG and MeanG noise types.")
            for e in V:
                self.xi_elements[e] = self.rng.uniform(1.0 - epsilon, 1.0)

    def evaluate(self, state: KSubmodularState) -> float:
        # Check cache first (ensures F(state) is deterministic for the same state)
        if state in self.cache:
            return self.cache[state]

        val_f = self.f.evaluate(state)

        if self.epsilon == 0.0:
            val_F = val_f
        elif self.noise_type == "AG":
            if self.x_greedy_f is not None and state == self.x_greedy_f:
                val_F = (1.0 + self.epsilon) * val_f
            else:
                xi = self.rng.uniform(1.0 - self.epsilon, 1.0)
                val_F = xi * val_f
        elif self.noise_type == "MaxG":
            supp = state.support()
            if not supp:
                xi = 1.0
            else:
                xi = max(self.xi_elements[e] for e in supp)
            val_F = xi * val_f
        elif self.noise_type == "MeanG":
            supp = state.support()
            if not supp:
                xi = 1.0
            else:
                xi = sum(self.xi_elements[e] for e in supp) / len(supp)
            val_F = xi * val_f
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")

        self.cache[state] = val_F
        return val_F
