import numpy as np
import networkx as nx
from src.core.k_submodular import KSubmodularFunction, KSubmodularState

def simulate_ic_single_topic_fast(adj: dict, in_degrees: dict, seeds: set, k_param: int, rng: np.random.RandomState) -> set:
    """
    Simulates the Independent Cascade model for a single topic i starting from `seeds` using fast dictionary lookups.
    The propagation probability for an edge (u, v) is 1 / (k * d_in(v)) under Weighted Cascade.
    """
    if not seeds:
        return set()

    activated = set(seeds)
    active_queue = list(seeds)

    while active_queue:
        next_queue = []
        for u in active_queue:
            successors = adj.get(u, [])
            for v in successors:
                if v not in activated:
                    in_deg = in_degrees.get(v, 0)
                    p = 1.0 / (k_param * in_deg) if in_deg > 0 else 0.0
                    if rng.uniform(0.0, 1.0) <= p:
                        activated.add(v)
                        next_queue.append(v)
        active_queue = next_queue

    return activated


def k_ic_spread_fast(adj: dict, in_degrees: dict, state: KSubmodularState, num_simulations: int = 100, seed: int = None) -> float:
    """
    Computes the expected spread of a seed vector under the k-IC model using optimized fast simulations.
    I(x) = E[ | union_{i in [k]} A_i(X_i) | ]
    """
    rng = np.random.RandomState(seed)
    total_activated_size = 0.0

    for _ in range(num_simulations):
        union_activated = set()
        for i in range(state.k):
            seeds_i = state.support_i(i)
            # Run simulation for topic i
            activated_i = simulate_ic_single_topic_fast(adj, in_degrees, seeds_i, state.k, rng)
            union_activated.update(activated_i)
        total_activated_size += len(union_activated)

    return total_activated_size / num_simulations


class InfluenceFunction(KSubmodularFunction):
    """
    Wraps the k-IC spread simulation as a KSubmodularFunction, optimized with precomputed structures.
    """
    def __init__(self, graph: nx.DiGraph, k: int, num_simulations: int = 100, seed: int = None):
        self.graph = graph
        self.k = k
        self.num_simulations = num_simulations
        self.seed = seed if seed is not None else 42
        self.eval_cache = {}

        # Precompute graph structure into raw dictionaries for maximum traversal speed
        self.adj = {u: list(graph.successors(u)) for u in graph.nodes()}
        self.in_degrees = {u: graph.in_degree(u) for u in graph.nodes()}

    def evaluate(self, state: KSubmodularState) -> float:
        # Check cache
        if state in self.eval_cache:
            return self.eval_cache[state]

        # Use a deterministic state-dependent seed derived from state hash and base seed.
        state_hash = hash(state)
        eval_seed = (self.seed + state_hash) & 0xFFFFFFFF

        spread = k_ic_spread_fast(self.adj, self.in_degrees, state, self.num_simulations, seed=eval_seed)
        self.eval_cache[state] = spread
        return spread
