import numpy as np
import networkx as nx
from src.core.k_submodular import KSubmodularState

def random_baseline_ts(V: set, k: int, B: int, seed: int = None) -> KSubmodularState:
    """
    Random baseline for Total Size constraint:
    Selects B elements from V randomly and assigns each to a random dimension.
    """
    rng = np.random.RandomState(seed)
    V_list = list(V)
    chosen = rng.choice(V_list, size=min(B, len(V_list)), replace=False)
    state = KSubmodularState(k)
    for e in chosen:
        dim = rng.randint(0, k)
        state = state.assign(e, dim)
    return state


def random_baseline_is(V: set, k: int, B_list: list, seed: int = None) -> KSubmodularState:
    """
    Random baseline for Individual Size constraints:
    Selects sum(B_list) elements and assigns B_i elements to dimension i.
    """
    rng = np.random.RandomState(seed)
    V_list = list(V)
    total_budget = sum(B_list)
    chosen = rng.choice(V_list, size=min(total_budget, len(V_list)), replace=False)

    state = KSubmodularState(k)
    curr_idx = 0
    for i in range(k):
        for _ in range(B_list[i]):
            if curr_idx >= len(chosen):
                break
            state = state.assign(chosen[curr_idx], i)
            curr_idx += 1
    return state


def degree_baseline_ts(graph: nx.DiGraph, k: int, B: int, seed: int = None) -> KSubmodularState:
    """
    Degree baseline for Total Size constraint:
    Sorts nodes by out-degree descending, selects the top B nodes,
    and assigns each to a random dimension.
    """
    rng = np.random.RandomState(seed)
    sorted_nodes = [node for node, deg in sorted(graph.out_degree(), key=lambda x: x[1], reverse=True)]
    chosen = sorted_nodes[:B]
    state = KSubmodularState(k)
    for e in chosen:
        dim = rng.randint(0, k)
        state = state.assign(e, dim)
    return state


def degree_baseline_is(graph: nx.DiGraph, k: int, B_list: list, seed: int = None) -> KSubmodularState:
    """
    Degree baseline for Individual Size constraints:
    Sorts nodes by out-degree descending, selects the top sum(B_list) nodes,
    and assigns B_i nodes to dimension i.
    """
    rng = np.random.RandomState(seed)
    sorted_nodes = [node for node, deg in sorted(graph.out_degree(), key=lambda x: x[1], reverse=True)]
    total_budget = sum(B_list)
    chosen = sorted_nodes[:total_budget]

    state = KSubmodularState(k)
    curr_idx = 0
    for i in range(k):
        for _ in range(B_list[i]):
            if curr_idx >= len(chosen):
                break
            state = state.assign(chosen[curr_idx], i)
            curr_idx += 1
    return state