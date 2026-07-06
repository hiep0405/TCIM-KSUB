import heapq
from src.core.k_submodular import KSubmodularState, KSubmodularFunction

def k_greedy_ts_lazy(F: KSubmodularFunction, V: set, k: int, B: int) -> KSubmodularState:
    """
    Algorithm 1: k-Greedy-TS (Total Size) with Lazy Evaluation.
    """
    state = KSubmodularState(k)
    heap = []
    # Step 0: Initialize heap
    for e in V:
        for i in range(k):
            gain = F.marginal_gain(state, e, i)
            # Store (-gain, element, dimension, step_updated)
            heapq.heappush(heap, (-gain, e, i, 0))

    current_step = 0
    # We select at most B elements
    while current_step < B and heap:
        neg_gain, e, i, step_updated = heapq.heappop(heap)

        # Skip if element is already assigned to some class
        if e in state.support():
            continue

        # If updated in current step, it's the true maximum
        if step_updated == current_step:
            state = state.assign(e, i)
            current_step += 1
        else:
            # Recompute marginal gain on the current state
            gain = F.marginal_gain(state, e, i)
            heapq.heappush(heap, (-gain, e, i, current_step))

    return state


def k_greedy_ts_naive(F: KSubmodularFunction, V: set, k: int, B: int) -> KSubmodularState:
    """
    Algorithm 1: k-Greedy-TS (Total Size) without Lazy Evaluation.
    """
    state = KSubmodularState(k)
    V_set = set(V)
    for j in range(B):
        best_gain = -float('inf')
        best_pair = None
        supp = state.support()
        candidates = V_set - supp
        if not candidates:
            break
        for e in candidates:
            for i in range(k):
                gain = F.marginal_gain(state, e, i)
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (e, i)
        if best_pair is None:
            break
        state = state.assign(best_pair[0], best_pair[1])
    return state


def k_greedy_ts(F: KSubmodularFunction, V: set, k: int, B: int, lazy: bool = True) -> KSubmodularState:
    """
    Greedy algorithm for Total Size constraint.
    """
    if lazy:
        return k_greedy_ts_lazy(F, V, k, B)
    else:
        return k_greedy_ts_naive(F, V, k, B)


def k_greedy_is_lazy(F: KSubmodularFunction, V: set, k: int, B_list: list) -> KSubmodularState:
    """
    Algorithm 2: k-Greedy-IS (Individual Size) with Lazy Evaluation.
    """
    state = KSubmodularState(k)
    heap = []
    # Initialize heap with dimensions that have positive budget
    for e in V:
        for i in range(k):
            if B_list[i] > 0:
                gain = F.marginal_gain(state, e, i)
                heapq.heappush(heap, (-gain, e, i, 0))

    current_step = 0
    I = set(i for i in range(k) if B_list[i] > 0)

    while I and heap:
        neg_gain, e, i, step_updated = heapq.heappop(heap)

        # Skip if dimension is no longer active or element is already assigned
        if i not in I or e in state.support():
            continue

        if step_updated == current_step:
            state = state.assign(e, i)
            current_step += 1
            # Check if budget of i is reached
            if len(state.support_i(i)) >= B_list[i]:
                I.remove(i)
        else:
            # Recompute gain
            gain = F.marginal_gain(state, e, i)
            heapq.heappush(heap, (-gain, e, i, current_step))

    return state


def k_greedy_is_naive(F: KSubmodularFunction, V: set, k: int, B_list: list) -> KSubmodularState:
    """
    Algorithm 2: k-Greedy-IS (Individual Size) without Lazy Evaluation.
    """
    state = KSubmodularState(k)
    I = set(i for i in range(k) if B_list[i] > 0)
    V_set = set(V)

    while I:
        best_gain = -float('inf')
        best_pair = None
        supp = state.support()
        candidates = V_set - supp
        if not candidates:
            break
        for e in candidates:
            for i in I:
                gain = F.marginal_gain(state, e, i)
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (e, i)
        if best_pair is None:
            break
        state = state.assign(best_pair[0], best_pair[1])
        if len(state.support_i(best_pair[1])) >= B_list[best_pair[1]]:
            I.remove(best_pair[1])
    return state


def k_greedy_is(F: KSubmodularFunction, V: set, k: int, B_list: list, lazy: bool = True) -> KSubmodularState:
    """
    Greedy algorithm for Individual Size constraints.
    """
    if lazy:
        return k_greedy_is_lazy(F, V, k, B_list)
    else:
        return k_greedy_is_naive(F, V, k, B_list)
