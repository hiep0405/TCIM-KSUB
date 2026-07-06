from abc import ABC, abstractmethod

class KSubmodularState:
    """
    Represents the state of a k-submodular function assignment.
    A state is represented as k disjoint subsets of a ground set V.
    """
    def __init__(self, k: int, subsets: list = None):
        self.k = k
        if subsets is None:
            self.subsets = [set() for _ in range(k)]
        else:
            self.subsets = [set(s) for s in subsets]

    def support(self) -> set:
        """Returns the union of all subsets (elements assigned to some class)."""
        union_set = set()
        for s in self.subsets:
            union_set.update(s)
        return union_set

    def support_i(self, i: int) -> set:
        """Returns the i-th subset (0-indexed)."""
        return self.subsets[i]

    def assign(self, element, dimension: int) -> 'KSubmodularState':
        """
        Returns a new state with `element` assigned to `dimension` (0-indexed).
        If `dimension` is < 0, the element is removed from all subsets.
        Ensures subsets remain disjoint.
        """
        new_subsets = [set(s) for s in self.subsets]
        for s in new_subsets:
            if element in s:
                s.remove(element)
        if dimension >= 0:
            if dimension >= self.k:
                raise ValueError(f"Dimension {dimension} out of range for k={self.k}")
            new_subsets[dimension].add(element)
        return KSubmodularState(self.k, subsets=new_subsets)

    def get_assignment(self, element) -> int:
        """Returns the 0-indexed subset/dimension of the element, or -1 if unassigned."""
        for i, s in enumerate(self.subsets):
            if element in s:
                return i
        return -1

    def copy(self) -> 'KSubmodularState':
        return KSubmodularState(self.k, subsets=self.subsets)

    def __eq__(self, other):
        if not isinstance(other, KSubmodularState):
            return False
        if self.k != other.k:
            return False
        for s1, s2 in zip(self.subsets, other.subsets):
            if s1 != s2:
                return False
        return True

    def __hash__(self):
        return hash(tuple(frozenset(s) for s in self.subsets))

    def __repr__(self):
        return f"KSubmodularState(k={self.k}, subsets={[list(sorted(s)) for s in self.subsets]})"


class KSubmodularFunction(ABC):
    """
    Abstract base class for k-submodular functions.
    """
    @abstractmethod
    def evaluate(self, state: KSubmodularState) -> float:
        """Evaluates the function value at a given state."""
        pass

    def marginal_gain(self, state: KSubmodularState, element, dimension: int) -> float:
        """Computes the marginal gain of assigning `element` to `dimension`."""
        if state.get_assignment(element) == dimension:
            return 0.0
        new_state = state.assign(element, dimension)
        return self.evaluate(new_state) - self.evaluate(state)


def is_epsilon_AS(F: KSubmodularFunction, f: KSubmodularFunction, epsilon: float, states: list) -> bool:
    """
    Verifies if F is epsilon-AS with respect to f on a given list of states.
    F is epsilon-AS if (1 - epsilon) * f(x) <= F(x) <= (1 + epsilon) * f(x) for all x.
    """
    for state in states:
        val_F = F.evaluate(state)
        val_f = f.evaluate(state)
        # Handle cases where val_f is 0 to avoid division by zero issues in loose checks,
        # but generally the mathematical definition is bounded directly.
        lower_bound = (1.0 - epsilon) * val_f
        upper_bound = (1.0 + epsilon) * val_f
        # Allow tiny float precision margin
        if val_F < lower_bound - 1e-9 or val_F > upper_bound + 1e-9:
            return False
    return True


def is_epsilon_ADR(F: KSubmodularFunction, f: KSubmodularFunction, epsilon: float, states: list, V: set) -> bool:
    """
    Verifies if F is epsilon-ADR with respect to f on a given list of states.
    F is epsilon-ADR if (1 - epsilon) * Delta_u,i f(x) <= Delta_u,i F(x) <= (1 + epsilon) * Delta_u,i f(x)
    for all x, all u in V \\ supp(x), and all i in [k].
    """
    for state in states:
        supp = state.support()
        unassigned = V - supp
        for u in unassigned:
            for i in range(state.k):
                gain_F = F.marginal_gain(state, u, i)
                gain_f = f.marginal_gain(state, u, i)
                lower_bound = (1.0 - epsilon) * gain_f
                upper_bound = (1.0 + epsilon) * gain_f
                if gain_F < lower_bound - 1e-9 or gain_F > upper_bound + 1e-9:
                    return False
    return True
