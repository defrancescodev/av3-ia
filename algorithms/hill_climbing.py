"""Hill Climbing com vizinhança finita na bola euclidiana."""

from itertools import product
from math import sqrt
from algorithms.base import Search, require_positive_finite


class HillClimbing(Search):
    def __init__(self, epsilon=0.1, *, max_iterations=1000, patience=100):
        super().__init__(max_iterations=max_iterations, patience=patience)
        require_positive_finite(epsilon, "epsilon")
        self.epsilon = epsilon

    def run(self, problem, *, seed=None):
        directions = tuple(
            tuple(v/sqrt(sum(x*x for x in d)) for v in d)
            for d in product((-1, 0, 1), repeat=len(problem.bounds)) if any(d)
        )

        def candidates(point):
            for radius in (self.epsilon, self.epsilon/2):
                for direction in directions:
                    yield tuple(x + radius*d for x, d in zip(point, direction))

        initial_point = tuple(a for a, _ in problem.bounds)
        return self._run(problem, initial_point, candidates)
