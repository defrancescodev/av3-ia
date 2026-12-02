"""Hill Climbing com vizinhos sorteados em |x_opt - y| <= epsilon."""

from random import Random
from algorithms.base import Search, require_positive_finite


class HillClimbing(Search):
    def __init__(self, epsilon=0.1, *, neighbors=16, max_iterations=1000, patience=100):
        super().__init__(max_iterations=max_iterations, patience=patience)
        require_positive_finite(epsilon, "epsilon")
        if type(neighbors) is not int or neighbors < 1:
            raise ValueError("vizinhos deve ser inteiro positivo")
        self.epsilon = epsilon
        self.neighbors = neighbors

    def run(self, problem, *, seed=None):
        rng = Random(seed)

        def candidates(point):
            for _ in range(self.neighbors):
                yield tuple(rng.uniform(x - self.epsilon, x + self.epsilon) for x in point)

        initial_point = tuple(a for a, _ in problem.bounds)
        return self._run(problem, initial_point, candidates)
