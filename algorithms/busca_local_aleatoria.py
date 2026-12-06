"""Busca local com perturbação normal e aceitação estrita de melhoras."""

from random import Random
from algorithms.base import Search, require_positive_finite


class LocalRandomSearch(Search):
    def __init__(self, sigma=0.5, *, max_iterations=1000, patience=100):
        super().__init__(max_iterations=max_iterations, patience=patience)
        require_positive_finite(sigma, "sigma")
        if sigma >= 1:
            raise ValueError("sigma deve ser menor que 1")
        self.sigma = sigma

    def run(self, problem, *, seed=None):
        rng = Random(seed)
        initial_point = tuple(rng.uniform(a, b) for a, b in problem.bounds)

        def candidates(point):
            yield tuple(rng.gauss(x, self.sigma) for x in point)

        return self._run(problem, initial_point, candidates)
