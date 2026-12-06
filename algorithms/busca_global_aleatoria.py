"""Busca global uniforme na caixa, sem parâmetro sigma."""

from random import Random
from algorithms.base import Search


class GlobalRandomSearch(Search):
    def run(self, problem, *, seed=None):
        rng = Random(seed)

        def sample_point():
            return tuple(rng.uniform(a, b) for a, b in problem.bounds)

        def candidates(point):
            yield sample_point()

        return self._run(problem, sample_point(), candidates)
