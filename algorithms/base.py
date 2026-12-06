"""Contratos e contadores compartilhados; nenhum algoritmo pronto de otimização."""

from dataclasses import dataclass
from math import isfinite
from problemas import Point, Problem


@dataclass(frozen=True)
class Result:
    best_point: Point
    objective_value: float
    iterations: int
    evaluations: int
    stop_reason: str


class Search:
    def __init__(self, *, max_iterations=1000, patience=100):
        if type(max_iterations) is not int or not 1 <= max_iterations <= 1000:
            raise ValueError("max_iteracoes deve ser inteiro entre 1 e 1000")
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("paciencia deve ser inteiro positivo ou None")
        self.max_iterations = max_iterations
        self.patience = patience

    def _run(self, problem: Problem, initial_point, candidates):
        best_point = initial_point
        best_value = problem.evaluate(initial_point)
        evaluations = 1
        without_improvement = 0
        reason = "max_iteracoes"
        for iteration in range(1, self.max_iterations + 1):
            previous_value = best_value
            for candidate in candidates(best_point):
                if not problem.is_valid(candidate):
                    continue
                value = problem.evaluate(candidate)
                evaluations += 1
                if problem.is_better(value, best_value):
                    best_point, best_value = candidate, value
            without_improvement = 0 if problem.is_better(best_value, previous_value) else without_improvement + 1
            if self.patience is not None and without_improvement >= self.patience:
                reason = "sem_melhora"
                break
        return Result(best_point, best_value, iteration, evaluations, reason)


def require_positive_finite(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} deve ser positivo e finito")
