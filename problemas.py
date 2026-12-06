"""Seis problemas contínuos da seção 1 do enunciado (páginas 2–5)."""

from dataclasses import dataclass
from math import cos, e, exp, isfinite, pi, sin, sqrt
from typing import Callable

Point = tuple[float, ...]


@dataclass(frozen=True)
class Problem:
    identifier: str
    name: str
    objective: Callable[[Point], float]
    bounds: tuple[tuple[float, float], ...]
    direction: str
    reference_optimum: float
    reference_point: Point
    approximate_reference: bool = False

    def __post_init__(self):
        if self.direction not in ("min", "max"):
            raise ValueError("Sentido deve ser min ou max")
        if not self.bounds or any(
            not (isfinite(a) and isfinite(b) and a < b) for a, b in self.bounds
        ):
            raise ValueError("Limites devem ser finitos, com inferior < superior")

    def is_valid(self, point: Point) -> bool:
        return len(point) == len(self.bounds) and all(
            isfinite(x) and a <= x <= b
            for x, (a, b) in zip(point, self.bounds)
        )

    def evaluate(self, point: Point) -> float:
        if not self.is_valid(point):
            raise ValueError("Ponto fora da caixa ou dimensão inválida")
        value = self.objective(point)
        if not isfinite(value):
            raise ValueError("Objetivo não finito")
        return value

    def is_better(self, new_value: float, current_value: float) -> bool:
        return new_value < current_value if self.direction == "min" else new_value > current_value


def quadratic(p):
    x, y = p
    return x*x + y*y


def gaussians(p):
    x, y = p
    return exp(-(x*x + y*y)) + 2*exp(-((x-1.7)**2 + (y-1.7)**2))


def ackley(p):
    x, y = p
    return -20*exp(-0.2*sqrt(0.5*(x*x+y*y))) - exp(
        0.5*(cos(2*pi*x)+cos(2*pi*y))
    ) + 20 + e


def rastrigin(p):
    return sum(x*x - 10*cos(2*pi*x) + 10 for x in p)


def cosine_gaussian(p):
    x, y = p
    return x*cos(x)/20 + 2*exp(-x*x-(y-1)**2) + 0.01*x*y


def oscillatory(p):
    x, y = p
    return x*sin(4*pi*x) - y*sin(4*pi*y+pi) + 1



PROBLEMS = (
    Problem("f1", "Quadrática", quadratic, ((-100, 100),)*2, "min", 0., (0., 0.)),
    Problem("f2", "Duas gaussianas", gaussians, ((-2, 4), (-2, 5)),
             "max", 2.003116746063169, (1.6973307049274444, 1.6973307013511654), True),
    Problem("f3", "Ackley", ackley, ((-8, 8),)*2, "min", 0., (0., 0.)),
    Problem("f4", "Rastrigin", rastrigin, ((-5.12, 5.12),)*2, "min", 0., (0., 0.)),
    Problem("f5", "Cosseno e gaussiana", cosine_gaussian, ((-10, 10),)*2,
             "max", 2.000449969062044, (0.01499924659729076, 1.0000375032424926), True),
    Problem("f6", "Oscilatória", oscillatory, ((-1, 3),)*2,
             "max", 6.25241038062895, (2.6274094605445866, 2.6274094605445866), True),
)
