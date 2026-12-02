"""Têmpera Simulada (Simulated Annealing) para o problema das 8 rainhas."""

from dataclasses import dataclass
from math import exp, isfinite
from random import Random
from algorithms.base import require_positive_finite
from rainhas import Board, EightQueensProblem


@dataclass(frozen=True)
class AnnealingResult:
    best_board: Board
    objective_value: float
    attacking_pairs: int
    is_solution: bool
    iterations: int
    evaluations: int
    final_temperature: float
    stop_reason: str
    history: tuple[float, ...] = ()  # aptidão do estado atual por iteração


class SimulatedAnnealing:
    """Busca por Têmpera Simulada com perturbação local em uma coluna."""

    def __init__(
        self,
        initial_temperature: float = 5.0,
        cooling_rate: float = 0.99,
        *,
        max_iterations: int = 2000,
        min_temperature: float = 1e-8,
    ):
        require_positive_finite(initial_temperature, "temperatura_inicial")
        if not isfinite(cooling_rate) or not (0.0 < cooling_rate < 1.0):
            raise ValueError("taxa_resfriamento deve estar em (0, 1)")
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("max_iteracoes deve ser inteiro positivo")
        if not isfinite(min_temperature) or min_temperature < 0.0:
            raise ValueError("temperatura_minima deve ser finita e >= 0")

        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.max_iterations = max_iterations
        self.min_temperature = min_temperature

    def _random_board(self, rng: Random, size: int) -> Board:
        return tuple(rng.randint(1, size) for _ in range(size))

    def _perturb(self, board: Board, rng: Random, size: int) -> Board:
        """Move uma única rainha para outra linha na mesma coluna (56 vizinhos)."""
        col = rng.randrange(size)
        current_row = board[col]
        new_row = rng.randint(1, size - 1)
        if new_row >= current_row:
            new_row += 1
        return board[:col] + (new_row,) + board[col + 1 :]

    def _cool(self, temperature: float) -> float:
        """Decaimento geométrico T_{k+1} = alpha * T_k."""
        return max(temperature * self.cooling_rate, self.min_temperature)

    def _accept(self, delta: float, temperature: float, rng: Random) -> bool:
        """Critério de Metropolis para maximização (delta = f(y) - f(x))."""
        if delta > 0:
            return True
        if temperature <= 0.0:
            return False
        return rng.random() < exp(delta / temperature)

    def run(
        self,
        problem: EightQueensProblem | None = None,
        *,
        seed: int | None = None,
        initial_board: Board | None = None,
    ) -> AnnealingResult:
        problem = problem or EightQueensProblem()
        rng = Random(seed)

        current_board = (
            initial_board
            if initial_board is not None
            else self._random_board(rng, problem.size)
        )
        current_value = problem.evaluate(current_board)
        best_board = current_board
        best_value = current_value
        evaluations = 1
        temperature = self.initial_temperature

        if problem.is_solution(best_board):
            return AnnealingResult(
                best_board=best_board,
                objective_value=best_value,
                attacking_pairs=0,
                is_solution=True,
                iterations=0,
                evaluations=evaluations,
                final_temperature=temperature,
                stop_reason="otimo_encontrado",
            )

        history = [current_value]
        stop_reason = "max_iteracoes"
        iteration = 0
        for iteration in range(1, self.max_iterations + 1):
            candidate = self._perturb(current_board, rng, problem.size)
            candidate_value = problem.evaluate(candidate)
            evaluations += 1

            delta = candidate_value - current_value
            if self._accept(delta, temperature, rng):
                current_board, current_value = candidate, candidate_value
                if current_value > best_value:
                    best_board, best_value = current_board, current_value
                    if best_value == problem.optimal_value:
                        history.append(current_value)
                        stop_reason = "otimo_encontrado"
                        break

            history.append(current_value)
            temperature = self._cool(temperature)

        solved = problem.is_solution(best_board)
        if stop_reason == "otimo_encontrado" and not solved:
            raise RuntimeError("Falha de validação: ótimo declarado possui ataques")

        return AnnealingResult(
            best_board=best_board,
            objective_value=best_value,
            attacking_pairs=problem.attacking_pairs(best_board),
            is_solution=solved,
            iterations=iteration,
            evaluations=evaluations,
            final_temperature=temperature,
            stop_reason=stop_reason,
            history=tuple(history),
        )


TemperaSimulada = SimulatedAnnealing