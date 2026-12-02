"""Algoritmo Genético para o problema do caixeiro-viajante 3D (seção 2.2)."""

from dataclasses import dataclass
from math import isfinite
from random import Random

from caixeiro import Route, TSPProblem


@dataclass(frozen=True)
class TSPGeneticResult:
    best_route: Route
    best_cost: float
    initial_best_cost: float
    generations: int
    evaluations: int
    target_reached: bool
    stop_reason: str
    history: tuple[float, ...] = ()  # melhor custo conhecido por geração


class TSPGeneticAlgorithm:
    """GA com torneio, crossover de dois pontos (OX1), mutação swap (1%) e elitismo opcional."""

    def __init__(
        self,
        population_size: int = 60,
        max_generations: int = 500,
        *,
        tournament_size: int = 3,
        crossover_rate: float = 0.9,
        mutation_rate: float = 0.01,
        elitism_count: int = 0,
        reference_optimum: float | None = None,
        tolerance: float | None = None,
    ):
        if type(population_size) is not int or population_size < 2:
            raise ValueError("population_size deve ser inteiro >= 2")
        if type(max_generations) is not int or max_generations < 1:
            raise ValueError("max_generations deve ser inteiro positivo")
        if type(tournament_size) is not int or not (1 <= tournament_size <= population_size):
            raise ValueError("tournament_size deve ser inteiro entre 1 e population_size")
        if not isfinite(crossover_rate) or not (0.0 <= crossover_rate <= 1.0):
            raise ValueError("crossover_rate deve estar em [0, 1]")
        if not isfinite(mutation_rate) or not (0.0 <= mutation_rate <= 1.0):
            raise ValueError("mutation_rate deve estar em [0, 1]")
        if type(elitism_count) is not int or not (0 <= elitism_count < population_size):
            raise ValueError("elitism_count deve ser inteiro em [0, population_size)")

        if (reference_optimum is None) != (tolerance is None):
            raise ValueError("reference_optimum e tolerance devem ser informados juntos")
        if reference_optimum is not None:
            if not isfinite(reference_optimum) or reference_optimum < 0:
                raise ValueError("reference_optimum deve ser finito e >= 0")
            if not isfinite(tolerance) or tolerance < 0:
                raise ValueError("tolerance deve ser finito e >= 0")

        self.population_size = population_size
        self.max_generations = max_generations
        self.tournament_size = tournament_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism_count = elitism_count
        self.reference_optimum = reference_optimum
        self.tolerance = tolerance

    @property
    def acceptable_cost(self) -> float | None:
        """Limiar aceitável para minimização: Psi(x*) + epsilon (slide 77/108)."""
        if self.reference_optimum is None or self.tolerance is None:
            return None
        return self.reference_optimum + self.tolerance

    def _tournament_select(
        self, population: list[list[int]], costs: list[float], rng: Random
    ) -> list[int]:
        competitors = rng.sample(range(len(population)), self.tournament_size)
        winner_idx = min(competitors, key=costs.__getitem__)
        return population[winner_idx]

    def _two_point_crossover(
        self, parent1: list[int], parent2: list[int], rng: Random
    ) -> tuple[list[int], list[int]]:
        """Crossover de dois pontos adaptado a permutações (Order Crossover / OX1)."""
        size = len(parent1)
        if size < 2:
            return parent1[:], parent2[:]

        cut1, cut2 = sorted(rng.sample(range(size), 2))

        seg1 = parent1[cut1:cut2]
        seg1_set = set(seg1)
        rest1 = [g for g in parent2[cut2:] + parent2[:cut2] if g not in seg1_set]
        child1 = rest1[size - cut2 :] + seg1 + rest1[: size - cut2]

        seg2 = parent2[cut1:cut2]
        seg2_set = set(seg2)
        rest2 = [g for g in parent1[cut2:] + parent1[:cut2] if g not in seg2_set]
        child2 = rest2[size - cut2 :] + seg2 + rest2[: size - cut2]

        return child1, child2

    def _swap_mutate(self, route: list[int], rng: Random) -> None:
        """Mutação por troca de dois genes distintos com probabilidade mutation_rate."""
        if len(route) >= 2 and rng.random() <= self.mutation_rate:
            i, j = rng.sample(range(len(route)), 2)
            route[i], route[j] = route[j], route[i]

    def run(self, problem: TSPProblem, *, seed: int | None = None) -> TSPGeneticResult:
        rng = Random(seed)
        base = list(range(problem.num_points))

        population: list[list[int]] = []
        for _ in range(self.population_size):
            ind = base[:]
            rng.shuffle(ind)
            population.append(ind)

        costs = [problem.route_cost(tuple(ind)) for ind in population]
        evaluations = self.population_size

        best_idx = min(range(self.population_size), key=costs.__getitem__)
        best_route = tuple(population[best_idx])
        best_cost = costs[best_idx]
        initial_best_cost = best_cost

        target = self.acceptable_cost
        if target is not None and best_cost <= target:
            return TSPGeneticResult(
                best_route=best_route,
                best_cost=best_cost,
                initial_best_cost=initial_best_cost,
                generations=0,
                evaluations=evaluations,
                target_reached=True,
                stop_reason="custo_aceitavel",
                history=(best_cost,),
            )

        history = [best_cost]
        stop_reason = "max_geracoes"
        generation = 0
        for generation in range(1, self.max_generations + 1):
            next_population: list[list[int]] = []

            if self.elitism_count > 0:
                elite_indices = sorted(range(self.population_size), key=costs.__getitem__)[
                    : self.elitism_count
                ]
                for idx in elite_indices:
                    next_population.append(population[idx][:])

            while len(next_population) < self.population_size:
                p1 = self._tournament_select(population, costs, rng)
                p2 = self._tournament_select(population, costs, rng)
                if rng.random() <= self.crossover_rate:
                    c1, c2 = self._two_point_crossover(p1, p2, rng)
                else:
                    c1, c2 = p1[:], p2[:]

                self._swap_mutate(c1, rng)
                next_population.append(c1)

                if len(next_population) < self.population_size:
                    self._swap_mutate(c2, rng)
                    next_population.append(c2)

            population = next_population
            costs = [problem.route_cost(tuple(ind)) for ind in population]
            evaluations += self.population_size

            gen_best_idx = min(range(self.population_size), key=costs.__getitem__)
            if costs[gen_best_idx] < best_cost:
                best_cost = costs[gen_best_idx]
                best_route = tuple(population[gen_best_idx])
            history.append(best_cost)

            if target is not None and best_cost <= target:
                stop_reason = "custo_aceitavel"
                break

        if not problem.is_valid_route(best_route):
            raise RuntimeError("Falha de validação: rota retornada não é permutação válida")

        return TSPGeneticResult(
            best_route=best_route,
            best_cost=best_cost,
            initial_best_cost=initial_best_cost,
            generations=generation,
            evaluations=evaluations,
            target_reached=(stop_reason == "custo_aceitavel"),
            stop_reason=stop_reason,
            history=tuple(history),
        )


AlgoritmoGeneticoCaixeiro = TSPGeneticAlgorithm