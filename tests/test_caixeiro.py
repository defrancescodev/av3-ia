import unittest
from math import isclose
from random import Random
from algorithms.algoritmo_genetico_caixeiro import TSPGeneticAlgorithm

from caixeiro import (
    DEFAULT_CSV_PATH,
    TSPPoint,
    TSPProblem,
    euclidean_distance_3d,
    load_tsp_csv,
)


class TestCaixeiroViajante(unittest.TestCase):
    def test_leitura_csv_regioes_e_origem(self):
        origin, regions = load_tsp_csv(DEFAULT_CSV_PATH)
        self.assertEqual(origin.region, 0)
        self.assertEqual(origin.coords, (0.0, 0.0, 0.0))
        self.assertEqual(sorted(regions.keys()), [1, 2, 3, 4])
        for region_id, pts in regions.items():
            self.assertEqual(len(pts), 40, f"Região {region_id} deveria ter 40 pontos")

    def test_selecao_pontos_por_regiao(self):
        problem = TSPProblem.from_csv(DEFAULT_CSV_PATH, points_per_region=40)
        self.assertEqual(problem.num_points, 160)
        self.assertEqual(problem.region_counts(), {1: 40, 2: 40, 3: 40, 4: 40})

        sub = TSPProblem.from_csv(DEFAULT_CSV_PATH, points_per_region=35, seed=42)
        self.assertEqual(sub.num_points, 140)
        self.assertEqual(sub.region_counts(), {1: 35, 2: 35, 3: 35, 4: 35})

        for invalid_n in (30, 60, 25, 41):
            with self.assertRaises(ValueError):
                TSPProblem.from_csv(DEFAULT_CSV_PATH, points_per_region=invalid_n)

    def test_custo_exemplo_pequeno_com_retorno_a_origem(self):
        # Origem (0,0,0), P0=(3,0,0), P1=(3,4,0), P2=(0,4,0)
        # Rota (0,1,2): 3 + 4 + 3 + 4 = 14.0
        # Rota (0,2,1): 3 + 5 + 3 + 5 = 16.0
        problem = TSPProblem(
            TSPPoint(0, 0.0, 0.0, 0.0, 0),
            (
                TSPPoint(1, 3.0, 0.0, 0.0, 1),
                TSPPoint(2, 3.0, 4.0, 0.0, 1),
                TSPPoint(3, 0.0, 4.0, 0.0, 1),
            ),
        )
        self.assertTrue(isclose(euclidean_distance_3d((0.0, 0.0, 0.0), (3.0, 4.0, 0.0)), 5.0))
        self.assertTrue(isclose(problem.route_cost((0, 1, 2)), 14.0))
        self.assertTrue(isclose(problem.route_cost((0, 2, 1)), 16.0))

    def test_validacao_permutacao(self):
        problem = TSPProblem.from_csv(DEFAULT_CSV_PATH, points_per_region=40)
        route = problem.random_route(Random(42))
        self.assertTrue(problem.is_valid_route(route))
        self.assertGreater(problem.route_cost(route), 0.0)

        # Rota com gene duplicado e rota com tamanho incorreto devem ser rejeitadas
        duplicated = (0, 0) + tuple(range(2, problem.num_points))
        self.assertFalse(problem.is_valid_route(duplicated))
        with self.assertRaises(ValueError):
            problem.route_cost(duplicated)
        with self.assertRaises(ValueError):
            problem.route_cost((0, 1, 2))


if __name__ == "__main__":
    unittest.main()

class TestAlgoritmoGeneticoCaixeiro(unittest.TestCase):
    def _small_problem(self) -> TSPProblem:
        return TSPProblem(
            TSPPoint(0, 0.0, 0.0, 0.0, 0),
            (
                TSPPoint(1, 3.0, 0.0, 0.0, 1),
                TSPPoint(2, 3.0, 4.0, 0.0, 1),
                TSPPoint(3, 0.0, 4.0, 0.0, 1),
                TSPPoint(4, 1.0, 2.0, 0.0, 1),
                TSPPoint(5, 2.0, 1.0, 0.0, 1),
                TSPPoint(6, 4.0, 2.0, 0.0, 1),
            ),
        )

    def test_crossover_dois_pontos_preserva_permutacao(self):
        ga = TSPGeneticAlgorithm(population_size=10, max_generations=5)
        rng = Random(7)
        p1 = [0, 1, 2, 3, 4, 5, 6, 7]
        p2 = [7, 6, 5, 4, 3, 2, 1, 0]
        for _ in range(30):
            c1, c2 = ga._two_point_crossover(p1, p2, rng)
            self.assertEqual(sorted(c1), p1)
            self.assertEqual(sorted(c2), p1)

    def test_mutacao_swap_altera_exatamente_dois_genes(self):
        ga_always = TSPGeneticAlgorithm(population_size=10, max_generations=5, mutation_rate=1.0)
        ga_never = TSPGeneticAlgorithm(population_size=10, max_generations=5, mutation_rate=0.0)
        rng = Random(99)

        original = [0, 1, 2, 3, 4, 5]
        mutated = original[:]
        ga_always._swap_mutate(mutated, rng)
        diffs = [i for i in range(len(original)) if mutated[i] != original[i]]
        self.assertEqual(len(diffs), 2)
        self.assertEqual(sorted(mutated), original)

        unchanged = original[:]
        ga_never._swap_mutate(unchanged, rng)
        self.assertEqual(unchanged, original)

    def test_parada_custo_aceitavel_e_max_geracoes(self):
        problem = self._small_problem()

        ga_target = TSPGeneticAlgorithm(
            population_size=20,
            max_generations=50,
            reference_optimum=10.0,
            tolerance=100.0,
        )
        res_target = ga_target.run(problem, seed=42)
        self.assertTrue(res_target.target_reached)
        self.assertEqual(res_target.stop_reason, "custo_aceitavel")
        self.assertTrue(problem.is_valid_route(res_target.best_route))

        ga_limit = TSPGeneticAlgorithm(
            population_size=10,
            max_generations=15,
            reference_optimum=0.0,
            tolerance=0.1,
        )
        res_limit = ga_limit.run(problem, seed=42)
        self.assertFalse(res_limit.target_reached)
        self.assertEqual(res_limit.stop_reason, "max_geracoes")
        self.assertEqual(res_limit.generations, 15)

    def test_reprodutibilidade_e_elitismo(self):
        problem = self._small_problem()
        ga = TSPGeneticAlgorithm(
            population_size=20,
            max_generations=25,
            elitism_count=2,
            mutation_rate=0.01,
        )
        r1 = ga.run(problem, seed=123)
        r2 = ga.run(problem, seed=123)
        self.assertEqual(r1, r2)
        self.assertLessEqual(r1.best_cost, r1.initial_best_cost)