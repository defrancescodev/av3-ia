import unittest
from dataclasses import replace
from math import cos, e, exp, pi, sin, sqrt
from random import Random
from unittest.mock import patch

from algorithms import HillClimbing, LocalRandomSearch, GlobalRandomSearch
from experimento import group_value, mode_table
from problemas import PROBLEMS, Problem


class TestProblems(unittest.TestCase):
    def test_formulas_bounds_and_directions(self):
        x, y = 0.4, -0.7
        expected_values = (
            x*x+y*y,
            exp(-(x*x+y*y))+2*exp(-((x-1.7)**2+(y-1.7)**2)),
            -20*exp(-0.2*sqrt((x*x+y*y)/2))-exp((cos(2*pi*x)+cos(2*pi*y))/2)+20+e,
            x*x+y*y-10*cos(2*pi*x)-10*cos(2*pi*y)+20,
            x*cos(x)/20+2*exp(-x*x-(y-1)**2)+0.01*x*y,
            x*sin(4*pi*x)-y*sin(4*pi*y+pi)+1,
        )
        bounds = (((-100, 100),)*2, ((-2, 4), (-2, 5)), ((-8, 8),)*2,
                   ((-5.12, 5.12),)*2, ((-10, 10),)*2, ((-1, 3),)*2)
        for p, value, box, direction in zip(PROBLEMS, expected_values, bounds, ("min", "max", "min", "min", "max", "max")):
            self.assertAlmostEqual(p.evaluate((x, y)), value, places=13)
            self.assertEqual(p.bounds, box)
            self.assertEqual(p.direction, direction)
            self.assertAlmostEqual(p.evaluate(p.reference_point), p.reference_optimum, places=12)
        self.assertAlmostEqual(PROBLEMS[1].evaluate((1.7, 1.7)), 2+exp(-5.78))
        self.assertAlmostEqual(PROBLEMS[4].evaluate((0, 1)), 2.)

    def test_invalid_bounds(self):
        for point in ((101, 0), (0,), (float("nan"), 0), (0, float("inf"))):
            with self.assertRaises(ValueError):
                PROBLEMS[0].evaluate(point)


class TestAlgorithms(unittest.TestCase):
    def test_validity_and_reproduction_on_same_instance(self):
        for p in PROBLEMS:
            for cls in (HillClimbing, LocalRandomSearch, GlobalRandomSearch):
                algorithm = cls(max_iterations=20, patience=None)
                a = algorithm.run(p, seed=42)
                algorithm.run(p, seed=999)
                self.assertEqual(a, algorithm.run(p, seed=42))
                self.assertTrue(p.is_valid(a.best_point))
                self.assertEqual(p.evaluate(a.best_point), a.objective_value)

    def test_hc_neighbors_metric_and_best_per_iteration(self):
        seen = []

        def objective(point):
            seen.append(point)
            return sum(point)

        p = Problem("teste", "teste", objective, ((-2, 2),)*2, "max", 4, (2, 2))
        r = HillClimbing(epsilon=0.1, max_iterations=1, patience=None).run(p)
        self.assertEqual(seen[0], (-2, -2))
        self.assertEqual(r.evaluations, len(seen))
        self.assertEqual(r.evaluations, 7)  # inicial + 3 direções válidas em cada raio
        self.assertTrue(all(sqrt(sum((x+2)**2 for x in point)) <= 0.1+1e-14 for point in seen[1:]))
        self.assertAlmostEqual(r.objective_value, max(sum(point) for point in seen))

    def test_lrs_rejects_outside_bounds_without_evaluation(self):
        seen = []

        def objective(p):
            seen.append(p)
            return sum(p)

        p = Problem("t", "t", objective, ((0, 1),)*2, "max", 2., (1., 1.))
        with patch("algorithms.busca_local_aleatoria.Random") as mock:
            mock.return_value.uniform.return_value = 0.5
            mock.return_value.gauss.return_value = 100.
            r = LocalRandomSearch(patience=3).run(p, seed=1)
        self.assertEqual(seen, [(0.5, 0.5)])
        self.assertEqual((r.iterations, r.evaluations, r.stop_reason), (3, 1, "sem_melhora"))

    def test_lrs_perturbs_best_and_accepts_only_improvement(self):
        p = Problem("t", "t", lambda p: p[0], ((0, 10),), "max", 10., (10.,))
        with patch("algorithms.busca_local_aleatoria.Random") as mock:
            mock.return_value.uniform.return_value = 5.
            mock.return_value.gauss.side_effect = (6., 4., 7.)
            r = LocalRandomSearch(max_iterations=3, patience=None).run(p)
            self.assertEqual([c.args[0] for c in mock.return_value.gauss.call_args_list], [5., 6., 6.])
            self.assertTrue(all(c.args[1] == 0.5 for c in mock.return_value.gauss.call_args_list))
        self.assertEqual((r.best_point, r.objective_value, r.evaluations), ((7.,), 7., 4))

    def test_grs_uniform_independent_of_best(self):
        p = PROBLEMS[0]
        rng = Random(123)
        candidates = [tuple(rng.uniform(a, b) for a, b in p.bounds) for _ in range(6)]
        r = GlobalRandomSearch(max_iterations=5, patience=None).run(p, seed=123)
        self.assertEqual(r.best_point, min(candidates, key=p.evaluate))
        self.assertEqual((r.iterations, r.evaluations), (5, 6))

    def test_patience_and_limit(self):
        p = replace(PROBLEMS[0], objective=lambda _: 1.)
        for cls in (HillClimbing, LocalRandomSearch, GlobalRandomSearch):
            r = cls(patience=4).run(p, seed=1)
            self.assertEqual((r.iterations, r.stop_reason), (4, "sem_melhora"))
            r = cls(patience=None, max_iterations=7).run(p, seed=1)
            self.assertEqual((r.iterations, r.stop_reason), (7, "max_iteracoes"))

    def test_invalid_parameters(self):
        for value in (0, -1, 1001, 1.5, True):
            with self.assertRaises(ValueError):
                HillClimbing(max_iterations=value)
        for value in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                GlobalRandomSearch(patience=value)
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                HillClimbing(epsilon=value)
        for value in (0, -1, 1, 2, float("nan")):
            with self.assertRaises(ValueError):
                LocalRandomSearch(sigma=value)


class TestMode(unittest.TestCase):
    def test_precision_ties_and_no_repetitions(self):
        self.assertEqual(group_value(1.23445), "1.2344")
        self.assertEqual(group_value(1.23455), "1.2346")
        self.assertEqual(group_value(-0.00001), group_value(0.00001))
        rows = [{"problema": "f1", "algoritmo": "HC", "valor_objetivo": v, "sucesso": False}
                  for v in (1.00001, 1.00002, 2.00001, 2.00002)]
        table = mode_table(rows)[0]
        self.assertEqual(table["frequencia"], 2)
        self.assertEqual(table["modas"], '["1.0000", "2.0000"]')
        table = mode_table(rows[::2])[0]
        self.assertEqual((table["frequencia"], table["quantidade_modas"]), (1, 2))


if __name__ == "__main__":
    unittest.main()
