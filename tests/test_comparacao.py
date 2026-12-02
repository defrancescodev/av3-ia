import unittest

import numpy as np

from algorithms.algoritmo_genetico_continuo import AlgoritmoGeneticoContinuo
from algorithms.tempera_simulada_continua import TemperaSimuladaContinua
from problema_50d import LIMITE_INFERIOR, LIMITE_SUPERIOR, f


class TestFuncao50D(unittest.TestCase):
    def test_minimo_global_e_formula(self):
        self.assertEqual(f(np.zeros(50)), 0.0)
        # cos(pi) = -1: cada coordenada contribui com 10 + 1 + 10
        self.assertAlmostEqual(f(np.ones(50)), 50 * 21)

    def test_avalia_populacao(self):
        P = np.array([np.zeros(50), np.ones(50)])
        np.testing.assert_allclose(f(P), [0.0, 1050.0])


class TestOperadores(unittest.TestCase):
    def test_sbx_preserva_a_soma_dos_pais(self):
        ga = AlgoritmoGeneticoContinuo(10, 1, pc=1.0)
        rng = np.random.default_rng(1)
        pais = rng.uniform(-5, 5, size=(10, 6))
        filhos = ga.sbx(pais, rng)
        np.testing.assert_allclose(filhos[0::2] + filhos[1::2], pais[0::2] + pais[1::2])
        self.assertFalse(np.allclose(filhos, pais))

    def test_sbx_sem_recombinacao_copia_os_pais(self):
        ga = AlgoritmoGeneticoContinuo(10, 1, pc=0.0)
        rng = np.random.default_rng(2)
        pais = rng.uniform(-5, 5, size=(10, 6))
        np.testing.assert_allclose(ga.sbx(pais, rng), pais)

    def test_mutacao_gaussiana_respeita_a_probabilidade(self):
        rng = np.random.default_rng(3)
        filhos = np.zeros((20, 5))
        nunca = AlgoritmoGeneticoContinuo(20, 1, pm=0.0).mutacao_gaussiana(filhos, rng)
        sempre = AlgoritmoGeneticoContinuo(20, 1, pm=1.0).mutacao_gaussiana(filhos, rng)
        np.testing.assert_array_equal(nunca, filhos)
        self.assertTrue(np.all(sempre != 0))

    def test_tempera_altera_somente_epsilon_posicoes(self):
        sa = TemperaSimuladaContinua(10, epsilon=3)
        x = np.zeros(50)
        x_cand = sa.perturb(x, np.random.default_rng(4))
        self.assertEqual(np.count_nonzero(x_cand), 3)
        self.assertEqual(np.count_nonzero(x), 0)


class TestBuscas50D(unittest.TestCase):
    def test_limites_reproducao_e_melhora(self):
        for algorithm in (AlgoritmoGeneticoContinuo(20, 30), TemperaSimuladaContinua(600)):
            a = algorithm.run(f, 50, LIMITE_INFERIOR, LIMITE_SUPERIOR, seed=5)
            b = algorithm.run(f, 50, LIMITE_INFERIOR, LIMITE_SUPERIOR, seed=5)
            np.testing.assert_array_equal(a.x_opt, b.x_opt)
            self.assertTrue(np.all((a.x_opt >= LIMITE_INFERIOR) & (a.x_opt <= LIMITE_SUPERIOR)))
            self.assertAlmostEqual(f(a.x_opt), a.f_opt)
            self.assertTrue(np.all(np.diff(a.hist) <= 0))
            self.assertLess(a.f_opt, a.hist[0])

    def test_parametros_invalidos(self):
        for kwargs in ({"populacao": 3}, {"torneio": 0}, {"pm": 2}, {"elite": 100}):
            with self.assertRaises(ValueError):
                AlgoritmoGeneticoContinuo(**kwargs)
        with self.assertRaises(ValueError):
            TemperaSimuladaContinua(0)


if __name__ == "__main__":
    unittest.main()
