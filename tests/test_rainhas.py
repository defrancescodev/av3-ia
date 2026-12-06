import unittest
from algorithms.tempera_simulada import SimulatedAnnealing
from rainhas import (
    EightQueensProblem,
    count_attacking_pairs,
    evaluate_board,
    is_solution,
    is_valid_board,
)
from experimento_rainhas import TARGET_SOLUTIONS, collect_distinct_solutions

class TestOitoRainhasTemperaSimulada(unittest.TestCase):
    def test_coleta_92_solucoes_distintas_e_validas(self):
        summary = collect_distinct_solutions(
            target=TARGET_SOLUTIONS,
            base_seed=20261206,
            initial_temperature=5.0,
            cooling_rate=0.99,
            max_iterations=2000,
        )
        self.assertTrue(summary.target_reached)
        self.assertEqual(len(summary.solutions), 92)
        self.assertTrue(all(is_solution(board) for board in summary.solutions))
        self.assertEqual(
            summary.successful_runs,
            len(summary.solutions) + summary.duplicate_solutions,
        )
        self.assertGreater(summary.total_iterations, 0)
        self.assertGreaterEqual(summary.elapsed_seconds, 0.0)

    def test_preserva_rotacoes_e_reflexoes_distintas(self):
        # Reflexão vertical de uma solução válida gera outra configuração distinta
        sol = (1, 5, 8, 6, 3, 7, 2, 4)
        reflexao = tuple(9 - r for r in sol)
        self.assertNotEqual(sol, reflexao)
        self.assertTrue(is_solution(sol))
        self.assertTrue(is_solution(reflexao))
        self.assertEqual(len({sol, reflexao, sol}), 2)


    def test_figura_1_pdf(self):
        # Exemplo da Figura 1 do enunciado: x = [5, 1, 4, 2, 6, 1, 4, 7] -> h=7, f=21
        board = (5, 1, 4, 2, 6, 1, 4, 7)
        self.assertTrue(is_valid_board(board))
        self.assertEqual(count_attacking_pairs(board), 7)
        self.assertEqual(evaluate_board(board), 21.0)
        self.assertFalse(is_solution(board))

    def test_solucao_valida(self):
        board = (1, 5, 8, 6, 3, 7, 2, 4)
        self.assertEqual(count_attacking_pairs(board), 0)
        self.assertEqual(evaluate_board(board), 28.0)
        self.assertTrue(is_solution(board))

    def test_tabuleiros_invalidos(self):
        for bad in ((1, 2, 3), (0, 1, 2, 3, 4, 5, 6, 7), (1, 2, 3, 4, 5, 6, 7, 9)):
            self.assertFalse(is_valid_board(bad))
            with self.assertRaises(ValueError):
                evaluate_board(bad)

    def test_perturbacao_altera_exatamente_uma_coluna(self):
        sa = SimulatedAnnealing()
        from random import Random

        rng = Random(123)
        board = (5, 1, 4, 2, 6, 1, 4, 7)
        for _ in range(50):
            neighbor = sa._perturb(board, rng, 8)
            diffs = [i for i in range(8) if neighbor[i] != board[i]]
            self.assertEqual(len(diffs), 1)
            self.assertTrue(is_valid_board(neighbor))

    def test_reprodutibilidade_e_parada_no_otimo(self):
        problem = EightQueensProblem()
        sa = SimulatedAnnealing(initial_temperature=5.0, cooling_rate=0.99, max_iterations=2000)
        r1 = sa.run(problem, seed=42)
        r2 = sa.run(problem, seed=42)
        self.assertEqual(r1, r2)
        self.assertTrue(r1.is_solution)
        self.assertEqual(r1.stop_reason, "otimo_encontrado")
        self.assertEqual(r1.attacking_pairs, 0)
        self.assertEqual(r1.objective_value, 28.0)
        self.assertTrue(problem.is_solution(r1.best_board))


if __name__ == "__main__":
    unittest.main()