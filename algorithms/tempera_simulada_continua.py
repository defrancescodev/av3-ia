"""Têmpera Simulada para variáveis reais.

Segue a estrutura de busca_discreta_SA.py (material da disciplina): perturbação
de `epsilon` posições escolhidas por permutação, aceitação de pioras com
probabilidade exp(-(f_cand - f_atual)/T) e resfriamento geométrico.
"""

import numpy as np

from algorithms.algoritmo_genetico_continuo import ContinuousResult


class TemperaSimuladaContinua:
    def __init__(self, max_it=50000, *, T_inicial=100.0, T_final=1e-3, sigma=0.5, epsilon=1):
        if max_it < 1:
            raise ValueError("max_it deve ser positivo")
        if not 0 < T_final <= T_inicial:
            raise ValueError("exige 0 < T_final <= T_inicial")
        if sigma <= 0 or epsilon < 1:
            raise ValueError("sigma deve ser > 0 e epsilon >= 1")
        self.max_it = max_it
        self.T_inicial = T_inicial
        self.T_final = T_final
        self.sigma = sigma
        self.epsilon = epsilon

    def perturb(self, x, rng):
        """Altera apenas `epsilon` das n coordenadas."""
        idx = rng.permutation(len(x))[:self.epsilon]
        x_cand = np.copy(x)
        x_cand[idx] += rng.normal(0.0, self.sigma, size=len(idx))
        return x_cand

    def run(self, f, n, limite_inferior, limite_superior, *, seed=None):
        rng = np.random.default_rng(seed)
        x_atual = rng.uniform(limite_inferior, limite_superior, size=n)
        f_atual = float(f(x_atual))
        x_opt, f_opt = x_atual, f_atual
        T = self.T_inicial
        alpha = (self.T_final / self.T_inicial) ** (1.0 / self.max_it)
        hist = [f_opt]

        for _ in range(self.max_it):
            x_cand = np.clip(self.perturb(x_atual, rng), limite_inferior, limite_superior)
            f_cand = float(f(x_cand))
            if f_cand < f_atual or np.exp(-(f_cand - f_atual) / T) >= rng.uniform(0, 1):
                x_atual, f_atual = x_cand, f_cand
                if f_atual < f_opt:
                    x_opt, f_opt = x_atual, f_atual
            T *= alpha
            hist.append(f_opt)

        return ContinuousResult(x_opt, f_opt, self.max_it, self.max_it + 1, np.array(hist))
