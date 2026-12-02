"""Algoritmo genético não canônico (genes reais) para a seção 2.3.

Seleção por torneio, recombinação SBX, mutação gaussiana e elitismo.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContinuousResult:
    x_opt: np.ndarray
    f_opt: float
    iterations: int
    evaluations: int
    hist: np.ndarray  # melhor valor conhecido após cada iteração/geração


class AlgoritmoGeneticoContinuo:
    def __init__(self, populacao=100, max_geracoes=500, *, torneio=3, pc=0.9,
                 eta=1.0, pm=0.02, sigma=0.5, elite=2):
        if populacao < 2 or populacao % 2:
            raise ValueError("populacao deve ser par e >= 2")
        if max_geracoes < 1:
            raise ValueError("max_geracoes deve ser positivo")
        if not 1 <= torneio <= populacao:
            raise ValueError("torneio deve estar entre 1 e populacao")
        if not (0 <= pc <= 1 and 0 <= pm <= 1):
            raise ValueError("pc e pm devem estar em [0, 1]")
        if eta < 0 or sigma <= 0:
            raise ValueError("eta deve ser >= 0 e sigma > 0")
        if not 0 <= elite < populacao:
            raise ValueError("elite deve estar em [0, populacao)")
        self.populacao = populacao
        self.max_geracoes = max_geracoes
        self.torneio = torneio
        self.pc = pc
        self.eta = eta
        self.pm = pm
        self.sigma = sigma
        self.elite = elite

    def selecao(self, P, aptidao, rng):
        """Torneio: de cada grupo sorteado vence o indivíduo de menor custo."""
        competidores = rng.integers(0, len(P), size=(len(P), self.torneio))
        vencedores = competidores[np.arange(len(P)), np.argmin(aptidao[competidores], axis=1)]
        return P[vencedores]

    def sbx(self, pais, rng):
        """Simulated Binary Crossover aplicado aos pares consecutivos."""
        p1, p2 = pais[0::2], pais[1::2]
        u = rng.uniform(size=p1.shape)
        expoente = 1.0 / (self.eta + 1.0)
        beta = np.where(u <= 0.5, (2 * u) ** expoente, (1 / (2 * (1 - u))) ** expoente)
        beta[rng.uniform(size=len(p1)) > self.pc] = 1.0  # par copiado sem recombinar
        filhos = np.empty_like(pais)
        filhos[0::2] = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
        filhos[1::2] = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
        return filhos

    def mutacao_gaussiana(self, filhos, rng):
        """Soma ruído N(0, sigma^2) a cada gene com probabilidade pm."""
        mascara = rng.uniform(size=filhos.shape) < self.pm
        return filhos + mascara * rng.normal(0.0, self.sigma, size=filhos.shape)

    def run(self, f, n, limite_inferior, limite_superior, *, seed=None):
        rng = np.random.default_rng(seed)
        P = rng.uniform(limite_inferior, limite_superior, size=(self.populacao, n))
        aptidao = f(P)
        melhor = np.argmin(aptidao)
        x_opt, f_opt = P[melhor].copy(), float(aptidao[melhor])
        hist = [f_opt]

        for _ in range(self.max_geracoes):
            filhos = self.sbx(self.selecao(P, aptidao, rng), rng)
            filhos = self.mutacao_gaussiana(filhos, rng)
            filhos = np.clip(filhos, limite_inferior, limite_superior)
            aptidao_filhos = f(filhos)
            if self.elite:
                elite = np.argsort(aptidao)[:self.elite]
                piores = np.argsort(aptidao_filhos)[-self.elite:]
                filhos[piores] = P[elite]
                aptidao_filhos[piores] = aptidao[elite]
            P, aptidao = filhos, aptidao_filhos
            melhor = np.argmin(aptidao)
            if aptidao[melhor] < f_opt:
                x_opt, f_opt = P[melhor].copy(), float(aptidao[melhor])
            hist.append(f_opt)

        # A elite já era conhecida, mas é contada como filho descartado:
        # cada geração faz exatamente `populacao` avaliações.
        evaluations = self.populacao * (self.max_geracoes + 1)
        return ContinuousResult(x_opt, f_opt, self.max_geracoes, evaluations, np.array(hist))
