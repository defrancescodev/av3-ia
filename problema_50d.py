"""Função da seção 2.3: f(x) = 10n + soma(x_i^2 - 10 cos(pi x_i)), com n = 50.

O argumento do cosseno é pi*x_i, como está no enunciado, e não 2*pi*x_i da
Rastrigin usual. O enunciado não informa o domínio; adotou-se [-5.12, 5.12]^50,
o mesmo da Rastrigin. O mínimo global é f(0) = 0.
"""

import numpy as np

N_DIMENSOES = 50
LIMITE_INFERIOR = -5.12
LIMITE_SUPERIOR = 5.12


def f(x):
    """Avalia um vetor (n,) ou uma população (N, n)."""
    x = np.asarray(x, dtype=float)
    return 10 * x.shape[-1] + np.sum(x**2 - 10 * np.cos(np.pi * x), axis=-1)
