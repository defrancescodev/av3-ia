"""Auditoria numérica independente das referências aproximadas (biblioteca padrão)."""

import json
from heapq import nlargest
from itertools import product
from pathlib import Path
from problemas import PROBLEMS


def estimate(problem, divisions=200):
    """Malha incluindo bordas; refina os 16 melhores pontos em oito direções.

    Não constitui prova do ótimo global. A busca usa passo decrescente até 1e-10,
    sem compartilhar código com os algoritmos avaliados no experimento.
    """
    (a, b), (c, d) = problem.bounds
    grid = ((a+(b-a)*i/divisions, c+(d-c)*j/divisions)
             for i in range(divisions+1) for j in range(divisions+1))
    starts = nlargest(16, grid, key=problem.evaluate)
    results = []
    for point in starts:
        value = problem.evaluate(point)
        step = max(b-a, d-c)/divisions
        while step > 1e-10:
            neighbors = [tuple(x+step*v for x, v in zip(point, direction))
                        for direction in product((-1, 0, 1), repeat=2) if any(direction)]
            valid_points = [p for p in neighbors if problem.is_valid(p)]
            candidate = max(valid_points, key=problem.evaluate) if valid_points else point
            new_value = problem.evaluate(candidate)
            if new_value > value:
                point, value = candidate, new_value
            else:
                step /= 2
        results.append((value, point))
    value, point = max(results)
    return {"ponto": point, "valor": value, "aproximada": True,
            "metodo": "malha 201x201 + 16 refinamentos, passo final <= 1e-10"}


def main():
    references = {}
    for p in PROBLEMS:
        if p.approximate_reference:
            references[p.identifier] = estimate(p)
        else:
            references[p.identifier] = {"ponto": p.reference_point,
                                           "valor": p.reference_optimum,
                                           "aproximada": False}
    destination = Path("resultados/referencias.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(references, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(destination.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
