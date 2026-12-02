"""Seção 2.3: GA não canônico (SBX + mutação gaussiana) x Têmpera Simulada, n = 50."""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from algorithms.algoritmo_genetico_continuo import AlgoritmoGeneticoContinuo
from algorithms.tempera_simulada_continua import TemperaSimuladaContinua
from problema_50d import LIMITE_INFERIOR, LIMITE_SUPERIOR, N_DIMENSOES, f

MODES = {
    "rapido": {"trials": 2, "populations": (20, 50), "generations": 100},
    "completo": {"trials": 10, "populations": (20, 50, 100, 200, 400), "generations": 1000},
}
# População considerada o melhor equilíbrio; a Têmpera usa o mesmo orçamento
# de avaliações das configurações indicadas aqui.
SA_BUDGET_POPULATIONS = (50, 100)
GA_PARAMETERS = {"torneio": 3, "pc": 0.9, "eta": 1.0, "pm": 0.01, "sigma": 1.0, "elite": 2}
SA_PARAMETERS = {"T_inicial": 100.0, "T_final": 1e-3, "sigma": 1.0, "epsilon": 1}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def memory_bytes(vectors):
    """Memória das soluções mantidas simultaneamente, em float64."""
    return vectors * N_DIMENSOES * 8


def run_group(label, algorithm, vectors, trials, base_seed):
    rows, histories = [], []
    for trial in range(trials):
        seed = base_seed + trial
        start = time.perf_counter()
        result = algorithm.run(f, N_DIMENSOES, LIMITE_INFERIOR, LIMITE_SUPERIOR, seed=seed)
        elapsed = time.perf_counter() - start
        assert np.all((result.x_opt >= LIMITE_INFERIOR) & (result.x_opt <= LIMITE_SUPERIOR))
        assert np.isclose(f(result.x_opt), result.f_opt)
        rows.append({"metodo": label, "rodada": trial, "semente": seed,
                     "valor_objetivo": result.f_opt, "iteracoes": result.iterations,
                     "avaliacoes": result.evaluations, "tempo_segundos": elapsed})
        histories.append(result.hist)
    values = np.array([r["valor_objetivo"] for r in rows])
    summary = {"metodo": label, "rodadas": trials, "avaliacoes": rows[0]["avaliacoes"],
               "media": values.mean(), "desvio_padrao": values.std(ddof=1),
               "mediana": np.median(values), "melhor": values.min(), "pior": values.max(),
               "tempo_medio_segundos": np.mean([r["tempo_segundos"] for r in rows]),
               "memoria_solucoes_bytes": memory_bytes(vectors)}
    return rows, summary, np.mean(histories, axis=0)


def run_experiment(destination, mode="completo", base_seed=20261206):
    config = MODES[mode]
    destination.mkdir(parents=True, exist_ok=True)
    rows, summaries, convergence = [], [], {}

    groups = []
    for population in config["populations"]:
        ga = AlgoritmoGeneticoContinuo(population, config["generations"], **GA_PARAMETERS)
        # pais + filhos em memória a cada geração
        groups.append((f"GA N={population}", ga, 2 * population, population))
    for population in SA_BUDGET_POPULATIONS:
        if population in config["populations"]:
            budget = population * (config["generations"] + 1)
            sa = TemperaSimuladaContinua(budget - 1, **SA_PARAMETERS)
            # estado atual, candidato e melhor
            groups.append((f"TS {budget} aval.", sa, 3, 1))

    for label, algorithm, vectors, step in groups:
        group_rows, summary, history = run_group(label, algorithm, vectors, config["trials"], base_seed)
        rows.extend(group_rows)
        summaries.append(summary)
        # abscissa em número de avaliações, reduzida a no máximo ~500 pontos
        stride = max(1, len(history) // 500)
        idx = np.append(np.arange(0, len(history) - 1, stride), len(history) - 1)
        evaluations = (idx + 1) * step if label.startswith("GA") else idx + 1
        convergence[label] = {"avaliacoes": evaluations.tolist(),
                              "melhor_medio": np.round(history[idx], 6).tolist()}
        print(f"{label:>18}: media={summary['media']:.4f} "
              f"tempo={summary['tempo_medio_segundos']:.3f}s", flush=True)

    save_csv(destination / "rodadas.csv", rows)
    save_csv(destination / "resumo.csv", summaries)
    (destination / "convergencia.json").write_text(json.dumps(convergence) + "\n", encoding="utf-8")
    metadata = {"modo": mode, "python": platform.python_version(), "numpy": np.__version__,
                "dimensoes": N_DIMENSOES, "dominio": [LIMITE_INFERIOR, LIMITE_SUPERIOR],
                "semente_base": base_seed, "formula_semente": "semente_base + rodada",
                "rodadas": config["trials"], "geracoes_ga": config["generations"],
                "parametros_ga": GA_PARAMETERS, "parametros_tempera": SA_PARAMETERS}
    (destination / "metadados.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(MODES), default="rapido", nargs="?")
    parser.add_argument("--saida", dest="output", type=Path)
    parser.add_argument("--semente", dest="seed", type=int, default=20261206)
    args = parser.parse_args()
    run_experiment(args.output or Path("resultados/comparacao") / args.mode, args.mode, args.seed)


if __name__ == "__main__":
    main()
