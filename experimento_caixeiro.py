"""Avaliação do Algoritmo Genético no Caixeiro-Viajante 3D (com e sem elitismo)."""

import argparse
import csv
import json
import platform
import time
from collections import Counter
from pathlib import Path

from algorithms.algoritmo_genetico_caixeiro import TSPGeneticAlgorithm
from caixeiro import DEFAULT_CSV_PATH, DEFAULT_POINTS_PER_REGION, TSPProblem

# Referência independente (2-opt nos 160 pontos de CaixeiroGruposGA.csv)
REFERENCE_OPTIMUM = 1715.74
DEFAULT_TOLERANCE = 4284.26  # limiar aceitável padrão = 6000.0
ELITISM_CONFIGS = (0, 1, 2, 5, 10)


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generations_mode(generations_list: list[int]) -> tuple[list[int], int]:
    """Retorna (lista de modas ordenadas, frequência máxima) ou ([], 0) se vazio."""
    if not generations_list:
        return [], 0
    counts = Counter(generations_list)
    max_freq = max(counts.values())
    modes = sorted(gen for gen, freq in counts.items() if freq == max_freq)
    return modes, max_freq


def run_experiment(
    destination: Path,
    *,
    csv_path: Path = DEFAULT_CSV_PATH,
    points_per_region: int = DEFAULT_POINTS_PER_REGION,
    trials: int = 10,
    population_size: int = 60,
    max_generations: int = 500,
    tournament_size: int = 3,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.01,
    elitism_values: tuple[int, ...] = ELITISM_CONFIGS,
    reference_optimum: float = REFERENCE_OPTIMUM,
    tolerance: float = DEFAULT_TOLERANCE,
    base_seed: int = 20261206,
) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    problem = TSPProblem.from_csv(csv_path, points_per_region=points_per_region, seed=base_seed)

    trial_rows: list[dict] = []
    summary_rows: list[dict] = []

    for elite in elitism_values:
        ga = TSPGeneticAlgorithm(
            population_size=population_size,
            max_generations=max_generations,
            tournament_size=tournament_size,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            elitism_count=elite,
            reference_optimum=reference_optimum,
            tolerance=tolerance,
        )

        group_costs: list[float] = []
        success_gens: list[int] = []
        t_group = time.perf_counter()

        for trial in range(trials):
            seed = base_seed + trial
            t0 = time.perf_counter()
            result = ga.run(problem, seed=seed)
            elapsed = time.perf_counter() - t0

            assert problem.is_valid_route(result.best_route)
            group_costs.append(result.best_cost)
            if result.target_reached:
                success_gens.append(result.generations)

            trial_rows.append(
                {
                    "elitismo_ne": elite,
                    "rodada": trial,
                    "semente": seed,
                    "populacao": population_size,
                    "max_geracoes": max_generations,
                    "custo_inicial": round(result.initial_best_cost, 6),
                    "melhor_custo": round(result.best_cost, 6),
                    "geracoes": result.generations,
                    "avaliacoes": result.evaluations,
                    "custo_aceitavel": round(ga.acceptable_cost, 6),
                    "atingiu_alvo": result.target_reached,
                    "motivo_parada": result.stop_reason,
                    "tempo_segundos": round(elapsed, 4),
                }
            )

        group_elapsed = time.perf_counter() - t_group
        modes, mode_freq = generations_mode(success_gens)
        summary_rows.append(
            {
                "elitismo_ne": elite,
                "rodadas": trials,
                "atingiram_alvo": len(success_gens),
                "taxa_sucesso": round(len(success_gens) / trials, 4),
                "modas_geracoes_sucesso": json.dumps(modes),
                "frequencia_moda": mode_freq,
                "media_geracoes_sucesso": round(sum(success_gens) / len(success_gens), 2)
                if success_gens
                else "",
                "melhor_custo": round(min(group_costs), 4),
                "custo_medio": round(sum(group_costs) / len(group_costs), 4),
                "pior_custo": round(max(group_costs), 4),
                "tempo_total_segundos": round(group_elapsed, 4),
            }
        )

    save_csv(destination / "rodadas.csv", trial_rows)
    save_csv(destination / "resumo_elitismo.csv", summary_rows)

    metadata = {
        "python": platform.python_version(),
        "csv_origem": str(csv_path),
        "pontos_por_regiao": points_per_region,
        "total_pontos_visita": problem.num_points,
        "semente_base": base_seed,
        "formula_semente": "semente_base + rodada (comparacao pareada entre niveis de elitismo)",
        "parametros": {
            "rodadas_por_config": trials,
            "populacao": population_size,
            "max_geracoes": max_generations,
            "torneio": tournament_size,
            "taxa_recombinacao": crossover_rate,
            "taxa_mutacao": mutation_rate,
            "valores_elitismo": list(elitism_values),
            "otimo_referencia_2opt": reference_optimum,
            "tolerancia_epsilon": tolerance,
            "custo_aceitavel": round(reference_optimum + tolerance, 4),
        },
        "resumo_elitismo": summary_rows,
    }
    (destination / "metadados.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rapido", "completo"), default="rapido", nargs="?")
    parser.add_argument("--saida", dest="output", type=Path)
    parser.add_argument("--rodadas", dest="trials", type=int)
    parser.add_argument("--populacao", dest="pop_size", type=int, default=60)
    parser.add_argument("--max-geracoes", dest="max_gen", type=int, default=500)
    parser.add_argument("--alvo", dest="target_cost", type=float, default=6000.0)
    parser.add_argument("--semente", dest="seed", type=int, default=20261206)
    args = parser.parse_args()

    trials = args.trials or (3 if args.mode == "rapido" else 15)
    destination = args.output or Path("resultados/caixeiro") / args.mode
    tolerance = max(0.0, args.target_cost - REFERENCE_OPTIMUM)

    report = run_experiment(
        destination,
        trials=trials,
        population_size=args.pop_size,
        max_generations=args.max_gen,
        tolerance=tolerance,
        base_seed=args.seed,
    )
    print(json.dumps(report["resumo_elitismo"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()