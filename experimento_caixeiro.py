"""Avaliação do Algoritmo Genético no Caixeiro-Viajante 3D (com e sem elitismo)."""

import argparse
import csv
import json
import os
import platform
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from algorithms.algoritmo_genetico_caixeiro import TSPGeneticAlgorithm
from caixeiro import DEFAULT_CSV_PATH, DEFAULT_POINTS_PER_REGION, TSPProblem

# Custo aceitável: Psi(x) <= (1 + TOLERANCE_FACTOR) * Psi_referencia,
# sendo Psi_referencia o custo de TSPProblem.reference_route() (vizinho + 2-opt).
TOLERANCE_FACTOR = 0.6
ELITISM_CONFIGS = (0, 1)  # sem e com elitismo
GENERATION_CLASS_WIDTH = 500
MODES = {
    "rapido": {"trials": 2, "population_size": 60, "max_generations": 200},
    "completo": {"trials": 15, "population_size": 200, "max_generations": 5000},
}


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


def modal_class(generations_list: list[int], width: int = GENERATION_CLASS_WIDTH) -> str:
    """Classe modal: os valores exatos de geração quase nunca se repetem."""
    if not generations_list:
        return ""
    modes, _ = generations_mode([(g - 1) // width for g in generations_list])
    return " e ".join(f"{k * width + 1}-{(k + 1) * width}" for k in modes)


def _run_trial(job):
    """Executa uma rodada (função de módulo para poder rodar em outro processo)."""
    problem, ga, trial, seed = job
    start = time.perf_counter()
    result = ga.run(problem, seed=seed)
    return trial, seed, result, time.perf_counter() - start


def run_experiment(
    destination: Path,
    *,
    csv_path: Path = DEFAULT_CSV_PATH,
    points_per_region: int = DEFAULT_POINTS_PER_REGION,
    trials: int = 15,
    population_size: int = 200,
    max_generations: int = 5000,
    tournament_size: int = 3,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.01,
    elitism_values: tuple[int, ...] = ELITISM_CONFIGS,
    tolerance_factor: float = TOLERANCE_FACTOR,
    base_seed: int = 20261206,
    workers: int | None = None,
) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    problem = TSPProblem.from_csv(csv_path, points_per_region=points_per_region, seed=base_seed)
    reference_route = problem.reference_route()
    reference_optimum = problem.route_cost(reference_route)
    tolerance = tolerance_factor * reference_optimum

    histories: dict[str, list[float]] = {}
    best_overall = None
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
        t_group = 0.0

        jobs = [(problem, ga, trial, base_seed + trial) for trial in range(trials)]
        # metade dos núcleos por padrão, para não travar a máquina
        with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) // 2)) as pool:
            outcomes = list(pool.map(_run_trial, jobs))

        for trial, seed, result, elapsed in outcomes:
            t_group += elapsed
            if trial == 0:
                histories[str(elite)] = [round(v, 3) for v in result.history]
            if best_overall is None or result.best_cost < best_overall[0]:
                best_overall = (result.best_cost, result.best_route, elite, seed)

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

        print(f"Ne={elite}: {len(success_gens)}/{trials} atingiram o alvo", flush=True)
        modes, mode_freq = generations_mode(success_gens)
        summary_rows.append(
            {
                "elitismo_ne": elite,
                "rodadas": trials,
                "atingiram_alvo": len(success_gens),
                "taxa_sucesso": round(len(success_gens) / trials, 4),
                "modas_geracoes_sucesso": json.dumps(modes),
                "frequencia_moda": mode_freq,
                "classe_modal_geracoes": modal_class(success_gens),
                "media_geracoes_sucesso": round(sum(success_gens) / len(success_gens), 2)
                if success_gens
                else "",
                "melhor_custo": round(min(group_costs), 4),
                "custo_medio": round(sum(group_costs) / len(group_costs), 4),
                "pior_custo": round(max(group_costs), 4),
                "tempo_medio_segundos": round(t_group / trials, 4),
            }
        )

    save_csv(destination / "rodadas.csv", trial_rows)
    save_csv(destination / "resumo_elitismo.csv", summary_rows)
    (destination / "convergencia.json").write_text(json.dumps(histories) + "\n", encoding="utf-8")
    cost, route, elite, seed = best_overall
    (destination / "melhor_rota.json").write_text(
        json.dumps(
            {
                "custo": cost,
                "elitismo_ne": elite,
                "semente": seed,
                "rota": list(route),
                "rota_referencia": list(reference_route),
                "custo_referencia": reference_optimum,
            }
        )
        + "\n",
        encoding="utf-8",
    )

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
            "otimo_referencia_2opt": round(reference_optimum, 4),
            "tolerancia_epsilon": round(tolerance, 4),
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
    parser.add_argument("mode", choices=tuple(MODES), default="rapido", nargs="?")
    parser.add_argument("--saida", dest="output", type=Path)
    parser.add_argument("--rodadas", dest="trials", type=int)
    parser.add_argument("--populacao", dest="pop_size", type=int)
    parser.add_argument("--max-geracoes", dest="max_gen", type=int)
    parser.add_argument("--tolerancia", dest="factor", type=float, default=TOLERANCE_FACTOR,
                        help="fracao acima da referencia 2-opt considerada aceitavel")
    parser.add_argument("--semente", dest="seed", type=int, default=20261206)
    args = parser.parse_args()

    defaults = MODES[args.mode]
    report = run_experiment(
        args.output or Path("resultados/caixeiro") / args.mode,
        trials=args.trials or defaults["trials"],
        population_size=args.pop_size or defaults["population_size"],
        max_generations=args.max_gen or defaults["max_generations"],
        tolerance_factor=args.factor,
        base_seed=args.seed,
    )
    print(json.dumps(report["resumo_elitismo"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
