"""Coleta das 92 soluções distintas das 8 rainhas e medição de custo computacional."""

import argparse
import csv
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from algorithms.tempera_simulada import SimulatedAnnealing
from rainhas import Board, EightQueensProblem, count_attacking_pairs, is_solution

TARGET_SOLUTIONS = 92


@dataclass(frozen=True)
class CollectionSummary:
    solutions: dict[Board, dict]
    total_runs: int
    successful_runs: int
    duplicate_solutions: int
    failed_runs: int
    total_iterations: int
    total_evaluations: int
    elapsed_seconds: float
    target_reached: bool


def collect_distinct_solutions(
    *,
    target: int = TARGET_SOLUTIONS,
    base_seed: int = 20261206,
    initial_temperature: float = 5.0,
    cooling_rate: float = 0.99,
    max_iterations: int = 2000,
    max_runs: int = 10000,
) -> CollectionSummary:
    """Reexecuta a Têmpera Simulada até reunir `target` configurações válidas distintas."""
    if type(target) is not int or not (1 <= target <= TARGET_SOLUTIONS):
        raise ValueError(f"target deve ser inteiro entre 1 e {TARGET_SOLUTIONS}")
    if type(max_runs) is not int or max_runs < 1:
        raise ValueError("max_runs deve ser inteiro positivo")

    problem = EightQueensProblem()
    solver = SimulatedAnnealing(
        initial_temperature=initial_temperature,
        cooling_rate=cooling_rate,
        max_iterations=max_iterations,
    )

    found: dict[Board, dict] = {}
    runs = 0
    successful_runs = 0
    duplicate_solutions = 0
    total_iterations = 0
    total_evaluations = 0

    start_time = time.perf_counter()
    while len(found) < target and runs < max_runs:
        seed = base_seed + runs
        result = solver.run(problem, seed=seed)
        runs += 1
        total_iterations += result.iterations
        total_evaluations += result.evaluations

        if result.is_solution:
            if not problem.is_solution(result.best_board):
                raise RuntimeError("Falha de validação: solução com ataques detectada")
            successful_runs += 1
            if result.best_board in found:
                duplicate_solutions += 1
            else:
                found[result.best_board] = {
                    "indice_descoberta": len(found) + 1,
                    "execucao_descoberta": runs,
                    "semente": seed,
                    "iteracoes_rodada": result.iterations,
                    "avaliacoes_rodada": result.evaluations,
                }
    elapsed = time.perf_counter() - start_time

    return CollectionSummary(
        solutions=found,
        total_runs=runs,
        successful_runs=successful_runs,
        duplicate_solutions=duplicate_solutions,
        failed_runs=runs - successful_runs,
        total_iterations=total_iterations,
        total_evaluations=total_evaluations,
        elapsed_seconds=elapsed,
        target_reached=len(found) == target,
    )


def save_solutions_csv(path: Path, solutions: dict[Board, dict]) -> None:
    rows = []
    for board in sorted(solutions):
        meta = solutions[board]
        rows.append(
            {
                "configuracao": " ".join(str(r) for r in board),
                "c1": board[0],
                "c2": board[1],
                "c3": board[2],
                "c4": board[3],
                "c5": board[4],
                "c6": board[5],
                "c7": board[6],
                "c8": board[7],
                "pares_atacantes": count_attacking_pairs(board),
                "valor_objetivo": float(28 - count_attacking_pairs(board)),
                **meta,
            }
        )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_solutions_csv(path: Path, expected: int = TARGET_SOLUTIONS) -> dict:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    boards = [tuple(int(row[f"c{i}"]) for i in range(1, 9)) for row in rows]
    unique_boards = set(boards)
    assert len(rows) == expected, (len(rows), expected)
    assert len(unique_boards) == expected, (len(unique_boards), expected)
    assert all(is_solution(board) for board in unique_boards)
    return {
        "arquivo": str(path),
        "total_linhas": len(rows),
        "solucoes_distintas": len(unique_boards),
        "todas_livres_de_ataques": True,
    }


def run_experiment(
    destination: Path,
    *,
    base_seed: int = 20261206,
    initial_temperature: float = 5.0,
    cooling_rate: float = 0.99,
    max_iterations: int = 2000,
    max_runs: int = 10000,
) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    summary = collect_distinct_solutions(
        target=TARGET_SOLUTIONS,
        base_seed=base_seed,
        initial_temperature=initial_temperature,
        cooling_rate=cooling_rate,
        max_iterations=max_iterations,
        max_runs=max_runs,
    )
    if not summary.target_reached:
        raise RuntimeError(
            f"Apenas {len(summary.solutions)}/{TARGET_SOLUTIONS} soluções encontradas em {summary.total_runs} execuções"
        )

    csv_path = destination / "solucoes_92.csv"
    save_solutions_csv(csv_path, summary.solutions)
    check = validate_solutions_csv(csv_path, TARGET_SOLUTIONS)

    report = {
        "python": platform.python_version(),
        "semente_base": base_seed,
        "formula_semente": "semente_base + indice_execucao (a partir de 0)",
        "parametros": {
            "temperatura_inicial": initial_temperature,
            "taxa_resfriamento": cooling_rate,
            "max_iteracoes": max_iterations,
            "max_execucoes": max_runs,
        },
        "custo_computacional": {
            "solucoes_distintas": len(summary.solutions),
            "execucoes_totais": summary.total_runs,
            "execucoes_com_sucesso": summary.successful_runs,
            "solucoes_duplicadas": summary.duplicate_solutions,
            "execucoes_sem_solucao": summary.failed_runs,
            "taxa_sucesso": round(summary.successful_runs / summary.total_runs, 6),
            "iteracoes_acumuladas": summary.total_iterations,
            "avaliacoes_acumuladas": summary.total_evaluations,
            "tempo_total_segundos": round(summary.elapsed_seconds, 4),
            "media_iteracoes_por_execucao": round(
                summary.total_iterations / summary.total_runs, 2
            ),
        },
        "verificacao": check,
    }
    (destination / "resumo.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", dest="output", type=Path, default=Path("resultados/rainhas"))
    parser.add_argument("--semente", dest="seed", type=int, default=20261206)
    parser.add_argument("--temp-inicial", dest="t0", type=float, default=5.0)
    parser.add_argument("--resfriamento", dest="alpha", type=float, default=0.99)
    parser.add_argument("--max-iteracoes", dest="max_iter", type=int, default=2000)
    parser.add_argument("--verificar", dest="verify", action="store_true")
    args = parser.parse_args()

    if args.verify:
        check = validate_solutions_csv(args.output / "solucoes_92.csv", TARGET_SOLUTIONS)
        print(json.dumps(check, ensure_ascii=False, indent=2))
    else:
        report = run_experiment(
            args.output,
            base_seed=args.seed,
            initial_temperature=args.t0,
            cooling_rate=args.alpha,
            max_iterations=args.max_iter,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()