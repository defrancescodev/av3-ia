"""Execuções reproduzíveis, exportação e validação dos experimentos contínuos."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_EVEN
from math import isclose
from pathlib import Path
import platform
from statistics import median
from algorithms import HillClimbing, LocalRandomSearch, GlobalRandomSearch
from problemas import PROBLEMS

ALGORITHMS = {"HC": HillClimbing, "LRS": LocalRandomSearch, "GRS": GlobalRandomSearch}
EPSILONS = (0.05, 0.1, 0.2, 0.5, 1., 2.)
SIGMAS = (0.05, 0.1, 0.2, 0.5, 0.9)
MODE_DECIMAL_PLACES = 2  # mesma ordem da tolerância de sucesso
TOLERANCE = 0.01
REQUIRED_SUCCESS_RATE = 0.90


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group_value(value):
    rounded = Decimal(str(value)).quantize(Decimal(10)**-MODE_DECIMAL_PLACES, rounding=ROUND_HALF_EVEN)
    return str(abs(rounded) if rounded == 0 else rounded)


def is_success(problem, value):
 
    return abs(value-problem.reference_optimum) <= TOLERANCE


def run_trial(problem, name, trial, seed, parameters, patience):
    algorithm = ALGORITHMS[name](patience=patience, **parameters)
    result = algorithm.run(problem, seed=seed)
    assert problem.is_valid(result.best_point)
    assert result.objective_value == problem.evaluate(result.best_point)
    return {"problema": problem.identifier, "algoritmo": name, "rodada": trial,
            "semente": seed, "epsilon": parameters.get("epsilon", ""),
            "sigma": parameters.get("sigma", ""), "max_iteracoes": 1000,
            "paciencia": patience if patience is not None else "",
            "x1": result.best_point[0], "x2": result.best_point[1],
            "valor_objetivo": result.objective_value, "iteracoes": result.iterations,
            "avaliacoes": result.evaluations, "motivo_parada": result.stop_reason,
            "otimo_referencia": problem.reference_optimum,
            "referencia_aproximada": problem.approximate_reference,
            "erro_absoluto": abs(result.objective_value-problem.reference_optimum),
            "tolerancia": TOLERANCE, "sucesso": is_success(problem, result.objective_value)}


def trial_seed(base, problem_index, trial):
  
    return base + problem_index*10000 + trial


def mode_table(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problema"], row["algoritmo"]].append(row)
    table = []
    for (problem, algorithm), group in groups.items():
        frequencies = Counter(group_value(r["valor_objetivo"]) for r in group)
        frequency = max(frequencies.values())
        modes = sorted((v for v, n in frequencies.items() if n == frequency), key=Decimal)
        values = [r["valor_objetivo"] for r in group]
        table.append({"problema": problem, "algoritmo": algorithm,
                       "modas": json.dumps(modes), "frequencia": frequency,
                       "quantidade_modas": len(modes), "rodadas": len(group),
                       "sucessos": sum(r["sucesso"] for r in group), "casas_decimais": MODE_DECIMAL_PLACES,
                       "mediana": median(values), "minimo": min(values), "maximo": max(values)})
    return table


def analyze_parameters(base, patience):
    individual_results, summary, smallest_parameters = [], [], []
    for index, problem in enumerate(PROBLEMS):
        for name, parameter, values in (("HC", "epsilon", EPSILONS), ("LRS", "sigma", SIGMAS)):
            approved, found = [], []
            for value in values:
                group = [run_trial(problem, name, r, trial_seed(base, index, r),
                               {parameter: value}, patience) for r in range(100)]
                individual_results.extend(group)
                successes = sum(r["sucesso"] for r in group)
                passed = successes/len(group) >= REQUIRED_SUCCESS_RATE
                if passed:
                    approved.append(value)
                if successes:
                    found.append(value)
                summary.append({"problema": problem.identifier, "algoritmo": name,
                               "parametro": parameter, "valor": value, "rodadas": len(group),
                               "sucessos": successes, "taxa_sucesso": successes/len(group),
                               "criterio_satisfeito": passed, "tolerancia": TOLERANCE,
                               "taxa_exigida": REQUIRED_SUCCESS_RATE})
            smallest_parameters.append({"problema": problem.identifier, "algoritmo": name,
                            "parametro": parameter, "menor_valor_que_encontra": min(found) if found else "",
                            "menor_valor_testado_aprovado": min(approved) if approved else "",
                            "criterio": ">=90 de 100 com erro absoluto <=0.01"})
    return individual_results, summary, smallest_parameters


def validate_file(path, expected, reproduce=False):
    problems = {p.identifier: p for p in PROBLEMS}
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == expected, (path, len(rows), expected)
    keys = set()
    groups = defaultdict(set)
    for r in rows:
        p = problems[r["problema"]]
        point = (float(r["x1"]), float(r["x2"]))
        value = float(r["valor_objetivo"])
        assert p.is_valid(point) and isclose(p.evaluate(point), value, rel_tol=1e-13, abs_tol=1e-13)
        assert 1 <= int(r["iteracoes"]) <= 1000
        evaluations, iterations = int(r["avaliacoes"]), int(r["iteracoes"])
        assert 1 <= evaluations <= 1 + (16 if r["algoritmo"] == "HC" else 1)*iterations
        if r["algoritmo"] == "GRS":
            assert evaluations == iterations+1
        assert r["motivo_parada"] in ("max_iteracoes", "sem_melhora")
        assert (r["sucesso"] == "True") == is_success(p, value)
        key = (r["problema"], r["algoritmo"], r["epsilon"], r["sigma"], r["rodada"])
        assert key not in keys
        keys.add(key)
        group = (r["problema"], r["algoritmo"],
                 float(r["epsilon"]) if r["epsilon"] else None,
                 float(r["sigma"]) if r["sigma"] else None)
        groups[group].add(int(r["rodada"]))
        if reproduce:
            parameters = {k: float(r[k]) for k in ("epsilon", "sigma") if r[k]}
            patience = int(r["paciencia"]) if r["paciencia"] else None
            other = run_trial(p, r["algoritmo"], int(r["rodada"]), int(r["semente"]), parameters, patience)
            for field in ("x1", "x2", "valor_objetivo", "iteracoes", "avaliacoes", "motivo_parada"):
                assert str(other[field]) == r[field], (key, field)
    if expected == 6600:
        expected_values = {(p.identifier, "HC", e, None) for p in PROBLEMS for e in EPSILONS}
        expected_values |= {(p.identifier, "LRS", None, s) for p in PROBLEMS for s in SIGMAS}
    else:
        expected_values = {(p.identifier, name, 0.1 if name == "HC" else None,
                      0.5 if name == "LRS" else None)
                     for p in (PROBLEMS[:1] if expected == 3 else PROBLEMS) for name in ALGORITHMS}
    assert set(groups) == expected_values
    assert all(trials == set(range(1 if expected == 3 else 100)) for trials in groups.values())
    return {"arquivo": str(path), "linhas": len(rows), "pontos_e_objetivos_validos": True,
            "contadores_e_chaves_validos": True, "combinacoes_completas": True,
            "reproducao_integral": reproduce}


def run(mode, destination, base=20261206, patience=100):
    destination.mkdir(parents=True, exist_ok=True)
    quick = mode == "rapido"
    rows = []
    for index, problem in enumerate(PROBLEMS[:1] if quick else PROBLEMS):
        for name in ALGORITHMS:
            parameters = {"epsilon": 0.1} if name == "HC" else {"sigma": 0.5} if name == "LRS" else {}
            rows.extend(run_trial(problem, name, r, trial_seed(base, index, r), parameters, patience)
                          for r in range(1 if quick else 100))
    save_csv(destination/"rodadas.csv", rows)
    save_csv(destination/"modas.csv", mode_table(rows))
    checks = [validate_file(destination/"rodadas.csv", 3 if quick else 1800, reproduce=quick)]
    if not quick:
        individual_results, summary, smallest_parameters = analyze_parameters(base, patience)
        save_csv(destination/"parametros_rodadas.csv", individual_results)
        save_csv(destination/"parametros_resumo.csv", summary)
        save_csv(destination/"parametros_menores.csv", smallest_parameters)
        checks.append(validate_file(destination/"parametros_rodadas.csv", 6600))
    metadata = {"modo": mode, "python": platform.python_version(), "semente_base": base, "formula_semente": "base + indice_funcao*10000 + rodada (indices desde 0)",
                "max_iteracoes": 1000, "paciencia": patience, "epsilon_padrao": 0.1, "sigma_padrao": 0.5,
                "epsilons": EPSILONS, "sigmas": SIGMAS, "casas_moda": MODE_DECIMAL_PLACES,
                "arredondamento": "Decimal(str(valor)), ROUND_HALF_EVEN; todas as modas empatadas",
                "tolerancia_absoluta": TOLERANCE, "taxa_sucesso_exigida": REQUIRED_SUCCESS_RATE,
                "verificacoes": checks}
    (destination/"metadados.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rapido", "completo"))
    parser.add_argument("--saida", dest="output", type=Path)
    parser.add_argument("--semente", dest="seed", type=int, default=20261206)
    parser.add_argument("--paciencia", dest="patience", type=int, default=100, help="0 desativa a parada antecipada")
    parser.add_argument("--verificar", dest="verify", action="store_true", help="Confere CSVs existentes e reproduz todas as rodadas")
    args = parser.parse_args()
    if args.patience < 0:
        parser.error("paciencia deve ser >=0")
    destination = args.output or Path("resultados")/args.mode
    if args.verify:
        checks = [validate_file(destination/"rodadas.csv", 3 if args.mode == "rapido" else 1800, True)]
        if args.mode == "completo":
            checks.append(validate_file(destination/"parametros_rodadas.csv", 6600, True))
        (destination/"verificacao.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(checks, ensure_ascii=False, indent=2))
    else:
        run(args.mode, destination, args.seed, args.patience or None)


if __name__ == "__main__":
    main()
