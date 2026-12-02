"""Gera as figuras do relatório a partir de resultados/*/completo."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms.tempera_simulada import SimulatedAnnealing
from caixeiro import TSPProblem
from problemas import PROBLEMS

RESULTS = Path("resultados")
FIGURES = Path("relatorio/figuras")
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
STYLES = ("-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)))
MARKERS = ("o", "s", "^", "D", "v", "P")

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.4, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)


def superficies():
    """Superfície de cada função com a melhor solução de cada algoritmo."""
    rows = read_csv(RESULTS / "completo/rodadas.csv")
    fig = plt.figure(figsize=(7.2, 5.0))
    for k, problem in enumerate(PROBLEMS):
        (a, b), (c, d) = problem.bounds
        X, Y = np.meshgrid(np.linspace(a, b, 160), np.linspace(c, d, 160))
        Z = np.vectorize(lambda x, y: problem.objective((x, y)))(X, Y)
        ax = fig.add_subplot(2, 3, k + 1, projection="3d", computed_zorder=False)
        ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.7, linewidth=0, rcount=80, ccount=80)
        best_of = min if problem.direction == "min" else max
        for name, color, marker in zip(("HC", "LRS", "GRS"), ("#ec4647", "#f47230", "#191919"),
                                       MARKERS):
            best = best_of((r for r in rows if r["problema"] == problem.identifier
                            and r["algoritmo"] == name), key=lambda r: float(r["valor_objetivo"]))
            ax.scatter(float(best["x1"]), float(best["x2"]), float(best["valor_objetivo"]),
                       color=color, marker=marker, s=26, edgecolor="white", label=name)
        sense = "mínimo" if problem.direction == "min" else "máximo"
        ax.set_title(f"{problem.identifier}: {problem.name} ({sense})", pad=0)
        ax.set_xlabel("$x_1$", labelpad=-8)
        ax.set_ylabel("$x_2$", labelpad=-8)
        ax.tick_params(labelsize=5, pad=-3)
        ax.view_init(elev=28, azim=-60)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0, right=0.97, bottom=0.06, top=0.97, wspace=0.05, hspace=0.12)
    save(fig, "superficies.png")


def parametros():
    """Taxa de sucesso das 100 rodadas em função de epsilon (HC) e sigma (LRS)."""
    rows = read_csv(RESULTS / "completo/parametros_resumo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, algorithm, label in zip(axes, ("HC", "LRS"), (r"$\varepsilon$", r"$\sigma$")):
        for k, problem in enumerate(PROBLEMS):
            group = [r for r in rows if r["problema"] == problem.identifier
                     and r["algoritmo"] == algorithm]
            ax.plot([float(r["valor"]) for r in group],
                    [100 * float(r["taxa_sucesso"]) for r in group],
                    color=COLORS[k], linestyle=STYLES[k], marker=MARKERS[k], markersize=3.5,
                    label=problem.identifier)
        ticks = [float(r["valor"]) for r in group]
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel(label)
        ax.set_title(algorithm)
    axes[0].set_ylabel("Rodadas com sucesso (%)")
    axes[1].legend(ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "parametros.pdf")


def rainhas():
    solutions = read_csv(RESULTS / "rainhas/solucoes_92.csv")
    summary = read_json(RESULTS / "rainhas/resumo.json")
    first = min(solutions, key=lambda r: int(r["indice_descoberta"]))
    board = [int(first[f"c{i}"]) for i in range(1, 9)]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax = axes[0]
    squares = (np.indices((8, 8)).sum(axis=0) + 1) % 2
    ax.imshow(squares, cmap="Greys", vmin=0, vmax=3, origin="lower", extent=(0.5, 8.5, 0.5, 8.5))
    for column, row in enumerate(board, start=1):
        ax.text(column, row, "♛", ha="center", va="center", fontsize=14,
                family="DejaVu Sans")
    ax.set_xticks(range(1, 9))
    ax.set_yticks(range(1, 9))
    ax.grid(False)
    ax.set_title("x = [" + " ".join(map(str, board)) + "]")

    # primeira execução registrada desse tabuleiro
    parameters = summary["parametros"]
    solver = SimulatedAnnealing(parameters["temperatura_inicial"], parameters["taxa_resfriamento"],
                                max_iterations=parameters["max_iteracoes"])
    result = solver.run(seed=int(first["semente"]))
    axes[1].plot(result.history, color=COLORS[0], linewidth=0.8)
    axes[1].axhline(28, color="#666666", linestyle=":", linewidth=1)
    axes[1].set_xlabel("Iteração")
    axes[1].set_ylabel("f(x) = 28 - h(x)")
    axes[1].set_title("Uma execução da têmpera")

    found = sorted(int(r["execucao_descoberta"]) for r in solutions)
    axes[2].step(found, range(1, len(found) + 1), where="post", color=COLORS[0])
    axes[2].set_xlabel("Execuções realizadas")
    axes[2].set_ylabel("Soluções distintas")
    axes[2].set_title("Coleta das 92 soluções")
    fig.tight_layout()
    save(fig, "rainhas.pdf")


def todas_solucoes():
    """Os 92 tabuleiros encontrados, na ordem de descoberta."""
    solutions = sorted(read_csv(RESULTS / "rainhas/solucoes_92.csv"),
                       key=lambda r: int(r["indice_descoberta"]))
    squares = (np.indices((8, 8)).sum(axis=0) + 1) % 2
    fig, axes = plt.subplots(8, 12, figsize=(7.2, 5.2))
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, solutions):
        ax.imshow(squares, cmap="Greys", vmin=0, vmax=3, origin="lower",
                  extent=(0.5, 8.5, 0.5, 8.5))
        ax.scatter(range(1, 9), [int(row[f"c{i}"]) for i in range(1, 9)], s=6,
                   color=COLORS[0])
        ax.set_title(row["indice_descoberta"], fontsize=5, pad=1)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.97, wspace=0.12, hspace=0.25)
    save(fig, "solucoes92.pdf")


def desenha_rota(ax, cidades, regioes, x, titulo):
    """Mesma convenção de busca_discreta_SA.py: 1º trecho verde, último vermelho."""
    for k in range(1, 5):
        P = cidades[regioes == k]
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], color=COLORS[k - 1], marker=MARKERS[k - 1], s=8,
                   label=f"Região {k}")
    ax.scatter(*cidades[0], color="#191919", marker="*", s=70, label="Origem")
    for i in range(len(x)):
        p1 = cidades[x[i]]
        p2 = cidades[x[(i + 1) % len(x)]]
        cor = "g" if i == 0 else "r" if i == len(x) - 1 else "k"
        largura = 1.6 if i in (0, len(x) - 1) else 0.45
        ax.plot(*zip(p1, p2), color=cor, linewidth=largura)
    ax.set_title(titulo)
    ax.tick_params(labelsize=5, pad=-2)
    ax.view_init(elev=22, azim=-55)


def caixeiro():
    folder = RESULTS / "caixeiro/completo"
    best = read_json(folder / "melhor_rota.json")
    metadata = read_json(folder / "metadados.json")
    problem = TSPProblem.from_csv(points_per_region=metadata["pontos_por_regiao"],
                                  seed=metadata["semente_base"])
    cidades = np.array([problem.origin.coords] + [p.coords for p in problem.points])
    regioes = np.array([0] + [p.region for p in problem.points])

    fig = plt.figure(figsize=(7.2, 3.4))
    for k, (key, title) in enumerate((
        ("rota", f"Melhor rota do GA: {best['custo']:.1f}"),
        ("rota_referencia", f"Referência (vizinho + 2-opt): {best['custo_referencia']:.1f}"),
    )):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        desenha_rota(ax, cidades, regioes, [0] + [g + 1 for g in best[key]], title)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(left=0, right=0.97, bottom=0.08, top=0.94, wspace=0.05)
    save(fig, "rota.pdf")

    histories = read_json(folder / "convergencia.json")
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for k, (elite, history) in enumerate(histories.items()):
        ax.plot(history, color=COLORS[k], linestyle=STYLES[k], label=f"$N_e$ = {elite}")
    ax.axhline(metadata["parametros"]["custo_aceitavel"], color="#666666", linewidth=0.8,
               linestyle=":", label="Aceitável")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.ScalarFormatter())
    ax.tick_params(axis="y", which="both", labelsize=6)
    ax.set_xlabel("Geração")
    ax.set_ylabel("Melhor custo (rodada 0)")
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "elitismo.pdf")


def comparacao():
    folder = RESULTS / "comparacao/completo"
    convergence = read_json(folder / "convergencia.json")
    summary = read_csv(folder / "resumo.csv")

    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    for k, (label, data) in enumerate(convergence.items()):
        color = COLORS[k % len(COLORS)] if label.startswith("GA") else "#191919"
        ax.plot(data["avaliacoes"], data["melhor_medio"], color=color,
                linestyle=STYLES[k % len(STYLES)], label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Avaliações da função")
    ax.set_ylabel("Melhor valor (média das rodadas)")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "comparacao.pdf")

    ga = [r for r in summary if r["metodo"].startswith("GA")]
    N = [int(r["metodo"].split("=")[1]) for r in ga]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.9), sharex=True)
    for ax, key, label, color in zip(axes, ("mediana", "tempo_medio_segundos"),
                                     ("f(x) mediano", "Tempo médio (s)"), (COLORS[0], COLORS[1])):
        ax.plot(N, [float(r[key]) for r in ga], color=color, marker="o", markersize=4)
        ax.set_ylabel(label)
    axes[0].set_yscale("log")
    axes[1].set_xscale("log")
    axes[1].set_xticks(N, [str(n) for n in N])
    axes[1].minorticks_off()
    axes[1].set_xlabel("Tamanho da população N")
    fig.tight_layout()
    save(fig, "populacao.pdf")


def main():
    for figure in (superficies, parametros, rainhas, todas_solucoes, caixeiro, comparacao):
        figure()
        print("figura:", figure.__name__)


if __name__ == "__main__":
    main()
