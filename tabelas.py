"""Gera as tabelas LaTeX do relatório a partir dos resultados salvos."""

import csv
import json
from pathlib import Path

RESULTS = Path("resultados")
TABLES = Path("relatorio/tabelas")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def num(value, places=2):
    """Número com vírgula decimal e separador de milhar fino."""
    text = f"{float(value):,.{places}f}"
    return text.replace(",", "\x00").replace(".", "{,}").replace("\x00", r"\,")


def write(name, columns, header, lines):
    TABLES.mkdir(parents=True, exist_ok=True)
    body = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header + r" \\", r"\midrule",
            *lines, r"\bottomrule", r"\end{tabular}"]
    (TABLES / name).write_text("\n".join(body) + "\n", encoding="utf-8")


def modas():
    lines = []
    previous = None
    for r in read_csv(RESULTS / "completo/modas.csv"):
        if previous and r["problema"] != previous:
            lines.append(r"\addlinespace[2pt]")
        label = r["problema"] if r["problema"] != previous else ""
        previous = r["problema"]
        values = json.loads(r["modas"])
        frequency = int(r["frequencia"])
        if frequency == 1:
            mode = "amodal"
        else:
            mode = "; ".join(f"${num(v)}$" for v in values)
        best = r["minimo"] if r["problema"] in ("f1", "f3", "f4") else r["maximo"]
        lines.append(f"{label} & {r['algoritmo']} & {mode} & {frequency} & ${num(r['mediana'])}$ & "
                     f"${num(best)}$ & {r['sucessos']}" + r" \\")
    write("modas.tex", "llrrrrr", r"$f$ & Alg. & Moda & Freq. & Mediana & Melhor & Suc.", lines)


def parametros():
    rows = read_csv(RESULTS / "completo/parametros_menores.csv")

    def cell(value):
        return f"${num(value, 2)}$" if value else "---"

    lines = []
    for problem in ("f1", "f2", "f3", "f4", "f5", "f6"):
        group = {r["algoritmo"]: r for r in rows if r["problema"] == problem}
        lines.append(" & ".join((
            problem,
            cell(group["HC"]["menor_valor_que_encontra"]),
            cell(group["HC"]["menor_valor_testado_aprovado"]),
            cell(group["LRS"]["menor_valor_que_encontra"]),
            cell(group["LRS"]["menor_valor_testado_aprovado"]),
        )) + r" \\")
    write("parametros.tex", "lrrrr",
          r"$f$ & $\varepsilon_{\geq 1}$ & $\varepsilon_{90\%}$ & $\sigma_{\geq 1}$ & $\sigma_{90\%}$",
          lines)


def rainhas():
    cost = read_json(RESULTS / "rainhas/resumo.json")["custo_computacional"]
    rows = (
        ("Soluções distintas", num(cost["solucoes_distintas"], 0)),
        ("Execuções da têmpera", num(cost["execucoes_totais"], 0)),
        ("Execuções que atingiram $f=28$", num(cost["execucoes_com_sucesso"], 0)),
        ("Soluções repetidas", num(cost["solucoes_duplicadas"], 0)),
        ("Execuções sem solução", num(cost["execucoes_sem_solucao"], 0)),
        ("Iterações acumuladas", num(cost["iteracoes_acumuladas"], 0)),
        ("Avaliações de $f$", num(cost["avaliacoes_acumuladas"], 0)),
        ("Tempo total (s)", num(cost["tempo_total_segundos"], 2)),
    )
    write("rainhas.tex", "lr", r"Métrica & Valor",
          [f"{k} & ${v}$" + r" \\" for k, v in rows])


def caixeiro():
    lines = []
    for r in read_csv(RESULTS / "caixeiro/completo/resumo_elitismo.csv"):
        modal = r["classe_modal_geracoes"].replace("-", "--") or "---"
        mean = num(r["media_geracoes_sucesso"], 0) if r["media_geracoes_sucesso"] else "---"
        lines.append(
            f"{r['elitismo_ne']} & {r['atingiram_alvo']}/{r['rodadas']} & {modal} & ${mean}$ & "
            f"${num(r['melhor_custo'], 0)}$ & ${num(r['custo_medio'], 0)}$ & "
            f"${num(r['tempo_medio_segundos'], 1)}$" + r" \\")
    write("caixeiro.tex", "rrrrrrr",
          r"$N_e$ & Sucesso & Classe modal & $\bar{g}$ & Melhor & Médio & $t$ (s)", lines)


def comparacao():
    lines = []
    for r in read_csv(RESULTS / "comparacao/completo/resumo.csv"):
        name = r["metodo"].replace("aval.", "av.")
        if name.startswith("TS"):
            name = "TS " + num(r["avaliacoes"], 0).join(("$", "$")) + " av."
        memory = float(r["memoria_solucoes_bytes"]) / 1024
        lines.append(
            f"{name} & ${num(r['avaliacoes'], 0)}$ & ${num(r['media'], 3)}$ & "
            f"${num(r['desvio_padrao'], 3)}$ & ${num(r['mediana'], 3)}$ & "
            f"${num(r['melhor'], 3)}$ & ${num(r['tempo_medio_segundos'], 2)}$ & "
            f"${num(memory, 1)}$" + r" \\")
    write("comparacao.tex", "lrrrrrrr",
          r"Método & Avaliações & Média & Desvio & Mediana & Melhor & $t$ (s) & Mem. (KiB)", lines)


def main():
    for table in (modas, parametros, rainhas, caixeiro, comparacao):
        table()
        print("tabela:", table.__name__)


if __name__ == "__main__":
    main()
