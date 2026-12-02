"""Ponto de entrada único do trabalho AV3.

    python main.py              testes, todos os experimentos completos e figuras
    python main.py --rapido     testes e versão curta dos experimentos
    python main.py --verificar  testes e conferência dos resultados salvos
    python main.py --graficos   somente as figuras e tabelas do relatório
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(*args):
    print("\n>>> python", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rapido", action="store_true")
    group.add_argument("--verificar", action="store_true")
    group.add_argument("--graficos", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)

    if args.graficos:
        run("graficos.py")
        run("tabelas.py")
        return

    run("-m", "unittest", "discover", "-s", "tests")
    if args.verificar:
        run("experimento.py", "completo", "--verificar")
        run("experimento_rainhas.py", "--verificar")
        return

    mode = "rapido" if args.rapido else "completo"
    run("referencias.py")
    run("experimento.py", mode)
    # a coleta das 92 soluções é curta e não tem modo reduzido
    run("experimento_rainhas.py")
    run("experimento_caixeiro.py", mode)
    run("experimento_comparacao.py", mode)
    if not args.rapido:
        run("graficos.py")
        run("tabelas.py")


if __name__ == "__main__":
    main()
