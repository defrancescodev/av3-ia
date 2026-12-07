# Fontes editáveis do relatório

Recuperados do commit `13cc98e` e revisados em 07/12/2026. Esta pasta de trabalho
é separada do código e das saídas experimentais. O PDF destinado à entrega está
em `../../relatorio/relatorio.pdf`.

## Compilação

Na pasta deste arquivo, execute:

```powershell
tectonic --keep-logs relatorio_revisado.tex
```

O compilador pode baixar pacotes LaTeX na primeira execução. Também é possível
enviar esta pasta, com `figuras/` e `tabelas/`, ao Overleaf e selecionar
`relatorio_revisado.tex` como documento principal.

## Origem das tabelas e figuras

As figuras foram recuperadas do histórico. Os resultados correspondentes não
mudaram entre `13cc98e` e a versão auditada `4e66667`.
As cinco tabelas foram regeneradas dos CSVs atuais com as funções de `tabelas.py`,
direcionando a saída para esta pasta. Seus números foram comparados com as
tabelas históricas e permaneceram iguais. A coluna de memória recebeu um novo
rótulo, delimitando-a aos vetores de solução; os valores não foram alterados.

Nenhum experimento foi executado para produzir esta revisão. A comparação de
elitismo continua restrita a Ne=0 e Ne=1, com 15 rodadas por configuração.

A cópia anterior do PDF foi preservada fora do projeto em:
`C:/Users/Memel/AppData/Local/Temp/av3-relatorio-backup-20261207/relatorio_anterior.pdf`.
