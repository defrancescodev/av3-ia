"""Modelagem do problema das 8 rainhas (seção 2.1 do enunciado)."""

from dataclasses import dataclass

Board = tuple[int, ...]

BOARD_SIZE = 8
MAX_PAIRS = BOARD_SIZE * (BOARD_SIZE - 1) // 2  # 28 pares possíveis


def is_valid_board(board: Board) -> bool:
    """Verifica se o tabuleiro tem 8 colunas com linhas inteiras entre 1 e 8."""
    return (
        len(board) == BOARD_SIZE
        and all(type(row) is int and 1 <= row <= BOARD_SIZE for row in board)
    )


def validate_board(board: Board) -> None:
    if not is_valid_board(board):
        raise ValueError("Tabuleiro deve conter 8 inteiros entre 1 e 8")


def count_attacking_pairs(board: Board) -> int:
    """Conta quantos pares de rainhas se atacam (mesma linha ou diagonal)."""
    validate_board(board)
    attacks = 0
    for c1 in range(BOARD_SIZE):
        r1 = board[c1]
        for c2 in range(c1 + 1, BOARD_SIZE):
            r2 = board[c2]
            if r1 == r2 or abs(r1 - r2) == (c2 - c1):
                attacks += 1
    return attacks


def evaluate_board(board: Board) -> float:
    """Função de aptidão f(x) = 28 - h(x) (problema de maximização)."""
    return float(MAX_PAIRS - count_attacking_pairs(board))


def is_solution(board: Board) -> bool:
    """Retorna True se o tabuleiro é válido e não possui pares atacantes."""
    return is_valid_board(board) and count_attacking_pairs(board) == 0


@dataclass(frozen=True)
class EightQueensProblem:
    size: int = BOARD_SIZE
    direction: str = "max"
    optimal_value: float = float(MAX_PAIRS)

    def is_valid(self, board: Board) -> bool:
        return is_valid_board(board)

    def attacking_pairs(self, board: Board) -> int:
        return count_attacking_pairs(board)

    def evaluate(self, board: Board) -> float:
        return evaluate_board(board)

    def is_solution(self, board: Board) -> bool:
        return is_solution(board)