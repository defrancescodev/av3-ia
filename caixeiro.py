"""Modelagem do problema do caixeiro-viajante 3D (seção 2.2 do enunciado)."""

import csv
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
from random import Random

Point3D = tuple[float, float, float]
Route = tuple[int, ...]

DEFAULT_CSV_PATH = Path("CaixeiroGruposGA.csv")
DEFAULT_POINTS_PER_REGION = 40


@dataclass(frozen=True)
class TSPPoint:
    """Ponto tridimensional lido do CSV com sua região de origem."""

    source_index: int
    x: float
    y: float
    z: float
    region: int

    @property
    def coords(self) -> Point3D:
        return (self.x, self.y, self.z)


def euclidean_distance_3d(a: Point3D, b: Point3D) -> float:
    """Distância euclidiana entre dois pontos no espaço tridimensional."""
    return sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def load_tsp_csv(path: str | Path = DEFAULT_CSV_PATH) -> tuple[TSPPoint, dict[int, tuple[TSPPoint, ...]]]:
    """Lê CaixeiroGruposGA.csv (x, y, z, regiao) e separa a origem (região 0) das regiões."""
    origin_candidates: list[TSPPoint] = []
    regions_raw: dict[int, list[TSPPoint]] = {}

    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        for row_idx, row in enumerate(reader):
            if not row:
                continue
            if len(row) != 4:
                raise ValueError(f"Linha {row_idx} deve conter 4 colunas (x, y, z, regiao)")
            x, y, z = float(row[0]), float(row[1]), float(row[2])
            region_float = float(row[3])
            if not (isfinite(x) and isfinite(y) and isfinite(z) and region_float.is_integer()):
                raise ValueError(f"Valores inválidos na linha {row_idx}")
            region = int(region_float)
            point = TSPPoint(source_index=row_idx, x=x, y=y, z=z, region=region)
            if region == 0:
                origin_candidates.append(point)
            else:
                regions_raw.setdefault(region, []).append(point)

    if len(origin_candidates) != 1:
        raise ValueError(
            f"Esperado exatamente 1 ponto de origem (região 0), encontrado {len(origin_candidates)}"
        )
    if not regions_raw:
        raise ValueError("Nenhuma região de visita encontrada no CSV")

    regions = {region_id: tuple(pts) for region_id, pts in sorted(regions_raw.items())}
    return origin_candidates[0], regions


class TSPProblem:
    """Instância do caixeiro-viajante 3D com matriz de distâncias pré-computada."""

    def __init__(
        self,
        origin: TSPPoint,
        points: tuple[TSPPoint, ...],
        *,
        points_per_region: int | None = None,
    ):
        self.origin = origin
        self.points = points
        self.points_per_region = points_per_region
        self.num_points = len(points)
        self.direction = "min"

        self._origin_dist: tuple[float, ...] = tuple(
            euclidean_distance_3d(origin.coords, p.coords) for p in points
        )
        self._dist_matrix: tuple[tuple[float, ...], ...] = tuple(
            tuple(euclidean_distance_3d(p1.coords, p2.coords) for p2 in points)
            for p1 in points
        )

    @classmethod
    def from_csv(
        cls,
        path: str | Path = DEFAULT_CSV_PATH,
        *,
        points_per_region: int = DEFAULT_POINTS_PER_REGION,
        seed: int | None = None,
    ) -> "TSPProblem":
        """Constrói o problema a partir do CSV respeitando 30 < N_pontos < 60 por região."""
        if type(points_per_region) is not int or not (30 < points_per_region < 60):
            raise ValueError("points_per_region deve ser inteiro com 30 < N_pontos < 60")

        origin, regions = load_tsp_csv(path)
        rng = Random(seed)
        selected: list[TSPPoint] = []
        for region_id, pts in regions.items():
            if len(pts) < points_per_region:
                raise ValueError(
                    f"Região {region_id} possui apenas {len(pts)} pontos (< {points_per_region})"
                )
            if len(pts) == points_per_region:
                selected.extend(pts)
            else:
                selected.extend(rng.sample(pts, points_per_region))

        return cls(origin, tuple(selected), points_per_region=points_per_region)

    def region_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for point in self.points:
            counts[point.region] = counts.get(point.region, 0) + 1
        return dict(sorted(counts.items()))

    def is_valid_route(self, route: Route) -> bool:
        """Verifica se a rota é uma permutação válida de todos os pontos selecionados."""
        return (
            len(route) == self.num_points
            and all(type(gene) is int for gene in route)
            and set(route) == set(range(self.num_points))
        )

    def route_cost(self, route: Route) -> float:
        """Calcula a distância total da rota: origem -> pontos -> origem."""
        if not self.is_valid_route(route):
            raise ValueError("Rota deve ser uma permutação válida sem repetições")
        if self.num_points == 0:
            return 0.0

        total = self._origin_dist[route[0]]
        for i in range(self.num_points - 1):
            total += self._dist_matrix[route[i]][route[i + 1]]
        total += self._origin_dist[route[-1]]
        return total

    def evaluate(self, route: Route) -> float:
        return self.route_cost(route)

    def reference_route(self) -> Route:
        """Rota de referência: vizinho mais próximo seguido de 2-opt.

        Serve apenas para fixar o custo aceitável do GA; não prova otimalidade.
        """
        left = set(range(self.num_points))
        route = [min(left, key=self._origin_dist.__getitem__)]
        left.remove(route[0])
        while left:
            nearest = min(sorted(left), key=self._dist_matrix[route[-1]].__getitem__)
            route.append(nearest)
            left.remove(nearest)

        # 2-opt sobre o ciclo fechado; a posição 0 representa a origem.
        tour = [-1] + route

        def dist(a, b):
            if a == -1:
                return self._origin_dist[b]
            if b == -1:
                return self._origin_dist[a]
            return self._dist_matrix[a][b]

        size = len(tour)
        improved = True
        while improved:
            improved = False
            for i in range(size - 1):
                for j in range(i + 2, size):
                    a, b, c, d = tour[i], tour[i + 1], tour[j], tour[(j + 1) % size]
                    if a != d and dist(a, c) + dist(b, d) < dist(a, b) + dist(c, d) - 1e-10:
                        tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                        improved = True
        return tuple(tour[1:])

    def random_route(self, rng: Random) -> Route:
        genes = list(range(self.num_points))
        rng.shuffle(genes)
        return tuple(genes)