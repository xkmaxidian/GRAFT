import torch
import numpy as np
import dgl
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors
from collections import defaultdict


def build_spatial_graph(
    coords_xy: np.ndarray,
    strategy: str = "convex",
    k: int = 8,
    device: str = "cpu",
):
    """Build an undirected DGL graph from spatial coordinates."""

    coords_xy = np.asarray(coords_xy, dtype=np.float64)
    n = coords_xy.shape[0]
    if n < 3:
        src = np.arange(n, dtype=np.int64)
        dst = np.arange(n, dtype=np.int64)
    elif strategy == "convex":
        src, dst = _convex_voronoi_rook_edges(coords_xy)
    elif strategy == "delaunay":
        src, dst = _delaunay_edges(coords_xy)
    elif strategy == "knn":
        nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(coords_xy)
        ind = nn.kneighbors(coords_xy, return_distance=False)
        src = np.repeat(np.arange(n, dtype=np.int64), ind.shape[1] - 1)
        dst = ind[:, 1:].reshape(-1).astype(np.int64)
        src = np.concatenate([src, dst])
        dst = np.concatenate([dst, src[: dst.shape[0]]])
    else:
        raise ValueError("strategy must be one of {'convex', 'delaunay', 'knn'}.")

    graph = dgl.graph((src, dst), num_nodes=n)
    graph = dgl.to_simple(graph)
    graph = dgl.add_self_loop(graph)
    return graph.to(device)


def _delaunay_edges(coords_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tri = Delaunay(coords_xy)
    coords_dict = defaultdict(list)
    for i, coord in enumerate(coords_xy):
        coords_dict[tuple(coord)].append(i)
    edges = set()
    for simplex in tri.simplices:
        for i in range(3):
            for a in coords_dict[tuple(coords_xy[simplex[i]])]:
                for b in coords_dict[tuple(coords_xy[simplex[(i + 1) % 3]])]:
                    a = int(a)
                    b = int(b)
                    edges.add((a, b))
                    edges.add((b, a))
    return np.asarray(list(edges), dtype=np.int64).T


def _convex_voronoi_rook_edges(coords_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        from libpysal import weights
        from libpysal.cg import voronoi_frames
    except ImportError as exc:
        raise ImportError("strategy='convex' requires libpysal. Use strategy='delaunay' or install libpysal.") from exc

    cells, _ = voronoi_frames(coords_xy, clip="convex hull")
    rook_graph = weights.Rook.from_dataframe(cells).to_networkx()
    edges = []
    for a, b in rook_graph.edges():
        a = int(a)
        b = int(b)
        edges.append((a, b))
        edges.append((b, a))
    if not edges:
        return np.arange(coords_xy.shape[0], dtype=np.int64), np.arange(coords_xy.shape[0], dtype=np.int64)
    return np.asarray(edges, dtype=np.int64).T


def _feature_dropout(feat: torch.Tensor, drop_rate: float) -> torch.Tensor:
    if drop_rate <= 0:
        return feat
    mask = torch.empty(feat.shape[1], device=feat.device).bernoulli_(1.0 - drop_rate)
    return feat * mask


def _edge_dropout(graph, drop_rate: float):
    if drop_rate <= 0:
        return graph
    edge_mask = torch.rand(graph.num_edges(), device=graph.device) >= drop_rate
    return dgl.edge_subgraph(graph, edge_mask, relabel_nodes=False)


def random_aug(graph, feat: torch.Tensor, feature_drop_rate: float, edge_drop_rate: float):
    return _edge_dropout(graph, edge_drop_rate), _feature_dropout(feat, feature_drop_rate)


def intersect(lst1, lst2):
    temp = set(lst2)
    lst3 = [value for value in lst1 if value in temp]
    return lst3
