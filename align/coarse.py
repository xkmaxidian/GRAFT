"""Spateo-style coarse affine alignment from feature-grid correspondences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.linear_model import LinearRegression, RANSACRegressor
from sklearn.neighbors import NearestNeighbors

from .raster import RasterGrid


@dataclass
class CoarseAlignment:
    A: np.ndarray
    source_yx: np.ndarray
    target_yx: np.ndarray
    feature_distance: np.ndarray
    inlier_mask: np.ndarray
    method: str
    scale: float
    angle_degrees: float = 0.0
    score: float = np.nan


def _procrustes(target: np.ndarray, source: np.ndarray, scaling: bool = True):
    mu_t = target.mean(axis=0)
    mu_s = source.mean(axis=0)
    target0 = target - mu_t
    source0 = source - mu_s
    norm_t = np.linalg.norm(target0)
    norm_s = np.linalg.norm(source0)
    if norm_t == 0 or norm_s == 0:
        raise ValueError("Cannot solve procrustes transform for degenerate points.")
    target0n = target0 / norm_t
    source0n = source0 / norm_s
    u, s, vt = np.linalg.svd(target0n.T @ source0n, full_matrices=False)
    r = vt.T @ u.T
    scale = s.sum() * norm_t / norm_s if scaling else 1.0
    matrix = scale * r
    translation = mu_t - mu_s @ matrix
    transformed = source @ matrix + translation
    return transformed, {"rotation": r, "scale": scale, "translation": translation}


def _rotation_matrix(angle_degrees: float) -> np.ndarray:
    theta = np.deg2rad(angle_degrees)
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float64)


def _weighted_centroid(points_yx: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    total = weights.sum()
    if total <= 0:
        return points_yx.mean(axis=0)
    return np.sum(points_yx * weights[:, None], axis=0) / total


def _density_image(grid: RasterGrid) -> np.ndarray:
    if grid.tensor.shape[0] > 0:
        density = np.asarray(grid.tensor[-1], dtype=np.float64)
    else:
        density = grid.mask.astype(np.float64)
    if np.nanmax(density) <= 0:
        density = grid.mask.astype(np.float64)
    return np.nan_to_num(density, copy=False)


def _occupied_points_and_weights(grid: RasterGrid):
    density = _density_image(grid)
    keep = grid.mask.ravel() & np.isfinite(density.ravel())
    points = grid.yx_points[keep]
    weights = density.ravel()[keep]
    if points.shape[0] == 0:
        raise ValueError("No occupied grid points are available for density alignment.")
    weights = np.maximum(weights, 0)
    if weights.sum() <= 0:
        weights = np.ones(points.shape[0], dtype=np.float64)
    return points.astype(np.float64), weights.astype(np.float64)


def _sample_grid_image(grid: RasterGrid, image: np.ndarray, points_yx: np.ndarray) -> np.ndarray:
    dy = float(np.median(np.diff(grid.y))) if len(grid.y) > 1 else 1.0
    dx = float(np.median(np.diff(grid.x))) if len(grid.x) > 1 else dy
    rows = (points_yx[:, 0] - grid.y[0]) / dy
    cols = (points_yx[:, 1] - grid.x[0]) / dx
    return map_coordinates(image, [rows, cols], order=1, mode="constant", cval=0.0)


def _density_overlap_score(source: RasterGrid, target: RasterGrid, source_centroid: np.ndarray, target_centroid: np.ndarray, angle_degrees: float) -> float:
    source_density = _density_image(source)
    target_density = _density_image(target)
    target_points = target.yx_points
    r = _rotation_matrix(angle_degrees)
    source_points = (r.T @ (target_points - target_centroid).T).T + source_centroid
    sampled_source = _sample_grid_image(source, source_density, source_points)
    target_values = target_density.ravel()
    keep = (sampled_source > 0) | (target_values > 0)
    if keep.sum() == 0:
        return -np.inf
    sampled_source = sampled_source[keep]
    target_values = target_values[keep]
    sampled_source = sampled_source - sampled_source.mean()
    target_values = target_values - target_values.mean()
    denom = np.linalg.norm(sampled_source) * np.linalg.norm(target_values)
    if denom <= 0:
        return -np.inf
    return float(np.dot(sampled_source, target_values) / denom)


def _grid_spacing(grid: RasterGrid) -> float:
    dy = float(np.median(np.diff(grid.y))) if len(grid.y) > 1 else 1.0
    dx = float(np.median(np.diff(grid.x))) if len(grid.x) > 1 else dy
    return max(dy, dx, 1e-6)


def _positive_threshold(values: np.ndarray, quantile: float) -> float:
    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size == 0:
        return 0.0
    quantile = float(np.clip(quantile, 0.0, 1.0))
    return float(np.quantile(positive, quantile))


def _translation_candidates(
    source_points: np.ndarray,
    target_points: np.ndarray,
    rotation: np.ndarray,
    step: float,
    max_candidates_per_axis: int,
    translation_bounds_yx: Optional[tuple[float, float, float, float]] = None,
):
    if translation_bounds_yx is None:
        rotated_source = source_points @ rotation.T
        src_min = rotated_source.min(axis=0)
        src_max = rotated_source.max(axis=0)
        tgt_min = target_points.min(axis=0)
        tgt_max = target_points.max(axis=0)
        ranges = (
            (tgt_min[0] - src_max[0], tgt_max[0] - src_min[0]),
            (tgt_min[1] - src_max[1], tgt_max[1] - src_min[1]),
        )
    else:
        ty_min, ty_max, tx_min, tx_max = map(float, translation_bounds_yx)
        ranges = ((ty_min, ty_max), (tx_min, tx_max))

    axes = []
    for lo, hi in ranges:
        if hi < lo:
            lo, hi = hi, lo
        values = np.arange(lo, hi + step * 0.5, step, dtype=np.float64)
        if values.size > max_candidates_per_axis:
            values = np.linspace(lo, hi, max_candidates_per_axis, dtype=np.float64)
        axes.append(values)
    return axes[0], axes[1]


def _candidate_partial_overlap_score(
    source: RasterGrid,
    source_density: np.ndarray,
    target_eval_points: np.ndarray,
    target_eval_values: np.ndarray,
    A: np.ndarray,
    source_threshold: float,
    min_overlap_fraction: float,
    overlap_score_power: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    Ai = np.linalg.inv(A)
    source_points = (Ai[:2, :2] @ target_eval_points.T + Ai[:2, 2:3]).T
    sampled_source = _sample_grid_image(source, source_density, source_points)
    keep = (sampled_source > source_threshold) & np.isfinite(sampled_source) & np.isfinite(target_eval_values)
    overlap_fraction = float(keep.mean()) if keep.size else 0.0
    if overlap_fraction < min_overlap_fraction or keep.sum() < 20:
        return -np.inf, overlap_fraction, source_points, keep

    src = sampled_source[keep] - sampled_source[keep].mean()
    tgt = target_eval_values[keep] - target_eval_values[keep].mean()
    denom = np.linalg.norm(src) * np.linalg.norm(tgt)
    if denom <= 0:
        return -np.inf, overlap_fraction, source_points, keep
    score = float(np.dot(src, tgt) / denom)
    score *= overlap_fraction ** overlap_score_power
    return score, overlap_fraction, source_points, keep


def _estimate_partial_overlap_affine(
    source: RasterGrid,
    target: RasterGrid,
    *,
    angle_step: float = 5.0,
    refine_angle_step: float = 1.0,
    angle_range: Optional[tuple[float, float]] = None,
    translation_step: Optional[float] = None,
    refine_translation_step: Optional[float] = None,
    translation_bounds_yx: Optional[tuple[float, float, float, float]] = None,
    translation_prior_yx: Optional[tuple[float, float]] = None,
    translation_prior_weight: float = 0.0,
    translation_prior_scale: Optional[float] = None,
    min_overlap_fraction: float = 0.05,
    density_quantile: float = 0.20,
    overlap_score_power: float = 0.5,
    max_translation_candidates_per_axis: int = 25,
    max_score_points: int = 10_000,
    random_state: int = 0,
) -> CoarseAlignment:
    source_density = _density_image(source)
    target_density = _density_image(target)
    source_threshold = _positive_threshold(source_density, density_quantile)
    target_threshold = _positive_threshold(target_density, density_quantile)

    source_points, _ = _occupied_points_and_weights(source)
    target_points, _ = _occupied_points_and_weights(target)
    target_keep = target.mask.ravel() & (target_density.ravel() > target_threshold)
    target_eval_points = target.yx_points[target_keep]
    target_eval_values = target_density.ravel()[target_keep]
    if target_eval_points.shape[0] == 0:
        raise ValueError("No target occupied grid points are available for partial-overlap alignment.")

    rng = np.random.default_rng(random_state)
    if target_eval_points.shape[0] > max_score_points:
        idx = rng.choice(target_eval_points.shape[0], size=max_score_points, replace=False)
        target_eval_points = target_eval_points[idx]
        target_eval_values = target_eval_values[idx]

    if translation_step is None:
        translation_step = _grid_spacing(target) * 4.0
    if refine_translation_step is None:
        refine_translation_step = _grid_spacing(target)
    if translation_prior_yx is not None:
        translation_prior = np.asarray(translation_prior_yx, dtype=np.float64)
        if translation_prior.shape != (2,):
            raise ValueError("translation_prior_yx must be a pair: (ty, tx).")
        if translation_prior_scale is None:
            translation_prior_scale = max(float(translation_step), _grid_spacing(target))
        translation_prior_scale = max(float(translation_prior_scale), 1e-6)
    else:
        translation_prior = None

    best = {
        "score": -np.inf,
        "angle": np.nan,
        "translation": np.zeros(2, dtype=np.float64),
        "overlap_fraction": 0.0,
        "source_points": np.empty((0, 2), dtype=np.float64),
        "keep": np.empty(0, dtype=bool),
    }

    def evaluate(angle_values, ty_values=None, tx_values=None):
        nonlocal best
        for angle in angle_values:
            r = _rotation_matrix(float(angle))
            if ty_values is None or tx_values is None:
                cand_ty, cand_tx = _translation_candidates(
                    source_points,
                    target_points,
                    r,
                    step=float(translation_step),
                    max_candidates_per_axis=max_translation_candidates_per_axis,
                    translation_bounds_yx=translation_bounds_yx,
                )
            else:
                cand_ty, cand_tx = ty_values, tx_values
            for ty in cand_ty:
                for tx in cand_tx:
                    A = np.eye(3, dtype=np.float64)
                    A[:2, :2] = r
                    A[:2, 2] = [ty, tx]
                    score, overlap_fraction, source_eval_points, keep = _candidate_partial_overlap_score(
                        source,
                        source_density,
                        target_eval_points,
                        target_eval_values,
                        A,
                        source_threshold=source_threshold,
                        min_overlap_fraction=min_overlap_fraction,
                        overlap_score_power=overlap_score_power,
                    )
                    if translation_prior is not None and np.isfinite(score) and translation_prior_weight > 0:
                        delta = (np.asarray([ty, tx], dtype=np.float64) - translation_prior) / translation_prior_scale
                        score -= float(translation_prior_weight) * float(np.dot(delta, delta))
                    if score > best["score"]:
                        best = {
                            "score": score,
                            "angle": float(angle),
                            "translation": np.asarray([ty, tx], dtype=np.float64),
                            "overlap_fraction": overlap_fraction,
                            "source_points": source_eval_points,
                            "keep": keep,
                        }

    if angle_range is None:
        angle_min, angle_max = -180.0, 180.0
    else:
        angle_min, angle_max = map(float, angle_range)
        if angle_max < angle_min:
            angle_min, angle_max = angle_max, angle_min
    coarse_angles = np.arange(angle_min, angle_max + angle_step * 0.5, angle_step, dtype=np.float64)
    evaluate(coarse_angles)

    if not np.isfinite(best["score"]):
        raise ValueError("Partial-overlap coarse alignment found no valid overlap. "
                         "Try lowering min_overlap_fraction or increasing max_translation_candidates_per_axis.")

    if refine_angle_step and refine_angle_step > 0 and refine_angle_step < angle_step:
        refine_min, refine_max = angle_min, angle_max
        refine_angles = np.arange(
            max(best["angle"] - angle_step, refine_min),
            min(best["angle"] + angle_step, refine_max) + refine_angle_step * 0.5,
            refine_angle_step,
            dtype=np.float64,
        )
    else:
        refine_angles = np.asarray([best["angle"]], dtype=np.float64)

    if refine_translation_step and refine_translation_step > 0 and refine_translation_step < translation_step:
        ty0, tx0 = best["translation"]
        ty_values = np.arange(ty0 - translation_step, ty0 + translation_step + refine_translation_step * 0.5, refine_translation_step)
        tx_values = np.arange(tx0 - translation_step, tx0 + translation_step + refine_translation_step * 0.5, refine_translation_step)
        evaluate(refine_angles, ty_values=ty_values, tx_values=tx_values)

    r = _rotation_matrix(best["angle"])
    A = np.eye(3, dtype=np.float64)
    A[:2, :2] = r
    A[:2, 2] = best["translation"]

    keep = best["keep"]
    src_match = best["source_points"][keep]
    tgt_match = target_eval_points[keep]
    values = target_eval_values[keep]
    if src_match.shape[0] > 5000:
        idx = rng.choice(src_match.shape[0], size=5000, replace=False)
        src_match = src_match[idx]
        tgt_match = tgt_match[idx]
        values = values[idx]
    return CoarseAlignment(
        A=A,
        source_yx=src_match.astype(np.float64),
        target_yx=tgt_match.astype(np.float64),
        feature_distance=np.asarray(values, dtype=np.float64),
        inlier_mask=np.ones(src_match.shape[0], dtype=bool),
        method="standalone.partial_overlap_density_search",
        scale=1.0,
        angle_degrees=float(best["angle"]),
        score=float(best["score"]),
    )


def _estimate_density_rigid_affine(
    source: RasterGrid,
    target: RasterGrid,
    *,
    angle_step: float = 5.0,
    refine_angle_step: float = 1.0,
    random_state: int = 0,
) -> CoarseAlignment:
    src_points, src_weights = _occupied_points_and_weights(source)
    tgt_points, tgt_weights = _occupied_points_and_weights(target)
    src_centroid = _weighted_centroid(src_points, src_weights)
    tgt_centroid = _weighted_centroid(tgt_points, tgt_weights)

    coarse_angles = np.arange(-180.0, 180.0, angle_step, dtype=np.float64)
    coarse_scores = np.array(
        [_density_overlap_score(source, target, src_centroid, tgt_centroid, angle) for angle in coarse_angles]
    )
    best_angle = float(coarse_angles[int(np.argmax(coarse_scores))])

    if refine_angle_step and refine_angle_step > 0 and refine_angle_step < angle_step:
        refine_angles = np.arange(best_angle - angle_step, best_angle + angle_step + refine_angle_step * 0.5, refine_angle_step)
        refine_scores = np.array(
            [_density_overlap_score(source, target, src_centroid, tgt_centroid, angle) for angle in refine_angles]
        )
        best_angle = float(refine_angles[int(np.argmax(refine_scores))])
        best_score = float(np.max(refine_scores))
    else:
        best_score = float(np.max(coarse_scores))

    r = _rotation_matrix(best_angle)
    translation = tgt_centroid - r @ src_centroid

    A = np.eye(3, dtype=np.float64)
    A[:2, :2] = r
    A[:2, 2] = translation

    rng = np.random.default_rng(random_state)
    sample_size = min(src_points.shape[0], tgt_points.shape[0], 5000)
    src_idx = rng.choice(src_points.shape[0], size=sample_size, replace=False)
    tgt_idx = rng.choice(tgt_points.shape[0], size=sample_size, replace=False)
    return CoarseAlignment(
        A=A,
        source_yx=src_points[src_idx],
        target_yx=tgt_points[tgt_idx],
        feature_distance=np.array([], dtype=np.float64),
        inlier_mask=np.ones(sample_size, dtype=bool),
        method="standalone.density_rotation_search",
        scale=1.0,
        angle_degrees=best_angle,
        score=best_score,
    )


def _grid_features(grid: RasterGrid, max_points: int, random_state: int):
    mask = grid.mask.ravel()
    tensor = grid.tensor.reshape(grid.tensor.shape[0], -1).T
    keep = mask & np.isfinite(tensor).all(axis=1)
    points = grid.yx_points[keep]
    feats = tensor[keep]
    if points.shape[0] > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(points.shape[0], size=max_points, replace=False)
        points, feats = points[idx], feats[idx]
    if points.shape[0] == 0:
        raise ValueError("No occupied grid points are available for coarse alignment.")
    return points.astype(np.float64), feats.astype(np.float32)


def _feature_points(
    grid: RasterGrid,
    max_points: int,
    random_state: int,
    exclude_density_channel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    tensor = grid.tensor
    if exclude_density_channel and tensor.shape[0] > 1:
        tensor = tensor[:-1]
    mask = grid.mask.ravel()
    feats = tensor.reshape(tensor.shape[0], -1).T
    keep = mask & np.isfinite(feats).all(axis=1)
    points = grid.yx_points[keep]
    feats = feats[keep]
    if points.shape[0] == 0:
        raise ValueError("No occupied grid points are available for CPD coarse alignment.")
    if max_points is not None and points.shape[0] > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(points.shape[0], size=max_points, replace=False)
        points, feats = points[idx], feats[idx]
    return points.astype(np.float64), feats.astype(np.float64)


def _normalize_pair(source_points: np.ndarray, target_points: np.ndarray):
    means = np.vstack([source_points.mean(axis=0), target_points.mean(axis=0)])
    source0 = source_points - means[0]
    target0 = target_points - means[1]
    source_scale = np.sqrt(np.sum(source0 * source0) / max(source_points.shape[0], 1))
    target_scale = np.sqrt(np.sum(target0 * target0) / max(target_points.shape[0], 1))
    scale = max(float(np.mean([source_scale, target_scale])), 1e-8)
    return np.array([scale, scale], dtype=np.float64), means, [source0 / scale, target0 / scale]


def _squared_euclidean_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dist2 = np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - 2.0 * x @ y.T
    return np.maximum(dist2, 0.0)


def _cosine_distance(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x_norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)
    y_norm = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), eps)
    return 1.0 - x_norm @ y_norm.T


def _kl_distance(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    min_value = min(float(np.nanmin(x)), float(np.nanmin(y)))
    if min_value <= 0:
        x = x - min_value + 0.01
        y = y - min_value + 0.01
    else:
        x = x + 0.01
        y = y + 0.01
    x = x / np.maximum(x.sum(axis=1, keepdims=True), eps)
    y = y / np.maximum(y.sum(axis=1, keepdims=True), eps)
    return np.sum(x * np.log(x + eps), axis=1, keepdims=True) - x @ np.log(y + eps).T


def _feature_distance(x: np.ndarray, y: np.ndarray, metric: str) -> np.ndarray:
    metric = metric.lower()
    if metric in {"cos", "cosine"}:
        return _cosine_distance(x, y)
    if metric in {"euc", "euclidean", "square_euc", "square_euclidean"}:
        return _squared_euclidean_distance(x, y)
    if metric in {"kl", "kullback-leibler"}:
        return _kl_distance(x, y)
    raise ValueError("dis_metric must be one of {'cosine', 'euclidean', 'kl'}.")


def _geaso_topk_pairs(source_features: np.ndarray, target_features: np.ndarray, top_k: int, metric: str):
    exp_dist = _feature_distance(source_features, target_features, metric=metric)
    top_k_axis0 = max(1, min(int(top_k), exp_dist.shape[0]))
    top_k_axis1 = max(1, min(int(top_k), exp_dist.shape[1]))

    item2 = np.argpartition(exp_dist, top_k_axis0 - 1, axis=0)[:top_k_axis0, :].T
    item1 = np.repeat(np.arange(exp_dist.shape[1])[:, None], top_k_axis0, axis=1)
    nn1 = np.dstack((item1, item2)).reshape((-1, 2))
    distance1 = exp_dist.T[nn1[:, 0], nn1[:, 1]]

    item1 = np.argpartition(exp_dist, top_k_axis1 - 1, axis=1)[:, :top_k_axis1]
    item2 = np.repeat(np.arange(exp_dist.shape[0])[:, None], top_k_axis1, axis=1)
    nn2 = np.dstack((item1, item2)).reshape((-1, 2))
    distance2 = exp_dist.T[nn2[:, 0], nn2[:, 1]]

    pairs = np.vstack((nn1, nn2))
    distances = np.r_[distance1, distance2]
    return pairs.astype(np.int64), distances.astype(np.float64)


def _geaso_inlier_from_nn(
    x: np.ndarray,
    y: np.ndarray,
    distance: np.ndarray,
    max_iter: int = 100,
    gamma: float = 0.5,
    scale_c: bool = False,
):
    n, dim = x.shape
    if n == 0:
        raise ValueError("No CPD training pairs were found.")
    alpha = 1.0
    distance = np.maximum(0.0, np.asarray(distance, dtype=np.float64).reshape(-1, 1))
    normalizer = np.max(distance) / (np.log(10.0) * 2.0)
    if not np.isfinite(normalizer) or normalizer <= 0:
        normalizer = 1.0
    distance = distance / normalizer

    rotation = np.eye(dim, dtype=np.float64)
    translation = np.zeros(dim, dtype=np.float64)
    scale = 1.0
    y_hat = x.copy()
    sigma2 = np.sum((y_hat - y) ** 2) / max(dim * n, 1)
    sigma2 = max(float(sigma2), 1e-8)
    weight = np.exp(-distance * alpha)
    init_weight = weight.copy()
    prob = np.maximum(weight.copy(), 1e-6)
    alpha_end = 0.1
    alpha_decrease = np.power(alpha_end / alpha, 1.0 / max(max_iter - 20, 1))
    volume = max(
        float(np.prod(np.maximum(np.ptp(x, axis=0), 1e-8))),
        float(np.prod(np.maximum(np.ptp(y, axis=0), 1e-8))),
        1e-8,
    )
    errors = []

    for iter_n in range(max_iter):
        sp = max(float(np.sum(prob)), 1e-8)
        mu_x = np.sum(x * prob, axis=0) / sp
        mu_y = np.sum(y * prob, axis=0) / sp
        x_mu = x - mu_x
        y_mu = y - mu_y

        covariance = y_mu.T @ (x_mu * prob)
        if not np.isfinite(covariance).all():
            break
        svd_u, svd_s, svd_v = np.linalg.svd(covariance)
        correction = np.eye(dim, dtype=np.float64)
        correction[-1, -1] = np.linalg.det(svd_u @ svd_v)
        rotation = svd_u @ correction @ svd_v

        scale = 1.0
        if scale_c:
            xpx = float(prob.T @ np.sum(x_mu * x_mu, axis=1))
            if abs(xpx) > 1e-12:
                scale = float(np.trace(covariance.T @ rotation) / xpx)

        translation = mu_y - scale * (mu_x @ rotation.T)
        y_hat = scale * (x @ rotation.T) + translation

        residual2 = np.sum((y - y_hat) ** 2, axis=1, keepdims=True)
        term1 = np.exp(-residual2 / (2.0 * sigma2)) * weight
        outlier = float(np.max(weight)) * (1.0 - gamma) * (2.0 * np.pi * sigma2) ** (dim / 2.0) / max(gamma * volume, 1e-8)
        prob = term1 / np.maximum(term1 + outlier, 1e-12)
        sp = max(float(np.sum(prob)), 1e-8)
        gamma = min(max(sp / n, 0.01), 0.99)
        prob = np.maximum(prob, 1e-6)

        if scale_c:
            ypy = float(prob.T @ np.sum(y_mu * y_mu, axis=1))
            sigma2 = (ypy - scale * np.trace(covariance.T @ rotation)) / max(sp * dim, 1e-8)
        else:
            sigma2 = float(np.sum((y_hat - y) ** 2 * prob) / max(dim * sp, 1e-8))
        sigma2 = max(float(sigma2), 1e-8)
        error = float(np.sum((y_hat - y) ** 2 * prob) / max(dim * sp, 1e-8))
        errors.append(error)

        if iter_n > 20:
            alpha *= alpha_decrease
            weight = np.exp(-distance * alpha)
            weight = weight / max(float(np.max(weight)), 1e-8)
            if error < 1e-6:
                break

    fix_sigma2 = 1e-2
    fix_gamma = 0.1
    residual2 = np.sum((y - y_hat) ** 2, axis=1, keepdims=True)
    term1 = np.exp(-residual2 / (2.0 * fix_sigma2)) * weight
    outlier = float(np.max(weight)) * (1.0 - fix_gamma) * (2.0 * np.pi * fix_sigma2) ** (dim / 2.0) / max(fix_gamma * volume, 1e-8)
    prob = term1 / np.maximum(term1 + outlier, 1e-12)
    gamma = min(max(float(np.sum(prob)) / n, 0.01), 0.99)
    return prob, rotation, translation, init_weight, sigma2, gamma, float(scale), errors


def _estimate_geaso_cpd_affine(
    source: RasterGrid,
    target: RasterGrid,
    *,
    top_k: int = 10,
    dis_metric: str = "cosine",
    max_iter: int = 100,
    gamma: float = 0.5,
    scale_c: bool = False,
    max_points: int = 3000,
    exclude_density_channel: bool = True,
    random_state: int = 0,
) -> CoarseAlignment:
    source_points_raw, source_features = _feature_points(
        source, max_points=max_points, random_state=random_state, exclude_density_channel=exclude_density_channel
    )
    target_points_raw, target_features = _feature_points(
        target, max_points=max_points, random_state=random_state + 1, exclude_density_channel=exclude_density_channel
    )
    scales, means, coords = _normalize_pair(source_points_raw, target_points_raw)
    source_points, target_points = coords

    pairs, distances = _geaso_topk_pairs(source_features, target_features, top_k=top_k, metric=dis_metric)
    train_x = source_points[pairs[:, 1]]
    train_y = target_points[pairs[:, 0]]
    prob, rotation, translation, _, sigma2, gamma, scale, errors = _geaso_inlier_from_nn(
        train_x,
        train_y,
        distances[:, None],
        max_iter=max_iter,
        gamma=gamma,
        scale_c=scale_c,
    )

    source_scale, target_scale = float(scales[0]), float(scales[1])
    source_mean, target_mean = means[0], means[1]
    matrix = scale * target_scale / source_scale * rotation
    offset = target_scale * translation + target_mean - (scale * target_scale / source_scale) * (source_mean @ rotation.T)

    A = np.eye(3, dtype=np.float64)
    A[:2, :2] = matrix
    A[:2, 2] = offset

    transformed_train_x = (scale * (train_x @ rotation.T) + translation) * target_scale + target_mean
    train_y_raw = train_y * target_scale + target_mean
    inlier_mask = prob.ravel() > np.quantile(prob.ravel(), 0.25)
    angle = float(np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0])))
    score = float(np.mean(prob))
    result = CoarseAlignment(
        A=A,
        source_yx=transformed_train_x.astype(np.float64),
        target_yx=train_y_raw.astype(np.float64),
        feature_distance=distances.astype(np.float64),
        inlier_mask=inlier_mask.astype(bool),
        method="standalone.geaso_cpd",
        scale=float(scale),
        angle_degrees=angle,
        score=score,
    )
    result.diagnostics = {
        "sigma2": float(sigma2),
        "gamma": float(gamma),
        "n_pairs": int(train_x.shape[0]),
        "n_source_points": int(source_points_raw.shape[0]),
        "n_target_points": int(target_points_raw.shape[0]),
        "error_start": float(errors[0]) if errors else np.nan,
        "error_end": float(errors[-1]) if errors else np.nan,
        "dis_metric": dis_metric,
        "top_k": int(top_k),
    }
    return result


def _mutual_nearest_pairs(source_features, target_features, n_neighbors):
    n_neighbors = max(1, min(n_neighbors, source_features.shape[0], target_features.shape[0]))
    src_to_tgt = NearestNeighbors(n_neighbors=n_neighbors).fit(target_features)
    tgt_to_src = NearestNeighbors(n_neighbors=n_neighbors).fit(source_features)
    dist_st, ind_st = src_to_tgt.kneighbors(source_features)
    _, ind_ts = tgt_to_src.kneighbors(target_features)
    reverse = {tuple(pair) for t, srcs in enumerate(ind_ts) for pair in zip(srcs, [t] * len(srcs))}
    pairs, dists = [], []
    for s, targets in enumerate(ind_st):
        for rank, t in enumerate(targets):
            if (s, t) in reverse:
                pairs.append((s, t))
                dists.append(dist_st[s, rank])
    if not pairs:
        raise ValueError("No mutual nearest-neighbor feature-grid pairs were found.")
    pairs = np.asarray(pairs, dtype=np.int64)
    return pairs[:, 0], pairs[:, 1], np.asarray(dists, dtype=np.float64)


def _ransac_inliers(source, target, residual_threshold: Optional[float]):
    if source.shape[0] < 6:
        return np.ones(source.shape[0], dtype=bool)
    if residual_threshold is None:
        residual_threshold = max(np.linalg.norm(np.ptp(target, axis=0)) * 0.03, 1e-6)
    try:
        model = RANSACRegressor(
            estimator=LinearRegression(),
            residual_threshold=residual_threshold,
            min_samples=max(3, int(source.shape[0] * 0.2)),
            random_state=0,
        )
    except TypeError:
        model = RANSACRegressor(
            base_estimator=LinearRegression(),
            residual_threshold=residual_threshold,
            min_samples=max(3, int(source.shape[0] * 0.2)),
            random_state=0,
        )
    model.fit(source, target)
    return np.asarray(model.inlier_mask_, dtype=bool)


def estimate_coarse_affine(
    source: RasterGrid,
    target: RasterGrid,
    n_neighbors: int = 3,
    max_points: int = 30_000,
    max_pairs: int = 20_000,
    residual_threshold: Optional[float] = None,
    random_state: int = 0,
    allow_scaling: bool = False,
    method: str = "cpd",
    angle_step: float = 5.0,
    refine_angle_step: float = 1.0,
    angle_range: Optional[tuple[float, float]] = None,
    translation_step: Optional[float] = None,
    refine_translation_step: Optional[float] = None,
    translation_bounds_yx: Optional[tuple[float, float, float, float]] = None,
    translation_prior_yx: Optional[tuple[float, float]] = None,
    translation_prior_weight: float = 0.0,
    translation_prior_scale: Optional[float] = None,
    min_overlap_fraction: float = 0.05,
    density_quantile: float = 0.20,
    overlap_score_power: float = 0.5,
    max_translation_candidates_per_axis: int = 25,
    max_score_points: int = 10_000,
    cpd_top_k: int = 10,
    dis_metric: str = "cosine",
    cpd_max_iter: int = 100,
    cpd_gamma: float = 0.5,
    cpd_scale_c: Optional[bool] = None,
    cpd_max_points: int = 3000,
    exclude_density_channel: bool = True,
) -> CoarseAlignment:
    if method in {"cpd", "geaso_cpd"}:
        return _estimate_geaso_cpd_affine(
            source,
            target,
            top_k=cpd_top_k,
            dis_metric=dis_metric,
            max_iter=cpd_max_iter,
            gamma=cpd_gamma,
            scale_c=allow_scaling if cpd_scale_c is None else bool(cpd_scale_c),
            max_points=cpd_max_points,
            exclude_density_channel=exclude_density_channel,
            random_state=random_state,
        )

    if method == "density":
        if allow_scaling:
            raise ValueError("Density rotation search currently supports rigid alignment only. "
                             "Use method='feature_mnn' for scaling.")
        return _estimate_density_rigid_affine(
            source,
            target,
            angle_step=angle_step,
            refine_angle_step=refine_angle_step,
            random_state=random_state,
        )

    if method == "partial_overlap":
        if allow_scaling:
            raise ValueError("Partial-overlap density search currently supports rigid alignment only.")
        return _estimate_partial_overlap_affine(
            source,
            target,
            angle_step=angle_step,
            refine_angle_step=refine_angle_step,
            angle_range=angle_range,
            translation_step=translation_step,
            refine_translation_step=refine_translation_step,
            translation_bounds_yx=translation_bounds_yx,
            translation_prior_yx=translation_prior_yx,
            translation_prior_weight=translation_prior_weight,
            translation_prior_scale=translation_prior_scale,
            min_overlap_fraction=min_overlap_fraction,
            density_quantile=density_quantile,
            overlap_score_power=overlap_score_power,
            max_translation_candidates_per_axis=max_translation_candidates_per_axis,
            max_score_points=max_score_points,
            random_state=random_state,
        )

    if method != "feature_mnn":
        raise ValueError("method must be one of {'cpd', 'geaso_cpd', 'density', 'feature_mnn', 'partial_overlap'}.")

    src_pts, src_feat = _grid_features(source, max_points=max_points, random_state=random_state)
    tgt_pts, tgt_feat = _grid_features(target, max_points=max_points, random_state=random_state + 1)

    src_idx, tgt_idx, dists = _mutual_nearest_pairs(src_feat, tgt_feat, n_neighbors=n_neighbors)
    src_match, tgt_match = src_pts[src_idx], tgt_pts[tgt_idx]
    order = np.argsort(dists)
    if order.shape[0] > max_pairs:
        order = order[:max_pairs]
    src_match, tgt_match, dists = src_match[order], tgt_match[order], dists[order]

    inliers = _ransac_inliers(src_match, tgt_match, residual_threshold=residual_threshold)
    if inliers.sum() < 3:
        inliers = np.ones(src_match.shape[0], dtype=bool)

    _, tform = _procrustes(tgt_match[inliers], src_match[inliers], scaling=allow_scaling)
    row_matrix = tform["scale"] * tform["rotation"]
    translation = np.asarray(tform["translation"], dtype=np.float64)
    A = np.eye(3, dtype=np.float64)
    A[:2, :2] = row_matrix.T
    A[:2, 2] = translation
    # method = "standalone.spateo_style_similarity" if allow_scaling else "standalone.spateo_style_rigid"
    angle = float(np.rad2deg(np.arctan2(row_matrix[1, 0], row_matrix[0, 0])))
    return CoarseAlignment(A, src_match, tgt_match, dists, inliers, method, float(tform["scale"]), angle, np.nan)
