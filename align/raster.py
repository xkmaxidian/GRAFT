"""Feature rasterization for large spatial slices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class RasterGrid:
    x: np.ndarray
    y: np.ndarray
    tensor: np.ndarray
    mask: np.ndarray
    scaler: Optional[StandardScaler] = None
    pca: Optional[PCA] = None
    channel_names: Optional[Sequence[str]] = None

    @property
    def _axes(self) -> list[np.ndarray]:
        return [self.y, self.x]

    @property
    def yx_points(self) -> np.ndarray:
        yy, xx = np.meshgrid(self.y, self.x, indexing="ij")
        return np.column_stack([yy.ravel(), xx.ravel()])


def _as_dense_array(features) -> np.ndarray:
    if hasattr(features, "toarray"):
        features = features.toarray()
    arr = np.asarray(features)
    if arr.ndim != 2:
        raise ValueError("features must be n_cells x n_features.")
    return arr.astype(np.float32, copy=False)


def _fit_feature_transform(source_features, target_features, n_components, sample_size, random_state):
    rng = np.random.default_rng(random_state)
    combined = np.vstack([source_features, target_features])
    fit_data = combined
    if combined.shape[0] > sample_size:
        fit_data = combined[rng.choice(combined.shape[0], size=sample_size, replace=False)]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(fit_data)
    pca = None
    if n_components is not None and n_components > 0 and source_features.shape[1] > n_components:
        pca = PCA(n_components=n_components, random_state=random_state)
        pca.fit(scaled)
    return scaler, pca


def _transform_features(features, scaler, pca):
    out = _as_dense_array(features)
    if scaler is not None:
        out = scaler.transform(out)
    if pca is not None:
        out = pca.transform(out)
    return out.astype(np.float32, copy=False)


def _grid_from_coords(coords_xy, dx, max_grid_size, expand, bounds):
    coords_xy = np.asarray(coords_xy, dtype=np.float64)
    if bounds is None:
        min_x, min_y = coords_xy.min(axis=0)
        max_x, max_y = coords_xy.max(axis=0)
        cx, cy = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5
        half_x = max((max_x - min_x) * 0.5 * expand, 1e-6)
        half_y = max((max_y - min_y) * 0.5 * expand, 1e-6)
        min_x, max_x = cx - half_x, cx + half_x
        min_y, max_y = cy - half_y, cy + half_y
    else:
        min_x, max_x, min_y, max_y = bounds

    if dx is None:
        dx = float(max(max_x - min_x, max_y - min_y) / max_grid_size)

    x = np.arange(min_x, max_x + dx * 0.5, dx, dtype=np.float64)
    y = np.arange(min_y, max_y + dx * 0.5, dx, dtype=np.float64)
    return x, y, float(dx)


def rasterize_feature_grid(
    coords_xy,
    features,
    dx=None,
    max_grid_size=256,
    blur=1.0,
    expand=1.05,
    bounds=None,
    include_density=True,
    normalize_channels: bool = False,
) -> RasterGrid:
    coords_xy = np.asarray(coords_xy, dtype=np.float64)
    # features = _transform_features(features, scaler=scaler, pca=pca)

    x, y, dx = _grid_from_coords(coords_xy, dx=dx, max_grid_size=max_grid_size, expand=expand, bounds=bounds)
    width, height = len(x), len(y)

    col = np.rint((coords_xy[:, 0] - x[0]) / dx).astype(np.int64)
    row = np.rint((coords_xy[:, 1] - y[0]) / dx).astype(np.int64)

    # ensure that row and col are within bounds of the grid
    valid = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    row, col, features = row[valid], col[valid], features[valid]

    sums = np.zeros((features.shape[1], height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)

    # record the sum of features and count of points in each grid cell, represented by 'count'
    np.add.at(counts, (row, col), 1.0)
    # record the sum of features in each grid cell, represented by 'sums'
    for channel in range(features.shape[1]):
        np.add.at(sums[channel], (row, col), features[:, channel])

    # tensor = sums / np.maximum(counts, 1.0)[None, :, :]

    # if blur and blur > 0:
    #     tensor = np.stack([gaussian_filter(ch, sigma=float(blur)) for ch in tensor], axis=0)
    #     counts_blur = gaussian_filter(counts, sigma=float(blur))
    # else:
    #     counts_blur = counts

    if blur and blur > 0:
        sigma = float(blur) * 2.0
        sums_blur = np.stack(
            [gaussian_filter(ch, sigma=sigma, truncate=2.0) for ch in sums],
            axis=0,
        )
        counts_blur = gaussian_filter(counts, sigma=sigma, truncate=2.0)
    else:
        sums_blur = sums
        counts_blur = counts

    tensor = sums_blur / np.maximum(counts_blur, 1e-8)[None, :, :]

    if normalize_channels:
        channels = []
        for ch in tensor:
            lo, hi = np.nanpercentile(ch, [1.0, 99.0])
            if hi <= lo:
                channels.append(np.zeros_like(ch, dtype=np.float32))
            else:
                channels.append(np.clip((ch - lo) / (hi - lo), 0.0, 1.0).astype(np.float32))
        tensor = np.stack(channels, axis=0)

    if include_density:
        tensor = np.concatenate([tensor, counts_blur[None, :, :]], axis=0)

    return RasterGrid(x=x, y=y, tensor=tensor.astype(np.float32), mask=counts_blur > 0, scaler=None, pca=None)


def prepare_pairwise_rasters(
    source_coords_xy,
    source_features,
    target_coords_xy,
    target_features,
    dx=1.0,
    max_grid_size=256,
    blur=1.0,
    expand=1.0,
    include_density=True,
):
    source_features = _as_dense_array(source_features)
    target_features = _as_dense_array(target_features)

    source = rasterize_feature_grid(
        source_coords_xy,
        source_features,
        dx=dx,
        max_grid_size=max_grid_size,
        blur=blur,
        expand=expand,
        include_density=include_density,
    )
    print('Source rasterized with shape:', source.tensor.shape)

    target = rasterize_feature_grid(
        target_coords_xy,
        target_features,
        dx=dx,
        max_grid_size=max_grid_size,
        blur=blur,
        expand=expand,
        include_density=include_density,
    )
    print('Target rasterized with shape:', target.tensor.shape)

    return source, target
