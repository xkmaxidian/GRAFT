from typing import Optional, Any, Union

import torch
import numpy as np
from torch.nn.functional import grid_sample

from align.raster import RasterGrid


def execute_lddmm(
    source: RasterGrid,
    target: RasterGrid,
    A: Optional[np.ndarray] = None,
    num_iterations: int = 2000,
    a: float = 1.0,
    p: float = 2.0,
    expand: float = 1.0,
    nt: int = 3,
    epV: float = 1.0,
    sigmaM: float = 1.0,
    sigmaB: float = 1.0,
    sigmaR: float = 1e3,
    muB: Optional[np.ndarray] = None,
    update_cfl: Optional[float] = 0.25,
    max_update_norm: Optional[float] = None,
    max_velocity_cfl: Optional[float] = 1.0,
    max_velocity_norm: Optional[float] = None,
    return_cpu: bool = True,
    exclude_density_channel: bool = True,
) -> dict[str, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float64

    if A is None:
        A = np.eye(3, dtype=np.float64)

    source_tensor = source.tensor
    target_tensor = target.tensor
    if exclude_density_channel:
        if source_tensor.shape[0] <= 1 or target_tensor.shape[0] <= 1:
            raise ValueError("Cannot exclude density channel when tensor has <= 1 channel.")
        source_tensor = source_tensor[: -1]
        target_tensor = target_tensor[: -1]

    A_t = torch.as_tensor(A, dtype=dtype, device=device)
    I = torch.as_tensor(source_tensor, dtype=dtype, device=device)
    J = torch.as_tensor(target_tensor, dtype=dtype, device=device)
    _assert_finite("source tensor", I)
    _assert_finite("target tensor", J)
    _assert_finite("affine matrix", A_t)

    sigmaM_t = _positive_scalar("sigmaM", sigmaM, dtype, device)
    sigmaB_t = _positive_scalar("sigmaB", sigmaB, dtype, device)
    sigmaR_t = _positive_scalar("sigmaR", sigmaR, dtype, device)

    xI = [torch.as_tensor(axis, dtype=dtype, device=device) for axis in source._axes]
    xJ = [torch.as_tensor(axis, dtype=dtype, device=device) for axis in target._axes]
    XJ = torch.stack(torch.meshgrid(*xJ, indexing="ij"), -1)

    minv = torch.as_tensor([axis[0] for axis in xI], dtype=dtype, device=device)
    maxv = torch.as_tensor([axis[-1] for axis in xI], dtype=dtype, device=device)
    minv, maxv = ((minv + maxv) * 0.5 + 0.5 * torch.tensor([-1.0, 1.0], dtype=dtype, device=device)[..., None] *
                  (maxv - minv) * expand)
    xv = [torch.arange(m, M, a * 0.5, dtype=dtype, device=device) for m, M in zip(minv, maxv)]
    XV = torch.stack(torch.meshgrid(*xv, indexing="ij"), -1)

    # initialize velocity field
    v = torch.zeros((nt, XV.shape[0], XV.shape[1], XV.shape[2]), dtype=dtype, device=device, requires_grad=True)
    dv = torch.as_tensor([axis[1] - axis[0] for axis in xv], dtype=dtype, device=device)
    fv = [torch.arange(n, dtype=dtype, device=device) / n / d for n, d in zip(XV.shape, dv)]
    FV = torch.stack(torch.meshgrid(*fv, indexing="ij"), -1)
    LL = (1.0 + 2.0 * a ** 2 * torch.sum((1.0 - torch.cos(2.0 * np.pi * FV * dv)) / dv**2, -1)) ** (p * 2.0)
    K = 1.0 / LL
    DV = torch.prod(dv)
    min_dv = torch.min(dv)

    if max_update_norm is None and update_cfl is not None:
        max_update_norm_t = torch.as_tensor(float(update_cfl), dtype=dtype, device=device) * min_dv * nt
    elif max_update_norm is None:
        max_update_norm_t = None
    else:
        max_update_norm_t = torch.as_tensor(float(max_update_norm), dtype=dtype, device=device)
    if max_velocity_norm is None and max_velocity_cfl is not None:
        max_velocity_norm_t = torch.as_tensor(float(max_velocity_cfl), dtype=dtype, device=device) * min_dv * nt
    elif max_velocity_norm is None:
        max_velocity_norm_t = None
    else:
        max_velocity_norm_t = torch.as_tensor(float(max_velocity_norm), dtype=dtype, device=device)

    WM = torch.ones(J[0].shape, dtype=dtype, device=device) * 0.5
    WB = torch.ones(J[0].shape, dtype=dtype, device=device) * 0.5
    estimate_muB = muB is None
    if muB is not None:
        muB = torch.as_tensor(muB, dtype=dtype, device=device)

    Esave = []
    update_clip_count = 0
    velocity_clip_count = 0
    smallest_update_scale = 1.0

    for it in range(num_iterations):
        fAI = _transform_source_to_target(xv, v, A_t, xI, I, XJ)
        _assert_finite("transformed source image", fAI, iteration=it)
        EM = torch.sum((fAI - J) ** 2 * WM) / 2.0 / sigmaM_t.square()

        fft_v = torch.fft.fftn(v, dim=(1, 2))
        fft_power = fft_v.real.square() + fft_v.imag.square()
        ER = torch.sum(torch.sum(fft_power, dim=(0, -1)) * LL)
        ER = ER * DV / 2.0 / v.shape[1] / v.shape[2] / sigmaR_t.square()
        E = EM + ER
        _assert_finite("LDDMM energy", E, iteration=it)
        Esave.append([E.item(), EM.item(), ER.item()])
        E.backward()

        with torch.no_grad():
            _assert_finite("velocity gradient", v.grad, iteration=it)
            vgrad = torch.fft.ifftn(torch.fft.fftn(v.grad, dim=(1, 2)) * K[..., None], dim=(1, 2)).real
            _assert_finite("smoothed velocity gradient", vgrad, iteration=it)
            update = vgrad * epV
            _assert_finite("velocity update", update, iteration=it)

            if max_update_norm_t is not None:
                update_norm = _max_vector_norm(update)
                if update_norm > max_update_norm_t:
                    update_scale = (max_update_norm_t / update_norm).item()
                    update.mul_(update_scale)
                    update_clip_count += 1
                    smallest_update_scale = min(smallest_update_scale, float(update_scale))

            v -= update
            _assert_finite("velocity field", v, iteration=it)

            if max_velocity_norm_t is not None:
                velocity_norm = _max_vector_norm(v)
                if velocity_norm > max_velocity_norm_t:
                    _clamp_vector_norm_(v, max_velocity_norm_t)
                    velocity_clip_count += 1

            v.grad.zero_()

        if it % 10 == 0:
            with torch.no_grad():
                if estimate_muB:
                    muB = torch.sum(WB * J, dim=(-1, -2)) / torch.clamp(torch.sum(WB), min=torch.finfo(dtype).eps)

                if it >= 50:
                    W = torch.stack((WM, WB))
                    pi = torch.sum(W, dim=(1, 2))
                    pi += torch.clamp(torch.max(pi) * 1e-6, min=torch.finfo(dtype).tiny)
                    pi /= torch.sum(pi)

                    log_W = _log_overlap_posteriors(fAI, J, muB, pi, sigmaM_t, sigmaB_t)
                    post = torch.softmax(log_W, dim=0)
                    posterior_eps = torch.as_tensor(1e-6, dtype=dtype, device=device)
                    post = torch.clamp(post, min=posterior_eps, max=1.0 - posterior_eps)
                    post /= torch.sum(post, dim=0, keepdim=True)
                    WM, WB = post[0], post[1]
                    _assert_finite("overlap posterior WM", WM, iteration=it)
                    _assert_finite("background posterior WB", WB, iteration=it)
        if it % 500 == 0 or it == num_iterations - 1:
            print(f"{it} of {num_iterations}")

    with torch.no_grad():
        v_detached = v.clone().detach()
        diagnostics = {
            "v_rms": float(torch.sqrt(torch.mean(v_detached.square())).detach().cpu()),
            "v_abs_max": float(torch.max(torch.abs(v_detached)).detach().cpu()),
            "energy_start": float(Esave[0][0]) if Esave else np.nan,
            "energy_end": float(Esave[-1][0]) if Esave else np.nan,
            "matching_energy_start": float(Esave[0][1]) if Esave else np.nan,
            "matching_energy_end": float(Esave[-1][1]) if Esave else np.nan,
            "regularization_energy_end": float(Esave[-1][2]) if Esave else np.nan,
            "WM_mean": float(torch.mean(WM).detach().cpu()),
            "WB_mean": float(torch.mean(WB).detach().cpu()),
            "update_cfl": None if update_cfl is None else float(update_cfl),
            "max_update_norm": None if max_update_norm_t is None else float(max_update_norm_t.detach().cpu()),
            "max_velocity_cfl": None if max_velocity_cfl is None else float(max_velocity_cfl),
            "max_velocity_norm": None if max_velocity_norm_t is None else float(max_velocity_norm_t.detach().cpu()),
            "update_clip_count": int(update_clip_count),
            "velocity_clip_count": int(velocity_clip_count),
            "smallest_update_scale": float(smallest_update_scale),
        }
    result = {
        "v": v_detached,
        "xv": xv,
        "A": A_t.detach(),
        "E": Esave,
        "WM": WM.clone().detach(),
        "WB": WB.clone().detach(),
        "diagnostics": diagnostics,
    }
    return _to_cpu(result) if return_cpu else result


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, list):
        return [_to_cpu(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    return obj


def _positive_scalar(name: str, value: float, dtype: torch.dtype, device: str) -> torch.Tensor:
    scalar = torch.as_tensor(float(value), dtype=dtype, device=device)
    eps = torch.finfo(dtype).eps
    if not torch.isfinite(scalar).item() or scalar.item() <= eps:
        raise ValueError(f"{name} must be a finite positive scalar, got {value!r}.")
    return scalar


def _assert_finite(name: str, tensor: torch.Tensor, iteration: Optional[int] = None) -> None:
    if torch.isfinite(tensor).all().item():
        return
    where = "" if iteration is None else f" at iteration {iteration}"
    raise FloatingPointError(f"Non-finite values detected in {name}{where}.")


def _log_overlap_posteriors(
    fAI: torch.Tensor,
    J: torch.Tensor,
    muB: torch.Tensor,
    pi: torch.Tensor,
    sigmaM: torch.Tensor,
    sigmaB: torch.Tensor,
) -> torch.Tensor:
    """Compute overlap/background posteriors in log-space to avoid 0/0 underflow."""
    dtype = J.dtype
    tiny = torch.finfo(dtype).tiny
    channels = J.shape[0]

    sigmaM2 = sigmaM.square()
    sigmaB2 = sigmaB.square()
    log2pi = torch.as_tensor(np.log(2.0 * np.pi), dtype=dtype, device=J.device)

    log_norm_m = -0.5 * channels * (log2pi + torch.log(sigmaM2))
    log_norm_b = -0.5 * channels * (log2pi + torch.log(sigmaB2))
    log_pi = torch.log(torch.clamp(pi, min=tiny))

    dist_m = torch.sum((fAI - J).square(), dim=0)
    dist_b = torch.sum((muB[..., None, None] - J).square(), dim=0)

    log_m = log_pi[0] + log_norm_m - dist_m / (2.0 * sigmaM2)
    log_b = log_pi[1] + log_norm_b - dist_b / (2.0 * sigmaB2)
    return torch.stack((log_m, log_b), dim=0)


def _transform_source_to_target(xv, v, A, xI, I, XJ):
    phii = _build_transform(xv, v, A, XJ, forward=False)
    phiI = _interp(xI, I, phii.permute(2, 0, 1), padding_mode="border")
    return phiI


def _build_transform(xv, v, A, XJ, forward=False):
    A = torch.as_tensor(A, dtype=v.dtype, device=v.device)
    Xs = XJ.clone().detach().to(device=v.device, dtype=v.dtype)
    nt = v.shape[0]
    if forward:
        for t in range(nt):
            Xs += _interp(xv, v[t].permute(2, 0, 1), Xs.permute(2, 0, 1)).permute(1, 2, 0) / nt
        Xs = (A[:2, :2] @ Xs[..., None])[..., 0] + A[:2, -1]
    else:
        Ai = torch.linalg.inv(A)
        Xs = (Ai[:2, :2] @ Xs[..., None])[..., 0] + Ai[:2, -1]
        for t in range(nt - 1, -1, -1):
            Xs += _interp(xv, -v[t].permute(2, 0, 1), Xs.permute(2, 0, 1)).permute(1, 2, 0) / nt
    return Xs


def _interp(x, image, points, **kwargs):
    x = [torch.as_tensor(axis, dtype=image.dtype, device=image.device) for axis in x]
    points = points.clone()
    for axis in range(2):
        points[axis] -= x[axis][0]
        points[axis] /= torch.clamp(x[axis][-1] - x[axis][0], min=torch.finfo(image.dtype).eps)
    points = points * 2.0 - 1.0
    return grid_sample(image[None], points.flip(0).permute(1, 2, 0)[None], align_corners=True, **kwargs)[0]


def _max_vector_norm(field: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(field, dim=-1).max()


def _clamp_vector_norm_(field: torch.Tensor, max_norm: Union[torch.Tensor, float]) -> None:
    eps = torch.finfo(field.dtype).eps
    max_norm = torch.as_tensor(max_norm, dtype=field.dtype, device=field.device)
    norm = torch.linalg.norm(field, dim=-1, keepdim=True)
    scale = torch.clamp(max_norm / torch.clamp(norm, min=eps), max=1.0)
    field.mul_(scale)
