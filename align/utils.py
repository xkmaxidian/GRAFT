import torch
import anndata as ad
import numpy as np
from torch.nn.functional import grid_sample


def build_transform(xv, v, A, XJ, forward=False):
    A = torch.as_tensor(A, device=v.device)
    # if it is already in meshgrid form we just need to make sure it is a tensor
    # need meshgrid
    XJ = XJ.clone().detach().to(device=v.device)

    if forward:
        Xs = torch.clone(XJ)
        nt = v.shape[0]
        for t in range(nt):
            Xs = Xs + interp(xv, v[t].permute(2, 0, 1), Xs.permute(2, 0, 1)).permute(1, 2, 0) / nt
        Xs = (A[:2, :2] @ Xs[..., None])[..., 0] + A[:2, -1]
    else:
        Ai = torch.linalg.inv(A)
        # transform sample points
        Xs = (Ai[:-1, :-1] @ XJ[..., None])[..., 0] + Ai[:-1, -1]
        # now diffeo, not semilagrange here
        nt = v.shape[0]
        for t in range(nt - 1, -1, -1):
            Xs = Xs + interp(xv, -v[t].permute(2, 0, 1), Xs.permute(2, 0, 1)).permute(1, 2, 0) / nt

    return Xs


def interp(x, I, phii, **kwargs):
    # convert to tensor
    x = [torch.as_tensor(xi) for xi in x]
    I = torch.as_tensor(I)

    if isinstance(phii, torch.Tensor):
        phii = torch.clone(phii)
    else:
        phii = torch.tensor(phii)

    for i in range(2):
        phii[i] -= x[i][0]
        phii[i] /= x[i][-1] - x[i][0]
    phii *= 2.0
    phii -= 1.0

    out = grid_sample(I[None], phii.flip(0).permute((1, 2, 0))[None], align_corners=True, **kwargs)
    return out[0]


def transform_image_source_to_target(xv, v, A, xI, I, XJ):
    phii = build_transform(xv, v, A, XJ, forward=False)
    phiI = interp(xI, I, phii.permute(2, 0, 1), padding_mode="border")
    return phiI


def partial_cut(adata, percentage, axis='x', is_lower=True):
    assert 0 < percentage < 1, "Percentage must be between 0 and 1"
    assert axis in ['x', 'y'], "Axis must be 'x' or 'y'"

    coord = 0 if axis == 'x' else 1
    values = adata.obsm['spatial'][:, coord]

    if is_lower:
        threshold = np.percentile(values, percentage * 100)
        selected_indices = np.where(values <= threshold)[0]
    else:
        threshold = np.percentile(values, 100 - percentage * 100)
        selected_indices = np.where(values >= threshold)[0]

    filtered_data = adata[selected_indices]
    filtered_anndata = ad.AnnData(
        X=filtered_data.X,
        obs=filtered_data.obs.copy(),
        var=filtered_data.var.copy(),
        uns=filtered_data.uns.copy(),
    )
    filtered_anndata.obsm['spatial'] = adata.obsm['spatial'][selected_indices]

    return filtered_anndata
