import torch
import torch.nn.functional as F
import numpy as np


def compute_sigma(H):
    dists = torch.pdist(H)
    sigma = dists.median() / 2
    return sigma.detach()


def GaussianMatrix(X, Y, sigma, if_use_cdist=False, median_sigma=False):
    if not if_use_cdist:
        size1 = X.size()
        size2 = Y.size()
        G = (X * X).sum(-1)
        H = (Y * Y).sum(-1)
        Q = G.unsqueeze(-1).repeat(1, size2[0])
        R = H.unsqueeze(-1).T.repeat(size1[0], 1)
        H = Q + R - 2 * X @ (Y.T)
        H = H.clamp_min(0)
    else:
        H = torch.cdist(X, Y, p=2) ** 2

    if sigma > 0:
        H = torch.exp(-H / 2 / sigma**2)
    else:
        if median_sigma:
            sigma = compute_sigma(H)
            H = torch.exp(-H / 2 / sigma / 2)
        else:
            sigma = H.mean().detach()
            H = torch.exp(-H / sigma)
    return H


def CS(x1, x2, sigma=10, if_use_cdist=False, median_sigma=False):
    K1 = GaussianMatrix(x1, x1, sigma, if_use_cdist, median_sigma)
    K2 = GaussianMatrix(x2, x2, sigma, if_use_cdist, median_sigma)

    K12 = GaussianMatrix(x1, x2, sigma, if_use_cdist, median_sigma)

    dim1 = K1.shape[0]
    self_term1 = K1.sum() / (dim1**2)

    dim2 = K2.shape[0]
    self_term2 = K2.sum() / (dim2**2)

    cross_term = K12.sum() / (dim1 * dim2)

    eps = 1e-30
    cross_term = cross_term.clamp_min(eps)
    self_term1 = self_term1.clamp_min(eps)
    self_term2 = self_term2.clamp_min(eps)

    cs = -2 * torch.log(cross_term) + torch.log(self_term1) + torch.log(self_term2)

    return cs


def l2(A, A_c):
    return torch.dist(A, A_c, p=2)


def cosine_similarity(A, A_c):
    if len(A.shape) > 2:
        A = A.flatten(start_dim=1)
        A_c = A_c.flatten(start_dim=1)
    cossim = F.cosine_similarity(A, A_c)
    absvals = torch.abs(cossim)
    res = 1 - absvals
    return res.mean()


def KL_div(A, A_c):
    if len(A.shape) > 2:
        A = A.flatten(start_dim=1)
        A_c = A_c.flatten(start_dim=1)
    return F.kl_div(
        F.log_softmax(A, dim=1), F.softmax(A_c, dim=1), reduction="batchmean"
    )


_ADAPT_MAX_ROWS = 4096


def _coupled_subsample(A, A_c, max_rows=_ADAPT_MAX_ROWS):
    """Random row subsample applied with the same index to A and A_c so pairs
    stay aligned across the (uncompressed, compressed) split."""
    if A.shape[0] <= max_rows:
        return A, A_c
    idx = torch.randperm(A.shape[0], device=A.device)[:max_rows]
    return A[idx], A_c[idx]


def _median_sigma(A, A_c, fallback=1.0):
    """Median pairwise distance over rows of A ∪ A_c, clamped >0.
    Returns the bandwidth to use for a Gaussian kernel on this data."""
    with torch.no_grad():
        combined = torch.cat([A, A_c], dim=0)
        if combined.shape[0] < 2:
            return fallback
        dists = torch.pdist(combined)
        if dists.numel() == 0:
            return fallback
        sigma = (dists.median() / 2).item()
        return max(sigma, 1e-12)


def CS_div(A, A_c):
    """CS divergence with median-pairwise-distance bandwidth."""
    if len(A.shape) > 2:
        A = A.flatten(start_dim=1)
        A_c = A_c.flatten(start_dim=1)
    A, A_c = _coupled_subsample(A, A_c)
    sigma = _median_sigma(A, A_c)
    return CS(A, A_c, sigma=sigma)


def MMD(A, A_c):
    """MMD with RBF bandwidths set as multiples of the median squared pairwise
    distance over A ∪ A_c."""
    if len(A.shape) > 2:
        A = A.flatten(start_dim=1)
        A_c = A_c.flatten(start_dim=1)

    A, A_c = _coupled_subsample(A, A_c)

    xx = torch.mm(A, A.t())
    yy = torch.mm(A_c, A_c.t())
    zz = torch.mm(A, A_c.t())
    rx = xx.diag().unsqueeze(0).expand_as(xx)
    ry = yy.diag().unsqueeze(0).expand_as(yy)
    dxx = rx.t() + rx - 2.0 * xx
    dyy = ry.t() + ry - 2.0 * yy
    dxy = rx.t() + ry - 2.0 * zz

    with torch.no_grad():
        all_d = torch.cat([dxx.flatten(), dyy.flatten(), dxy.flatten()])
        all_d = all_d[all_d > 0]
        if all_d.numel() == 0:
            return torch.tensor(0.0, device=A.device, dtype=A.dtype)
        median_d2 = all_d.median().clamp(min=1e-12).item()

    XX = torch.zeros_like(xx)
    YY = torch.zeros_like(yy)
    XY = torch.zeros_like(zz)
    for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
        a2 = median_d2 * mult
        XX += torch.exp(-0.5 * dxx / a2)
        YY += torch.exp(-0.5 * dyy / a2)
        XY += torch.exp(-0.5 * dxy / a2)

    return torch.mean(XX + YY - 2.0 * XY)


distance = {
    "L2Norm": l2,
    "CosSim": cosine_similarity,
    "KLDiv": KL_div,
    "CSDiv": CS_div,
    "MMD": MMD,
}
