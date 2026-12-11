"""
Module for performing coherent point drift
"""

from typing import Optional, Protocol, Sequence

import numpy as np
import scipy.linalg as la
import scipy.spatial.distance as dist
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from ..transform import apply_transform
from ..utils import estimate_var

epsilon = 1e-7


class Callback(Protocol):
    """
    Callback idea shamelessly stolen from pycpd.
    """

    def __call__(
        self,
        target: NDArray[np.floating],
        transformed: NDArray[np.floating],
        iteration: int,
        err: float,
    ): ...


def dummy_callback(target, transformed, iteration, err):
    return


def compute_P(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
    var: NDArray[np.floating],
    w: float,
) -> NDArray[np.floating]:
    """
    Compute the probability matrix between two point clouds.

    Parameters
    ----------
    source : NDArray[np.floating]
        A (nsrcpoints, ndim) array of transformed source points.
    target : NDArray[np.floating]
        A (ntrgpoints, ndim) array of target points.
    var : NDArray[np.floating]
        A (ndim,) array of positive variances.
    w : float
        Weight of the uniform outlier distribution, in [0, 1).

    Returns
    -------
    P : NDArray[np.floating]
        A (nsrcpoints, ntrgpoints) probability matrix.
        Columns sum to at most one when w > 0.
    """
    nsrc, ndim = source.shape
    ntrg = len(target)
    if nsrc == 0 or ntrg == 0:
        raise ValueError("Point clouds cannot be empty")
    if not 0 <= w < 1:
        raise ValueError("w must be in [0, 1)")
    var = np.asarray(var, dtype=float)
    if var.shape != (ndim,) or not np.all(np.isfinite(var)) or np.any(var <= 0):
        raise ValueError("var must contain one positive finite value per dimension")

    sq_dist = dist.cdist(
        source / np.sqrt(var),
        target / np.sqrt(var),
        metric="sqeuclidean",
    )
    log_gaussians = -0.5 * sq_dist
    if w > 0:
        log_uniform = (
            np.log(w / (1 - w))
            + np.log(nsrc / ntrg)
            + 0.5 * (ndim * np.log(2 * np.pi) + np.sum(np.log(var)))
        )
        log_norm = logsumexp(
            np.vstack((log_gaussians, np.full((1, ntrg), log_uniform))),
            axis=0,
        )
    else:
        log_norm = logsumexp(log_gaussians, axis=0)
    return np.exp(log_gaussians - log_norm)


def solve_transform(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
    P: NDArray[np.floating],
    dim_groups: Sequence[NDArray[np.int_]],
    cur_var: NDArray[np.floating],
    method: str = "affine",
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating], float]:
    """
    Solve for the transformation at each iteration of CPD.

    Parameters
    ----------
    source : NDArray[np.floating]
        A (nsrcpoints, ndim) array of source points.
    target : NDArray[np.floating]
        A (ntrgpoints, ndim) array of target points.
    P : NDArray[np.floating]
        A (nsrcpoints, ntrgpoints) correspondence probability matrix.
    dim_groups : Sequence[NDArray[np.int_]]
        Groups of dimensions to transform together.
    cur_var : NDArray[np.floating]
        A (ndim,) array of current variances. Each transformed group
        is assumed to have a common variance.
    method : str, default: 'affine'
        Transformation type: 'affine' or 'rigid'.

    Returns
    -------
    transform : NDArray[np.floating]
        Transformation matrix for dst = src@transform + shift.
    shift : NDArray[np.floating]
        Shift applied after the transformation.
    var : NDArray[np.floating]
        Updated variances.
    err : float
        Expected negative log likelihood, up to constant terms.
    """
    ndim = source.shape[1]
    if method not in ("rigid", "affine"):
        raise ValueError(f"Invalid method: {method}")
    if (
        P.shape != (len(source), len(target))
        or not np.all(np.isfinite(P))
        or np.any(P < 0)
    ):
        raise ValueError("Invalid probability matrix")
    N_P = float(np.sum(P))
    if N_P < epsilon:
        raise ValueError("Insufficient correspondence probability mass")

    p_src = np.sum(P, axis=1)
    p_trg = np.sum(P, axis=0)
    mu_src = (p_src @ source) / N_P
    mu_trg = (p_trg @ target) / N_P
    src_hat = source - mu_src
    trg_hat = target - mu_trg

    transform = np.eye(ndim)
    shift = np.zeros(ndim)
    new_var = cur_var.copy()
    err = 0.0

    for dim_group in dim_groups:
        src = src_hat[:, dim_group]
        trg = trg_hat[:, dim_group]
        mu_s = mu_src[dim_group]
        mu_t = mu_trg[dim_group]
        all_mul = trg.T @ P.T @ src
        src_mul = src.T @ (p_src[:, None] * src)

        if method == "affine":
            tfm = la.lstsq(src_mul, all_mul.T, check_finite=False)[0]
        else:
            U, _, Vh = la.svd(all_mul, full_matrices=False)
            corr = np.eye(len(dim_group))
            corr[-1, -1] = la.det(U @ Vh)
            tfm = Vh.T @ corr @ U.T

        sft = mu_t - mu_s @ tfm
        transform[np.ix_(dim_group, dim_group)] = tfm
        shift[dim_group] = sft

        trc_src = np.trace(tfm.T @ src_mul @ tfm)
        trc_trg = np.sum(p_trg * np.sum(trg**2, axis=1))
        trc_cross = np.trace(all_mul @ tfm)
        residual = max(float(trc_trg - 2 * trc_cross + trc_src), 0.0)
        group_var = float(cur_var[dim_group][0])
        new_var[dim_group] = residual / (N_P * len(dim_group))
        err += residual / (2 * group_var) + 0.5 * N_P * len(dim_group) * np.log(
            group_var
        )
    return transform, shift, new_var, float(err)


def joint_cpd(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
    dim_groups: Optional[Sequence[Sequence[int] | NDArray[np.int_]]] = None,
    w: float = 0.0,
    eps: float = 1e-3,
    max_iters: int = 500,
    callback: Callback = dummy_callback,
    method: str = "affine",
    min_var: float = 0.25,
) -> tuple[
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    """
    Compute joint CPD.

    This allows groups of dimensions to be transformed separately while
    using a jointly computed correspondence probability matrix.

    Parameters
    ----------
    source : NDArray[np.floating]
        A (nsrcpoints, ndim) array of source points.
    target : NDArray[np.floating]
        A (ntrgpoints, ndim) array of target points.
    dim_groups : Optional[Sequence[Sequence[int] | NDArray[np.int_]]]
        Groups of dimensions to transform together. If None all dimensions
        are transformed together.
    w : float, default: 0.0
        Uniform outlier weight, in [0, 1).
    eps : float, default: 1e-3
        Convergence tolerance for transformation and variance changes.
    max_iters : int, default: 500
        Maximum number of iterations.
    callback : Callback, default: dummy_callback
        Function called once per iteration.
    method : str, default: 'affine'
        Transformation type: 'affine' or 'rigid'.
    min_var : float, default: 0.25
        Minimum variance per dimension.

    Returns
    -------
    transform : NDArray[np.floating]
        Transformation matrix.
    shift : NDArray[np.floating]
        Shift applied after the transformation.
    transformed : NDArray[np.floating]
        Source points transformed using the final transformation.
    P : NDArray[np.floating]
        Final correspondence probability matrix.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("Source and target must be 2D arrays with the same ndim")
    if (
        not len(source)
        or not len(target)
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Source and target must contain finite points")
    if min_var <= 0 or eps <= 0 or max_iters < 1:
        raise ValueError("Invalid convergence or variance parameters")
    ndim = source.shape[1]
    if dim_groups is None:
        dim_groups = [np.arange(ndim)]
    else:
        dims_flat = np.concatenate(dim_groups)
        dims_bad = dims_flat[(dims_flat < 0) | (dims_flat >= ndim)]
        if len(dims_bad):
            raise ValueError(f"Invalid dimensions in dim_groups: {dims_bad}")
        dims_uniq, counts = np.unique(dims_flat, return_counts=True)
        repeats = dims_uniq[counts > 1]
        if len(repeats):
            raise ValueError(f"Repeated dimensions in dim_groups: {repeats}")
        dim_groups = [np.array(group, dtype=int) for group in dim_groups]

    var = np.maximum(
        np.asarray(estimate_var(source, target, dim_groups), dtype=float), min_var
    )
    transform = np.eye(ndim)
    shift = np.zeros(ndim)
    for i in range(max_iters):
        old_transform = transform.copy()
        old_shift = shift.copy()
        old_var = var.copy()
        transformed = apply_transform(source, transform, shift)
        P = compute_P(transformed, target, var, w)
        transform, shift, var, err = solve_transform(
            source, target, P, dim_groups, var, method
        )
        var = np.maximum(var, min_var)
        callback(target, apply_transform(source, transform, shift), i, err)
        if (
            np.linalg.norm(transform - old_transform) < eps
            and np.linalg.norm(shift - old_shift) < eps
            and np.linalg.norm(var - old_var) < eps
        ):
            break
    transformed = apply_transform(source, transform, shift)
    P = compute_P(transformed, target, var, w)
    return transform, shift, transformed, P


def cpd(
    source: NDArray[np.floating],
    target: NDArray[np.floating],
    w: float = 0.0,
    eps: float = 1e-10,
    max_iters: int = 500,
    callback: Callback = dummy_callback,
    method: str = "affine",
    min_var: float = 0.25,
) -> tuple[
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    """
    Compute CPD with all dimensions in one group.

    See https://arxiv.org/abs/0905.2635 for the base CPD algorithm.
    """
    return joint_cpd(
        source=source,
        target=target,
        dim_groups=None,
        w=w,
        eps=eps,
        max_iters=max_iters,
        callback=callback,
        method=method,
        min_var=min_var,
    )


def match_probabilities(
    P: NDArray[np.floating],
    min_probability: float = 0.1,
    min_inlier_probability: float = 0.01,
) -> tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.floating]]:
    """
    Get one-to-one correspondences from the CPD probability matrix.

    Parameters
    ----------
    P : NDArray[np.floating]
        A (nsrcpoints, ntrgpoints) probability matrix.
    min_probability : float, default: 0.1
        Minimum conditional correspondence probability.
    min_inlier_probability : float, default: 0.01
        Minimum probability that a target is not an outlier.

    Returns
    -------
    src_idx : NDArray[np.int_]
        Matched source indices.
    dst_idx : NDArray[np.int_]
        Matched target indices.
    probabilities : NDArray[np.floating]
        Conditional probabilities of accepted matches.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or not np.isfinite(P).all() or np.any(P < 0):
        raise ValueError("P must be a finite, nonnegative 2D array")
    if not 0 < min_probability < 1 or not 0 <= min_inlier_probability <= 1:
        raise ValueError("Invalid probability thresholds")
    n_src, n_dst = P.shape
    if not n_src or not n_dst:
        return (
            np.array([], dtype=int),
            np.array([], dtype=int),
            np.array([], dtype=float),
        )

    inlier_probability = P.sum(axis=0)
    conditional = np.divide(
        P,
        inlier_probability[None, :],
        out=np.zeros_like(P),
        where=inlier_probability[None, :] > 1e-15,
    )
    allowed = (conditional >= min_probability) * (
        inlier_probability[None, :] >= min_inlier_probability
    )
    unmatched_cost = -np.log(min_probability)
    cost = np.full((n_src, n_dst + n_src), unmatched_cost)
    cost[:, :n_dst] = np.where(
        allowed, -np.log(np.clip(conditional, 1e-300, 1.0)), unmatched_cost + 100
    )
    src_idx, dst_idx = linear_sum_assignment(cost)
    valid = dst_idx < n_dst
    src_idx, dst_idx = src_idx[valid], dst_idx[valid]
    valid = allowed[src_idx, dst_idx]
    src_idx, dst_idx = src_idx[valid], dst_idx[valid]
    return src_idx, dst_idx, conditional[src_idx, dst_idx]
