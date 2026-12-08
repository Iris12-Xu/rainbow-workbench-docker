"""以焦散对齐的条件质量为训练目标的单隐层神经网络。"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


MASS_SHAPE = (4, 2, 1024)
_KINDS = ("linear", "monotone")
_VERSION = 1


def _layers(parameters, width, rank):
    return (
        parameters[:width],
        parameters[width:2 * width],
        parameters[2 * width:-rank].reshape(width, rank),
        parameters[-rank:],
    )


def _loss_and_gradient(parameters, inputs, targets, width, regularization):
    slopes, centers, weights, intercept = _layers(parameters, width, targets.shape[1])
    hidden = np.tanh(inputs * slopes + centers)
    residual = hidden @ weights + intercept - targets
    scaled_residual = residual / residual.size
    loss = 0.5 * (np.sum(residual * scaled_residual) + regularization * np.sum(weights**2))
    backprop = (scaled_residual @ weights.T) * (1.0 - hidden**2)
    gradient = np.concatenate((
        np.sum(backprop * inputs, axis=0),
        np.sum(backprop, axis=0),
        (hidden.T @ scaled_residual + regularization * weights).ravel(),
        np.sum(scaled_residual, axis=0),
    ))
    return float(loss), gradient


@dataclass(frozen=True)
class RadialMLP:
    """在给定折射率线上预测各阶和偏振分量的条件角箱质量。"""

    kind: str
    index_bounds: np.ndarray
    mean: np.ndarray
    basis: np.ndarray
    scales: np.ndarray
    parameters: np.ndarray
    width: int
    fit_info: dict

    def __post_init__(self):
        dimension = int(np.prod(MASS_SHAPE))
        rank = self.scales.size
        if (self.kind not in _KINDS or self.index_bounds.shape != (2,)
                or not 1 < self.index_bounds[0] < self.index_bounds[1] < 2
                or self.mean.shape != (dimension,) or self.basis.shape != (rank, dimension)
                or self.scales.shape != (rank,) or rank < 1 or np.any(self.scales <= 0)
                or self.width < 1 or self.parameters.shape != (2 * self.width + (self.width + 1) * rank,)
                or not all(np.isfinite(value).all() for value in (
                    self.index_bounds, self.mean, self.basis, self.scales, self.parameters))):
            raise ValueError("径向代理模型的参数或维度无效")

    def mass(self, m):
        """返回 [虹级, S/P, q 箱]。超出训练区间时拒绝查询。"""
        value = np.asarray(m, dtype=float)
        lo, hi = self.index_bounds
        if value.ndim != 0 or not lo <= value <= hi:
            raise ValueError("查询折射率超出代理训练区间或不是标量")
        location = 2.0 * (value - lo) / (hi - lo) - 1.0
        slopes, centers, weights, intercept = _layers(self.parameters, self.width, self.scales.size)
        hidden = np.tanh(location * slopes + centers)
        latent = (hidden @ weights + intercept) * self.scales
        prediction = (self.mean + np.einsum("i,ij->j", latent, self.basis)).reshape(MASS_SHAPE)
        if self.kind == "monotone":
            # 平方后为非负角箱质量，逐通道归一化使累加所得 CDF 单调且终点为 1。
            np.square(prediction, out=prediction)
            totals = prediction.sum(axis=-1, keepdims=True)
            if not np.isfinite(totals).all() or np.any(totals <= 0.0):
                raise FloatingPointError("代理输出无法归一化为条件谱")
            prediction /= totals
        elif not np.isfinite(prediction).all():
            raise FloatingPointError("代理输出包含非有限值")
        return prediction

    def save(self, path):
        """保存推理所需的数值数组与优化状态。"""
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream, schema_version=_VERSION, kind=self.kind, index_bounds=self.index_bounds,
                mean=self.mean, basis=self.basis, scales=self.scales, parameters=self.parameters,
                width=self.width, fit_info=json.dumps(self.fit_info, ensure_ascii=False, allow_nan=False),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["schema_version"]) != _VERSION:
                raise ValueError("径向代理模型版本不受支持")
            return cls(
                str(saved["kind"]), saved["index_bounds"], saved["mean"], saved["basis"], saved["scales"],
                saved["parameters"], int(saved["width"]), json.loads(str(saved["fit_info"])),
            )


def fit(indices, masses, *, kind, rank=16, width=24, seed=20261201, maxiter=600):
    """仅从训练集拟合 PCA 和 tanh 神经网络，使用解析梯度的 L-BFGS-B。"""
    indices = np.asarray(indices, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if (indices.ndim != 1 or indices.size < 2 or not np.isfinite(indices).all()
            or not 1 < indices[0] < indices[-1] < 2 or np.any(np.diff(indices) <= 0.0)):
        raise ValueError("训练折射率必须是 (1, 2) 内严格递增的数组")
    if (masses.shape != (indices.size, *MASS_SHAPE) or not np.isfinite(masses).all()
            or np.any(masses < 0.0) or not np.allclose(masses.sum(axis=-1), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("训练质量需要非负、有限，且每个虹级和偏振通道独立归一化")
    if (kind not in _KINDS or type(rank) is not int or rank < 1 or type(width) is not int or width < 1
            or type(seed) is not int or seed < 0 or type(maxiter) is not int or maxiter < 1):
        raise ValueError("代理表征、网络宽度、PCA 阶数、种子或优化预算无效")

    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError("训练径向代理需要 SciPy") from exc

    samples = masses.reshape(indices.size, -1)
    if kind == "monotone":
        samples = np.sqrt(samples)
    mean = samples.mean(axis=0)
    centered = samples - mean
    _, singular_values, modes = np.linalg.svd(centered, full_matrices=False)
    tolerance = singular_values[0] * np.finfo(float).eps * max(centered.shape)
    retained = min(rank, max(1, int(np.count_nonzero(singular_values > tolerance))))
    basis = modes[:retained].copy()
    scores = centered @ basis.T
    rms = np.sqrt(np.mean(scores**2, axis=0))
    # 给低能量模态设定缩放下限，避免白化后主导拟合。
    scales = np.maximum(rms, max(float(rms.max()) * 1e-3, np.finfo(float).eps))
    targets = scores / scales
    lo, hi = float(indices[0]), float(indices[-1])
    inputs = (2.0 * (indices - lo) / (hi - lo) - 1.0)[:, None]

    rng = np.random.default_rng(seed)
    slopes = rng.uniform(0.75, 3.0, size=width)
    centers = -slopes * np.linspace(-1.15, 1.15, width)
    regularization = 1e-8
    # 固定初始隐层，以岭回归初始化最后一层。然后联合训练两层及其偏置。
    linear_design = np.column_stack((np.tanh(inputs * slopes + centers), np.ones(indices.size)))
    ridge = np.sqrt(regularization * targets.size) * np.eye(width + 1)[:width]
    linear_parameters, *_ = np.linalg.lstsq(
        np.vstack((linear_design, ridge)),
        np.vstack((targets, np.zeros((width, retained)))), rcond=None,
    )
    initial = np.concatenate((slopes, centers, linear_parameters.ravel()))
    objective_args = (inputs, targets, width, regularization)
    initial_loss, _ = _loss_and_gradient(initial, *objective_args)
    result = minimize(
        _loss_and_gradient, initial, args=objective_args, method="L-BFGS-B", jac=True,
        options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-8, "maxls": 40},
    )
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun) or not np.isfinite(result.jac).all():
        raise FloatingPointError("径向代理优化产生了非有限值")
    variance = float(np.sum(singular_values**2))
    retained_variance = float(np.sum(singular_values[:retained]**2)) / variance if variance else 1.0
    fit_info = {
        "kind": kind, "width": width, "rank_requested": rank, "rank_retained": retained, "seed": seed,
        "training_count": int(indices.size), "index_bounds": [lo, hi], "retained_variance_fraction": retained_variance,
        "optimizer": {
            "name": "scipy.optimize.minimize L-BFGS-B", "maximum_iterations": maxiter,
            "success": bool(result.success), "status": int(result.status), "message": str(result.message),
            "iterations": int(result.nit), "function_evaluations": int(result.nfev),
            "initial_objective": initial_loss, "objective": float(result.fun),
            "gradient_max_abs": float(np.max(np.abs(result.jac))), "ridge_coefficient": regularization,
        },
    }
    return RadialMLP(kind, np.array([lo, hi]), mean, basis, scales, result.x, width, fit_info)
