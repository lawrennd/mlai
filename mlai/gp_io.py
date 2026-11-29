"""
Gaussian Process Model Interchange (gp-scuderia wire format 0.1).

Provides load, save, and execution support for ``mlai.GP`` and
``mlai.SparseGP`` models using the framework-neutral gp-scuderia YAML/JSON
wire format (schema_version ``"0.1"``).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

from .gaussian_processes import (
    GP,
    Kernel,
    add_cov,
    bias_cov,
    eq_cov,
    exponentiated_quadratic,
    linear_cov,
    matern32_cov,
    matern52_cov,
    prod_cov,
)
from .sparse_gp import SparseGP

__all__ = [
    "gp_to_wire",
    "gp_from_wire",
    "save_gp",
    "load_gp",
    "run_gp",
]

SCHEMA_VERSION = "0.1"

_WIRE_TO_FUNC = {
    "kern.rbf": eq_cov,
    "kern.matern32": matern32_cov,
    "kern.matern52": matern52_cov,
    "kern.bias": bias_cov,
    "kern.linear": linear_cov,
    "kern.add": add_cov,
    "kern.prod": prod_cov,
}

_FUNC_TO_WIRE = {
    eq_cov: "kern.rbf",
    exponentiated_quadratic: "kern.rbf",
    matern32_cov: "kern.matern32",
    matern52_cov: "kern.matern52",
    bias_cov: "kern.bias",
    linear_cov: "kern.linear",
    add_cov: "kern.add",
    prod_cov: "kern.prod",
}

_LENGTHSCALE_KERNELS = {"kern.rbf", "kern.matern32", "kern.matern52"}


def _active_dims_wrapper(func, active_dims):
    """Wrap a pointwise covariance function to slice inputs by active_dims."""
    dims = list(active_dims)

    def wrapped(x, x_prime, **kwargs):
        return func(np.asarray(x)[dims], np.asarray(x_prime)[dims], **kwargs)

    wrapped._base_func = func
    wrapped._active_dims = dims
    return wrapped


def _kernel_from_wire(node: dict[str, Any], input_dim: int) -> tuple[Any, dict[str, Any]]:
    """Convert a wire kernel node to ``(function, kwargs)`` for ``mlai.Kernel``."""
    ktype = node["type"]
    if ktype not in _WIRE_TO_FUNC:
        raise NotImplementedError(f"mlai does not support kernel type '{ktype}'")

    if ktype in ("kern.add", "kern.prod"):
        kerns = []
        kern_args = []
        for part in node["parts"]:
            fn, kw = _kernel_from_wire(part, input_dim)
            kerns.append(fn)
            kern_args.append(kw)
        return _WIRE_TO_FUNC[ktype], {"kerns": kerns, "kern_args": kern_args}

    func = _WIRE_TO_FUNC[ktype]
    active_dims = node.get("active_dims")
    if active_dims is not None and list(active_dims) != list(range(input_dim)):
        func = _active_dims_wrapper(func, active_dims)

    kwargs: dict[str, Any] = {"variance": float(node["variance"])}
    if ktype in _LENGTHSCALE_KERNELS:
        ls = node["lengthscale"]
        if isinstance(ls, list):
            kwargs["lengthscale"] = np.asarray(ls, dtype=float)
        else:
            kwargs["lengthscale"] = float(ls)
    elif ktype == "kern.linear":
        if node.get("ARD") or isinstance(node.get("variance"), list):
            raise NotImplementedError("mlai linear_cov does not support ARD variances")
    return func, kwargs


def _kernel_to_wire(func: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Convert an ``mlai`` covariance function and parameter dict to a wire node."""
    active_dims = getattr(func, "_active_dims", None)
    base_func = getattr(func, "_base_func", func)
    if base_func not in _FUNC_TO_WIRE:
        name = getattr(base_func, "__name__", repr(base_func))
        raise NotImplementedError(f"Cannot serialise mlai kernel function '{name}' to wire format")

    ktype = _FUNC_TO_WIRE[base_func]
    if ktype in ("kern.add", "kern.prod"):
        parts = [
            _kernel_to_wire(sub_fn, sub_kw)
            for sub_fn, sub_kw in zip(params["kerns"], params["kern_args"])
        ]
        return {"type": ktype, "parts": parts}

    node: dict[str, Any] = {"type": ktype, "variance": float(params.get("variance", 1.0))}
    if ktype in _LENGTHSCALE_KERNELS:
        ls = params.get("lengthscale", 1.0)
        ls_arr = np.asarray(ls, dtype=float)
        if ls_arr.ndim > 0 and ls_arr.size > 1:
            node["lengthscale"] = [float(v) for v in ls_arr.ravel()]
            node["ARD"] = True
        else:
            node["lengthscale"] = float(ls_arr.ravel()[0]) if ls_arr.ndim > 0 else float(ls_arr)
            node["ARD"] = False
    if active_dims is not None:
        node["active_dims"] = list(active_dims)
    return node


def _target_transform(doc: dict[str, Any]) -> tuple[float, float, bool]:
    """Return ``(shift, scale, has_normalizer)`` for the wire document."""
    if "mean" in doc and "normalizer" in doc:
        raise NotImplementedError("mean and normalizer together are not supported in schema 0.1")
    if "normalizer" in doc:
        norm = doc["normalizer"]
        return float(norm["mean"]), float(norm.get("std", 1.0)), True
    if "mean" in doc:
        if doc["mean"]["type"] != "mean.constant":
            raise NotImplementedError(f"mlai does not support mean '{doc['mean']['type']}'")
        return float(doc["mean"]["value"]), 1.0, False
    return 0.0, 1.0, False


def gp_from_wire(doc: dict[str, Any]) -> GP | SparseGP:
    """
    Construct an ``mlai.GP`` or ``mlai.SparseGP`` from a gp-scuderia wire dict.

    :param doc: Parsed gp-scuderia model dictionary (schema_version ``"0.1"``)
    :returns: Instantiated ``GP`` (for ``ftc``) or ``SparseGP`` (for ``dtcvar`` / ``dtc``)
    """
    inference = doc.get("inference")
    if inference not in (None, "exact"):
        raise NotImplementedError(f"mlai does not support inference '{inference}'")

    approx = doc.get("approximation", "ftc")
    if approx not in ("ftc", "dtcvar", "dtc"):
        raise NotImplementedError(f"mlai does not support approximation '{approx}'")

    lik = doc["likelihood"]
    if lik["type"] != "likelihoods.gaussian":
        raise NotImplementedError(f"mlai does not support likelihood '{lik['type']}'")

    if doc.get("output_dim", 1) != 1:
        raise NotImplementedError("mlai gp_from_wire currently supports single-output models only")

    input_dim = int(doc["input_dim"])
    shift, scale, has_normalizer = _target_transform(doc)

    X = np.asarray(doc["data"]["X"], dtype=float)
    Y_raw = np.asarray(doc["data"]["Y"], dtype=float)
    Y_trans = (Y_raw - shift) / scale
    sigma2 = float(lik["variance"])

    func, kwargs = _kernel_from_wire(doc["kernel"], input_dim)
    kernel = Kernel(func, **kwargs)

    if approx == "ftc":
        model: GP | SparseGP = GP(X, Y_trans, sigma2=sigma2, kernel=kernel, jitter=1e-8)
    else:
        Z = np.asarray(doc["inducing_inputs"], dtype=float)
        mlai_approx = "vfe" if approx == "dtcvar" else "dtc"
        model = SparseGP(
            X,
            Y_trans.ravel(),
            Z,
            sigma2=sigma2,
            kernel=kernel,
            approximation=mlai_approx,
            jitter=1e-8,
        )

    model._wire_shift = shift
    model._wire_scale = scale
    model._wire_has_normalizer = has_normalizer
    if "mean" in doc:
        model._wire_mean = dict(doc["mean"])
    if "normalizer" in doc:
        model._wire_normalizer = dict(doc["normalizer"])
    return model


def gp_to_wire(
    model: GP | SparseGP,
    *,
    Xnew: Any = None,
    include_reference: bool = False,
) -> dict[str, Any]:
    """
    Serialise an ``mlai.GP`` or ``mlai.SparseGP`` to a gp-scuderia 0.1 wire dict.

    :param model: ``mlai.GP`` or ``mlai.SparseGP`` instance
    :param Xnew: Optional test inputs for ``x-reference`` (used when ``include_reference=True``)
    :param include_reference: If True and ``Xnew`` is provided, attach ``x-reference``
    :returns: Wire-format dictionary
    """
    X = np.asarray(model.X, dtype=float)
    if X.ndim == 1:
        X = X[:, np.newaxis]

    shift = float(getattr(model, "_wire_shift", 0.0))
    scale = float(getattr(model, "_wire_scale", 1.0))
    y_arr = np.asarray(model.y, dtype=float)
    if y_arr.ndim == 1:
        y_arr = y_arr[:, np.newaxis]
    Y_orig = y_arr * scale + shift

    if isinstance(model, SparseGP):
        mtype = "models.sparse_gp_regression"
        approx = "dtcvar" if model.approximation == "vfe" else "dtc"
    elif isinstance(model, GP):
        mtype = "models.gp_regression"
        approx = "ftc"
    else:
        raise TypeError(f"Expected mlai.GP or mlai.SparseGP, got {type(model).__name__}")

    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "type": mtype,
        "input_dim": int(X.shape[1]),
        "output_dim": int(Y_orig.shape[1]),
        "approximation": approx,
    }
    if isinstance(model, SparseGP):
        Z = np.asarray(model.Z, dtype=float)
        if Z.ndim == 1:
            Z = Z[:, np.newaxis]
        doc["inducing_inputs"] = Z.tolist()

    doc["kernel"] = _kernel_to_wire(model.kernel.function, model.kernel.parameters)
    doc["likelihood"] = {"type": "likelihoods.gaussian", "variance": float(model.sigma2)}

    if hasattr(model, "_wire_mean"):
        doc["mean"] = dict(model._wire_mean)
    if hasattr(model, "_wire_normalizer"):
        doc["normalizer"] = dict(model._wire_normalizer)

    doc["data"] = {"X": X.tolist(), "Y": Y_orig.tolist()}

    if include_reference and Xnew is not None:
        ref = run_gp(model, Xnew)
        doc["x-reference"] = {**ref, "oracle": "mlai"}
    return doc


def _read_doc(path: str | pathlib.Path) -> dict[str, Any]:
    p = pathlib.Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    import yaml

    return yaml.safe_load(text)


def _write_doc(doc: dict[str, Any], path: str | pathlib.Path) -> None:
    p = pathlib.Path(path)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    else:
        import yaml

        p.write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=None), encoding="utf-8")


def save_gp(
    model: GP | SparseGP,
    path: str | pathlib.Path,
    *,
    Xnew: Any = None,
    include_reference: bool = False,
) -> pathlib.Path:
    """Save an ``mlai.GP`` or ``mlai.SparseGP`` to a YAML or JSON gp-scuderia file."""
    doc = gp_to_wire(model, Xnew=Xnew, include_reference=include_reference)
    p = pathlib.Path(path)
    _write_doc(doc, p)
    return p


def load_gp(path: str | pathlib.Path) -> GP | SparseGP:
    """Load an ``mlai.GP`` or ``mlai.SparseGP`` from a YAML or JSON gp-scuderia file."""
    return gp_from_wire(_read_doc(path))


def run_gp(model_or_path: GP | SparseGP | dict[str, Any] | str | pathlib.Path, Xnew: Any = None) -> dict[str, Any]:
    """
    Evaluate log-likelihood and predictive moments for a GP model.

    Accepts an instantiated ``GP`` / ``SparseGP``, a wire-format dict, or a
    path to a YAML/JSON gp-scuderia model file. If ``Xnew`` is omitted and the
    input is a wire dict or file containing ``x-reference.Xnew``, those test
    points are used automatically.

    :returns: Dict with ``log_likelihood`` and (when ``Xnew`` is available)
        ``Xnew``, ``mean``, and ``var`` (predictive y variance including noise)
    """
    if isinstance(model_or_path, (str, pathlib.Path)):
        doc = _read_doc(model_or_path)
        if Xnew is None:
            Xnew = doc.get("x-reference", {}).get("Xnew")
        model = gp_from_wire(doc)
    elif isinstance(model_or_path, dict):
        if Xnew is None:
            Xnew = model_or_path.get("x-reference", {}).get("Xnew")
        model = gp_from_wire(model_or_path)
    else:
        model = model_or_path

    shift = float(getattr(model, "_wire_shift", 0.0))
    scale = float(getattr(model, "_wire_scale", 1.0))
    has_normalizer = bool(getattr(model, "_wire_has_normalizer", False))

    n = int(np.asarray(model.y).size)
    ll = float(model.log_likelihood())
    if has_normalizer:
        ll -= n * float(np.log(scale))

    result: dict[str, Any] = {"log_likelihood": ll}
    if Xnew is not None:
        Xn = np.asarray(Xnew, dtype=float)
        if Xn.ndim == 1:
            Xn = Xn[:, np.newaxis]
        mean_f, var_f = model.predict(Xn)
        mean_y = np.asarray(mean_f, dtype=float).ravel() * scale + shift
        var_y = (np.asarray(var_f, dtype=float).ravel() + float(model.sigma2)) * (scale ** 2)
        result["Xnew"] = Xn.tolist()
        result["mean"] = mean_y.tolist()
        result["var"] = var_y.tolist()
    return result
