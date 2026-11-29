"""Unit tests for mlai.gp_io (gp-scuderia wire format load/save/run)."""

import numpy as np
import pytest

import mlai
from mlai import GP, Kernel, SparseGP, eq_cov, matern32_cov, matern52_cov, bias_cov, add_cov, prod_cov
from mlai.gp_io import gp_from_wire, gp_to_wire, load_gp, run_gp, save_gp


def test_gp_roundtrip_yaml_and_json(tmp_path):
    X = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.5]])
    y = np.array([[0.5], [-0.2], [0.1], [0.9], [0.3]])
    kern = Kernel(eq_cov, variance=1.2, lengthscale=0.8)
    gp = GP(X, y, sigma2=0.05, kernel=kern)
    Xnew = np.array([[-1.5], [0.5], [3.0]])
    ref = run_gp(gp, Xnew)

    for suffix in (".yaml", ".json"):
        path = tmp_path / f"model{suffix}"
        gp.save(path, Xnew=Xnew, include_reference=True)
        loaded = GP.load(path)
        assert isinstance(loaded, GP)
        out = run_gp(loaded, Xnew)
        assert np.isclose(out["log_likelihood"], ref["log_likelihood"], atol=1e-12)
        assert np.allclose(out["mean"], ref["mean"], atol=1e-12)
        assert np.allclose(out["var"], ref["var"], atol=1e-12)
        # Running directly from file uses x-reference.Xnew
        out_from_path = run_gp(path)
        assert np.isclose(out_from_path["log_likelihood"], ref["log_likelihood"], atol=1e-12)


@pytest.mark.parametrize("approx", ["vfe", "dtc"])
def test_sparse_gp_roundtrip(tmp_path, approx):
    X = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.5], [3.0]])
    y = np.array([0.3, -0.6, -0.1, 1.0, -0.3, 0.4])
    Z = np.array([[-1.5], [0.5], [2.0]])
    kern = Kernel(matern32_cov, variance=1.1, lengthscale=1.3)
    sgp = SparseGP(X, y, Z, sigma2=0.07, kernel=kern, approximation=approx)
    Xnew = np.array([[-1.5], [0.5], [3.0]])
    ref = run_gp(sgp, Xnew)

    path = tmp_path / f"sparse_{approx}.yaml"
    sgp.save(path)
    loaded = SparseGP.load(path)
    assert isinstance(loaded, SparseGP)
    assert loaded.approximation == approx
    out = run_gp(loaded, Xnew)
    assert np.isclose(out["log_likelihood"], ref["log_likelihood"], atol=1e-12)
    assert np.allclose(out["mean"], ref["mean"], atol=1e-12)
    assert np.allclose(out["var"], ref["var"], atol=1e-12)


def test_compound_and_ard_roundtrip():
    X = np.array([[-1.2, 0.3], [-0.4, -0.8], [0.2, 0.5], [0.9, 1.1]])
    y = np.array([[0.35], [-0.2], [0.6], [0.1]])
    kern = Kernel(
        add_cov,
        kerns=[prod_cov, bias_cov],
        kern_args=[
            {
                "kerns": [matern52_cov, eq_cov],
                "kern_args": [
                    {"variance": 1.3, "lengthscale": np.array([0.7, 1.4])},
                    {"variance": 0.9, "lengthscale": 1.8},
                ],
            },
            {"variance": 0.2},
        ],
    )
    gp = GP(X, y, sigma2=0.1, kernel=kern)
    doc = gp_to_wire(gp)
    loaded = gp_from_wire(doc)
    Xnew = np.array([[-1.0, 0.0], [0.5, 0.5]])
    r1 = run_gp(gp, Xnew)
    r2 = run_gp(loaded, Xnew)
    assert np.isclose(r1["log_likelihood"], r2["log_likelihood"], atol=1e-12)
    assert np.allclose(r1["mean"], r2["mean"], atol=1e-12)
    assert np.allclose(r1["var"], r2["var"], atol=1e-12)


def test_unsupported_features_raise():
    base = {
        "schema_version": "0.1",
        "type": "models.gp_regression",
        "input_dim": 1,
        "output_dim": 1,
        "approximation": "ftc",
        "kernel": {"type": "kern.white", "variance": 0.1},
        "likelihood": {"type": "likelihoods.gaussian", "variance": 0.1},
        "data": {"X": [[0.0], [1.0]], "Y": [[0.0], [1.0]]},
    }
    with pytest.raises(NotImplementedError):
        gp_from_wire(base)

    base["kernel"] = {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0, "ARD": False}
    base["approximation"] = "fitc"
    with pytest.raises(NotImplementedError):
        gp_from_wire(base)
