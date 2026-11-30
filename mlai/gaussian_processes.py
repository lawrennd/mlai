"""
Gaussian Processes Module

This module contains Gaussian Process implementations including:
- Gaussian Process (GP) class
- Kernel functions (eq_cov, ou_cov, matern32_cov, matern52_cov, periodic_cov,
  linear_cov, polynomial_cov, relu_cov, bias_cov, add_cov, prod_kern)
- Kernel class for managing kernel functions

TODO: Extract from mlai.py during refactoring
"""

import inspect

import numpy as np
import scipy.linalg as la
from scipy.special import wofz
from .models import ProbMapModel
from .parameters import POSITIVE, Param, ParamGroup


__all__ = [
    # Gaussian Process Classes
    'GP',
    'Kernel',

    # Kernel Functions
    'eq_cov',
    'exponentiated_quadratic',
    'ou_cov',
    'matern32_cov',
    'matern52_cov',
    'periodic_cov',
    'linear_cov',
    'polynomial_cov',
    'relu_cov',
    'bias_cov',
    'add_cov',
    'prod_cov',
    'arccos_cov',
    'mlp_cov',
    'sinc_cov',
    'brownian_cov',
    'ratquad_cov',
    'basis_cov',

    # Multi output
    'icm_cov',
    'lmc_cov',
    'slfm_cov',
    'lfm_first_order_cov',
    'lfm_second_order_cov',

    # Utility functions
    'posterior_f',
    'update_inverse',
    'contour_data',
]


class GP(ProbMapModel):
    """
    Gaussian Process model.

    Trainable noise and scalar kernel hyperparameters use Paramz-lite
    ``+ve`` transforms (:meth:`param_group`). Shared optimisers see a packed
    unconstrained vector via :attr:`parameters`; ``print(gp)`` shows
    ``Name | Value | Constraint``.

    :param X: Input values
    :type X: numpy.ndarray
    :param y: Target values
    :type y: numpy.ndarray
    :param sigma2: Noise variance
    :type sigma2: float
    :param kernel: Covariance function
    :type kernel: function
    :param jitter: Extra diagonal on ``K_y`` (default ``1e-8``, matching
        GPy exact inference ``variance + 1e-8``)

    Examples
    --------
    >>> # print(gp)  # Name | Value | Constraint table
    >>> # from mlai import SCG; SCG().optimize(gp, max_iters=50)
    """
    def __init__(self, X, y, sigma2, kernel, jitter=1e-8):
        self.sigma2 = float(sigma2)
        self.jitter = float(jitter)
        self.kernel = kernel
        self._materialize_kernel_defaults()
        self.K = kernel.K(X, X)
        self.X = X
        self.y = np.asarray(y, dtype=float)
        self.update_inverse()
        self.name = 'GP_'+kernel.function.__name__
        self.objective_name = 'Negative Marginal Likelihood'

    def _materialize_kernel_defaults(self):
        """
        Copy scalar defaults from the covariance function into ``kernel.parameters``.

        ``Kernel(eq_cov)`` stores an empty kwargs dict and relies on Python
        defaults inside ``eq_cov``. Materialising those defaults makes
        lengthscale/variance visible to the shared optimiser surface.
        """
        try:
            signature = inspect.signature(self.kernel.function)
        except (TypeError, ValueError):
            return
        for name, param in signature.parameters.items():
            if name in ('x', 'x_prime'):
                continue
            if name in self.kernel.parameters:
                continue
            if param.default is inspect.Parameter.empty:
                continue
            if np.isscalar(param.default):
                self.kernel.parameters[name] = float(param.default)

    def update_inverse(self):
        """
        Pre-compute the inverse covariance and related quantities.
        """
        Ky = self.K + (self.sigma2 + self.jitter) * np.eye(self.K.shape[0])
        self.Kinv = np.linalg.inv(Ky)
        # Store log|Ky| (slogdet), not det(Ky) — required for a correct NLL.
        self.logdetK = np.linalg.slogdet(Ky)[1]
        self.Kinvy = self.Kinv @ self.y
        self.yKinvy = float(np.sum(self.y * self.Kinvy))

    def update_kernel_matrix(self):
        """
        Update the kernel matrix when kernel parameters change.
        This should be called after changing kernel parameters.
        """
        self.K = self.kernel.K(self.X, self.X)
        self.update_inverse()

    def fit(self):
        """
        Fit the Gaussian Process model (no-op placeholder).
        """
        pass

    def _scalar_kernel_param_names(self):
        """Names of scalar kernel hyperparameters (dict insertion order)."""
        names = []
        for key, value in self.kernel.parameters.items():
            if np.isscalar(value) or (isinstance(value, np.ndarray) and value.shape == ()):
                names.append(key)
        return names

    def _trainable_param_names(self):
        """Ordered names for the shared optimiser surface: noise then kernel."""
        return ['sigma2'] + self._scalar_kernel_param_names()

    def _kernel_display_name(self):
        """Short kernel path segment for Paramz-style display."""
        if getattr(self.kernel, 'name', None):
            return str(self.kernel.name)
        if getattr(self.kernel, 'shortname', None):
            return str(self.kernel.shortname)
        fname = getattr(self.kernel.function, '__name__', 'kern')
        return fname.replace('_cov', '').replace('exponentiated_quadratic', 'rbf')

    def param_group(self):
        """
        Paramz-lite group mirroring natural ``sigma2`` and scalar kernel params.

        All entries use the ``+ve`` (log/exp) transform. Natural attributes
        ``self.sigma2`` and ``kernel.parameters`` remain the source of truth;
        this group is built on demand for packing, gradients, and display.
        """
        root = 'gp'
        kern = self._kernel_display_name()
        group = ParamGroup(name=root)
        group.add(
            Param('sigma2', self.sigma2, transform=POSITIVE, path=f'{root}.sigma2')
        )
        for name in self._scalar_kernel_param_names():
            group.add(
                Param(
                    name,
                    float(self.kernel.parameters[name]),
                    transform=POSITIVE,
                    path=f'{root}.{kern}.{name}',
                )
            )
        return group

    @property
    def parameters(self):
        """
        Trainable hyperparameters as a 1D unconstrained vector.

        Layout is ``[log(sigma2), log(theta_1), ...]`` for each scalar kernel
        hyperparameter in ``kernel.parameters`` insertion order (Paramz-lite
        ``+ve`` transforms via :meth:`param_group`).

        :returns: 1D array of unconstrained parameters
        :rtype: numpy.ndarray
        """
        return self.param_group().pack()

    @parameters.setter
    def parameters(self, value):
        """
        Set trainable hyperparameters from a 1D unconstrained vector.

        :param value: Parameters matching :meth:`parameters` layout
        :type value: numpy.ndarray
        """
        group = self.param_group()
        values = group.unpack(value)
        self.sigma2 = float(values[0])
        for name, natural in zip(self._scalar_kernel_param_names(), values[1:]):
            self.kernel.parameters[name] = float(natural)
        self.update_kernel_matrix()

    def _nll_gradient_natural(self):
        """
        Gradients of the negative log likelihood w.r.t. natural-scale params.

        Uses the standard GP matrix calculus identity
        ``dNLL/dθ = 1/2 tr((K^{-1} - ααᵀ) dK/dθ)`` with ``α = K^{-1} y``.
        Noise uses ``dK/dσ² = I``. Kernel hyperparameter derivatives of ``K``
        use central finite differences so any scalar kernel parameter works
        without a hand-written kernel Jacobian.
        """
        alpha = np.asarray(self.Kinvy, dtype=float)
        if alpha.ndim == 1:
            W = self.Kinv - np.outer(alpha, alpha)
        else:
            W = self.Kinv - alpha @ alpha.T
        grads = []

        # ∂NLL/∂σ²
        grads.append(0.5 * float(np.trace(W)))

        # ∂NLL/∂θ for each scalar kernel hyperparameter
        h = 1e-5
        for name in self._scalar_kernel_param_names():
            theta = float(self.kernel.parameters[name])
            step = h * max(abs(theta), 1.0)
            self.kernel.parameters[name] = theta + step
            K_plus = self.kernel.K(self.X, self.X)
            self.kernel.parameters[name] = theta - step
            K_minus = self.kernel.K(self.X, self.X)
            self.kernel.parameters[name] = theta
            dK = (K_plus - K_minus) / (2.0 * step)
            grads.append(0.5 * float(np.sum(W * dK)))
        return np.asarray(grads, dtype=float)

    @property
    def gradients(self):
        """
        Gradients of :meth:`objective` w.r.t. :attr:`parameters` (unconstrained).

        Chain rule through Paramz-lite ``+ve`` transforms:
        ``∂NLL/∂log θ = θ · ∂NLL/∂θ``.

        :returns: 1D array of gradients matching :attr:`parameters`
        :rtype: numpy.ndarray
        """
        return self.param_group().scale_natural_gradients(self._nll_gradient_natural())

    def __repr__(self):
        return repr(self.param_group())

    def _repr_html_(self):
        return self.param_group()._repr_html_()

    def update_nll(self):
        """
        Precompute the log determinant and quadratic term from the negative log likelihod
        """
        self.log_det = 0.5*(self.K.shape[0]*np.log(2*np.pi) + self.logdetK)
        self.quadratic =  0.5*self.yKinvy

    def nll_split(self):
        """
        Return the two components of the negative log likelihood
        """
        return self.log_det, self.quadratic

    def log_likelihood(self):
        """
        Compute the log likelihood.

        :returns: Log likelihood value
        :rtype: float
        """
        self.update_nll()
        return -self.log_det - self.quadratic

    def objective(self):
        """
        Compute the objective function.

        :returns: Objective function value
        :rtype: float
        """
        return -self.log_likelihood()

    def predict(self, X_test, full_cov=False):
        """
        Give a mean and a variance of the prediction.

        :param X_test: Input features for prediction
        :type X_test: numpy.ndarray
        :param full_cov: Whether to return full covariance matrix
        :type full_cov: bool, optional
        :returns: Tuple of (mean, variance)
        :rtype: tuple
        """
        K_star = self.kernel.K(self.X, X_test)
        A = self.Kinv@K_star
        mu_f = A.T@self.y
        k_starstar = self.kernel.diag(X_test)
        c_f = k_starstar - (A*K_star).sum(0)[:, np.newaxis]
        return mu_f, c_f

    def to_wire(self, *, Xnew=None, include_reference=False):
        """Serialise this GP to a gp-scuderia 0.1 wire dictionary."""
        from .gp_io import gp_to_wire
        return gp_to_wire(self, Xnew=Xnew, include_reference=include_reference)

    def save(self, path, *, Xnew=None, include_reference=False):
        """Save this GP to a gp-scuderia YAML or JSON file."""
        from .gp_io import save_gp
        return save_gp(self, path, Xnew=Xnew, include_reference=include_reference)

    @classmethod
    def from_wire(cls, doc):
        """Load a GP from a gp-scuderia 0.1 wire dictionary."""
        from .gp_io import gp_from_wire
        return gp_from_wire(doc)

    @classmethod
    def load(cls, path):
        """Load a GP from a gp-scuderia YAML or JSON file."""
        from .gp_io import load_gp
        return load_gp(path)

def posterior_f(self, X_test):
    """
    Compute the posterior distribution for f in the GP
    """
    K_star = self.kernel.K(self.X, X_test)
    A = self.Kinv@K_star
    mu_f = A.T@self.y
    K_starstar = self.kernel.K(X_test, X_test)
    C_f = K_starstar - A.T@K_star
    return mu_f, C_f

def update_inverse(self):
    """
    Update the inverse covariance in a numerically more stable manner
    """
    # Perform Cholesky decomposition on matrix (scipy returns upper triangular)
    jitter = float(getattr(self, 'jitter', 1e-8))
    self.R = la.cholesky(self.K + (self.sigma2 + jitter)*np.eye(self.K.shape[0]))
    # compute the log determinant from Cholesky decomposition
    self.logdetK = 2*np.log(np.diag(self.R)).sum()
    # compute y^\top K^{-1}y from Cholesky factor
    # For K = R^T R, we have K^{-1} = R^{-1} R^{-T}
    # So y^T K^{-1} y = y^T R^{-1} R^{-T} y = ||R^{-T} y||^2
    self.Rinvy = la.solve_triangular(self.R, self.y, trans='T')
    self.yKinvy = (self.Rinvy**2).sum()

    # compute the inverse of the upper triangular Cholesky factor
    self.Rinv = la.solve_triangular(self.R, np.eye(self.K.shape[0]))
    self.Kinv = self.Rinv@self.Rinv.T

    # Add missing Kinvy attribute for compatibility with predict method
    self.Kinvy = self.Kinv@self.y


class Kernel():
    """
    Covariance function

    :param function: covariance function
    :type function: function
    :param name: name of covariance function
    :type name: string
    :param shortname: abbreviated name of covariance function
    :type shortname: string
    :param formula: latex formula of covariance function
    :type formula: string
    :param function: covariance function
    :type function: function
    :param \\**kwargs:
        See below

    :Keyword Arguments:
        * """

    def __init__(self, function, name=None, shortname=None, formula=None, **kwargs):
        self.function=function
        self.formula = formula
        self.name = name
        self.shortname = shortname
        self.parameters=kwargs

    def K(self, X, X2=None):
        """
        Compute the full covariance function given a kernel function for two data points.

        :param X: First set of data points
        :type X: numpy.ndarray
        :param X2: Second set of data points (optional, defaults to X)
        :type X2: numpy.ndarray, optional
        :returns: Covariance matrix
        :rtype: numpy.ndarray
        """
        if X2 is None:
            X2 = X
        K = np.zeros((X.shape[0], X2.shape[0]))
        for i in np.arange(X.shape[0]):
            for j in np.arange(X2.shape[0]):
                K[i, j] = self.function(X[i, :], X2[j, :], **self.parameters)

        return K

    def diag(self, X):
        """
        Compute the diagonal of the covariance function

        :param X: Data points to compute the diagonal for
        :type X: numpy.ndarray
        :returns: Diagonal of the covariance matrix
        :rtype: numpy.ndarray
        """
        diagK = np.zeros((X.shape[0], 1))
        for i in range(X.shape[0]):
            diagK[i] = self.function(X[i, :], X[i, :], **self.parameters)
        return diagK

    def _repr_html_(self):
        raise NotImplementedError


def eq_cov(x, x_prime, variance=1., lengthscale=1.):
    """
    Exponentiated quadratic covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param lengthscale: Lengthscale parameter (scalar or per-dimension array for ARD)
    :type lengthscale: float or numpy.ndarray, optional
    :returns: Covariance value
    :rtype: float
    """
    diffx = (x - x_prime) / np.asarray(lengthscale, dtype=float)
    return variance*np.exp(-0.5*np.dot(diffx, diffx))

# Historical alias used in older teaching material
exponentiated_quadratic = eq_cov

def matern32_cov(x, x_prime, variance=1., lengthscale=1.):
    """
    Matern 3/2 covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param lengthscale: Lengthscale parameter (scalar or per-dimension array for ARD)
    :type lengthscale: float or numpy.ndarray, optional
    :returns: Covariance value
    :rtype: float
    """
    diffx = (x - x_prime) / np.asarray(lengthscale, dtype=float)
    r_norm = np.sqrt(np.dot(diffx, diffx))
    sqrt3r_norm = r_norm*np.sqrt(3)
    return variance*(1+sqrt3r_norm)*np.exp(-sqrt3r_norm)

def matern52_cov(x, x_prime, variance=1., lengthscale=1.):
    """
    Matern 5/2 covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param lengthscale: Lengthscale parameter (scalar or per-dimension array for ARD)
    :type lengthscale: float or numpy.ndarray, optional
    :returns: Covariance value
    :rtype: float
    """
    diffx = (x - x_prime) / np.asarray(lengthscale, dtype=float)
    r_norm = np.sqrt(np.dot(diffx, diffx))
    sqrt5r_norm = r_norm*np.sqrt(5)
    return variance*(1+sqrt5r_norm+sqrt5r_norm*sqrt5r_norm/3)*np.exp(-sqrt5r_norm)

def icm_cov(x, x_prime, B, subkernel, **kwargs):
    """
    Intrinsic coregionalization model. First index is outputs considered for covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param B: Coregionalization matrix
    :type B: numpy.ndarray
    :param subkernel: Sub-kernel function
    :type subkernel: function
    :param **kwargs: Additional arguments for the sub-kernel
    :type **kwargs: dict
    :returns: Covariance value
    :rtype: float
    """
    # Validate and cast first column to integer for indexing
    i_float = x[0]
    i_prime_float = x_prime[0]

    # Check if values are integer-valued (even if stored as float)
    if not (i_float == int(i_float) and i_prime_float == int(i_prime_float)):
        raise ValueError(f"First column of x must be integer-valued for indexing. Got x[0]={i_float}, x_prime[0]={i_prime_float}")

    # Cast to integer for indexing
    i = int(i_float)
    i_prime = int(i_prime_float)

    return B[i, i_prime]*subkernel(x[1:], x_prime[1:], **kwargs)

def lmc_cov(x, x_prime, B_list, subkernel_list, **kwargs):
    """
    Linear Model of Coregionalisation. Combines multiple ICM components.

    The LMC is defined as: k(x, x') = Σ_q B_q[i, i'] * k_q(x[1:], x'[1:])
    where B_q are coregionalization matrices and k_q are subkernels.

    This is implemented as a sum of ICM components using add_cov.
    Each ICM component handles its own integer validation.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param B_list: List of coregionalization matrices
    :type B_list: list of numpy.ndarray
    :param subkernel_list: List of sub-kernel functions
    :type subkernel_list: list of functions
    :param **kwargs: Additional arguments for the sub-kernels
    :type **kwargs: dict
    :returns: Covariance value
    :rtype: float
    """
    if len(B_list) != len(subkernel_list):
        raise ValueError(f"Number of coregionalization matrices ({len(B_list)}) must match number of subkernels ({len(subkernel_list)})")

    # Create ICM components - each will handle its own validation
    icm_components = []
    icm_kwargs = []

    for B, subkernel in zip(B_list, subkernel_list):
        # Create an ICM component using the actual icm_cov function
        def icm_component(x_inner, x_prime_inner, **inner_kwargs):
            return icm_cov(x_inner, x_prime_inner, B, subkernel, **inner_kwargs)

        icm_components.append(icm_component)
        icm_kwargs.append(kwargs)

    # Use add_cov to sum the ICM components
    return add_cov(x, x_prime, icm_components, icm_kwargs)

def slfm_cov(x, x_prime, W, subkernel, **kwargs):
    """
    Semi-parametric latent factor model covariance function. First index is the output of the covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param W: Latent factor matrix
    :type W: numpy.ndarray
    :param subkernel: Sub-kernel function
    :type subkernel: function
    :param **kwargs: Additional arguments for the sub-kernel
    :type **kwargs: dict
    :returns: Covariance value
    :rtype: float
    """
    W = np.asarray(W)
    B = W@W.T
    return icm_cov(x, x_prime, B, subkernel, **kwargs)


def _lfm_parse_output_and_time(x, x_prime):
    """Validate and extract integer output indices and scalar times for LFM kernels."""
    i_float = x[0]
    i_prime_float = x_prime[0]

    if not (i_float == int(i_float) and i_prime_float == int(i_prime_float)):
        raise ValueError(
            f"First column of x must be integer-valued for indexing. "
            f"Got x[0]={i_float}, x_prime[0]={i_prime_float}"
        )

    i = int(i_float)
    i_prime = int(i_prime_float)
    t = float(np.asarray(x[1:]).reshape(-1)[0])
    t_prime = float(np.asarray(x_prime[1:]).reshape(-1)[0])
    return i, i_prime, t, t_prime


def _lfm_scaled_erfc(z, offset):
    """Compute exp(offset) * exp(z^2) * erfc(z) stably for real or complex z."""
    if np.real(z) >= 0.0:
        return np.exp(offset) * wofz(1j * z)
    return 2.0 * np.exp(offset + z * z) - np.exp(offset) * wofz(-1j * z)


def _lfm_h(gamma_q, gamma_p, t, t_prime, l):
    """Auxiliary function h(gamma_q, gamma_p, t, t', l) from Alvarez et al. (2009/2013)."""
    nu_q = 0.5 * gamma_q * l
    dt = t_prime - t
    z1 = nu_q - dt / l
    z2 = t / l + nu_q
    z3 = nu_q - t_prime / l
    z4 = nu_q

    term1 = _lfm_scaled_erfc(z1, -(dt * dt) / (l * l))
    term2 = _lfm_scaled_erfc(z2, -(t * t) / (l * l) - gamma_q * t_prime)
    term3 = _lfm_scaled_erfc(z3, -(t_prime * t_prime) / (l * l) - gamma_p * t)
    term4 = _lfm_scaled_erfc(z4, -gamma_q * t_prime - gamma_p * t)

    return (term1 - term2 - term3 + term4) / (gamma_p + gamma_q)


def _lfm_integral(gamma_p, gamma_q, t, t_prime, l):
    """Compute int_0^t int_0^{t'} exp(-gamma_p(t-tau) - gamma_q(t'-tau') - (tau-tau')^2/l^2) dtau' dtau."""
    return 0.5 * np.sqrt(np.pi) * l * (
        _lfm_h(gamma_q, gamma_p, t, t_prime, l)
        + _lfm_h(gamma_p, gamma_q, t_prime, t, l)
    )


def lfm_first_order_cov(x, x_prime, D, S, lengthscale=1., variance=1.):
    """
    First-order Latent Force Model (LFM) covariance function.

    Computes the cross-covariance between outputs of the first-order linear ODEs:
        df_i(t)/dt + D_i f_i(t) = S_i u(t),   f_i(0) = 0,   t >= 0
    driven by a shared Gaussian process latent force u(t) with exponentiated
    quadratic covariance k_u(t, t') = variance * exp(-(t - t')^2 / (2 * lengthscale^2)).

    First index of x and x_prime is the integer output index, and the second
    entry is the scalar time input t >= 0.

    :param x: First augmented data point [output_index, t]
    :type x: numpy.ndarray
    :param x_prime: Second augmented data point [output_index, t']
    :type x_prime: numpy.ndarray
    :param D: Decay rate parameters for each output (positive)
    :type D: array-like
    :param S: Sensitivity parameters for each output
    :type S: array-like
    :param lengthscale: Lengthscale of the latent force exponentiated quadratic kernel
    :type lengthscale: float, optional
    :param variance: Variance of the latent force kernel
    :type variance: float, optional
    :returns: Covariance value
    :rtype: float
    """
    i, i_prime, t, t_prime = _lfm_parse_output_and_time(x, x_prime)
    if t <= 0.0 or t_prime <= 0.0:
        return 0.0

    D_arr = np.asarray(D, dtype=float)
    S_arr = np.asarray(S, dtype=float)
    l = np.sqrt(2.0) * float(lengthscale)

    val = variance * S_arr[i] * S_arr[i_prime] * _lfm_integral(
        D_arr[i], D_arr[i_prime], t, t_prime, l
    )
    return float(np.real(val))


def _lfm_second_order_roots(m, c, k):
    """Return characteristic roots (gamma_minus, gamma_plus) for m*f'' + c*f' + k*f = S*u."""
    alpha = c / (2.0 * m)
    disc = k / m - alpha * alpha
    if abs(disc) < 1e-12 * max(1.0, alpha * alpha):
        # Critically damped: regularise at O(eps^(1/4)) for balanced truncation/cancellation error
        omega = 1e-4 * max(1.0, abs(alpha))
    elif disc > 0.0:
        omega = np.sqrt(disc)
    else:
        omega = 1j * np.sqrt(-disc)
    return alpha - 1j * omega, alpha + 1j * omega


def lfm_second_order_cov(x, x_prime, mass, damper, spring, S, lengthscale=1., variance=1.):
    """
    Second-order Latent Force Model (LFM) covariance function.

    Computes the cross-covariance between outputs of the second-order linear ODEs:
        m_i d^2f_i(t)/dt^2 + c_i df_i(t)/dt + k_i f_i(t) = S_i u(t),
        f_i(0) = 0, df_i(0)/dt = 0, t >= 0
    driven by a shared Gaussian process latent force u(t) with exponentiated
    quadratic covariance k_u(t, t') = variance * exp(-(t - t')^2 / (2 * lengthscale^2)).

    Supports underdamped, critically damped, and overdamped regimes (including
    mixed regimes across different outputs).

    First index of x and x_prime is the integer output index, and the second
    entry is the scalar time input t >= 0.

    :param x: First augmented data point [output_index, t]
    :type x: numpy.ndarray
    :param x_prime: Second augmented data point [output_index, t']
    :type x_prime: numpy.ndarray
    :param mass: Mass parameters m_i for each output
    :type mass: array-like
    :param damper: Damping parameters c_i for each output
    :type damper: array-like
    :param spring: Spring constant parameters k_i for each output
    :type spring: array-like
    :param S: Sensitivity parameters for each output
    :type S: array-like
    :param lengthscale: Lengthscale of the latent force exponentiated quadratic kernel
    :type lengthscale: float, optional
    :param variance: Variance of the latent force kernel
    :type variance: float, optional
    :returns: Covariance value
    :rtype: float
    """
    i, i_prime, t, t_prime = _lfm_parse_output_and_time(x, x_prime)
    if t <= 0.0 or t_prime <= 0.0:
        return 0.0

    m_arr = np.asarray(mass, dtype=float)
    c_arr = np.asarray(damper, dtype=float)
    k_arr = np.asarray(spring, dtype=float)
    S_arr = np.asarray(S, dtype=float)
    l = np.sqrt(2.0) * float(lengthscale)

    gp_minus, gp_plus = _lfm_second_order_roots(m_arr[i], c_arr[i], k_arr[i])
    gq_minus, gq_plus = _lfm_second_order_roots(m_arr[i_prime], c_arr[i_prime], k_arr[i_prime])

    integral_combo = (
        _lfm_integral(gp_minus, gq_minus, t, t_prime, l)
        - _lfm_integral(gp_minus, gq_plus, t, t_prime, l)
        - _lfm_integral(gp_plus, gq_minus, t, t_prime, l)
        + _lfm_integral(gp_plus, gq_plus, t, t_prime, l)
    )

    denom = m_arr[i] * m_arr[i_prime] * (gp_plus - gp_minus) * (gq_plus - gq_minus)
    val = variance * S_arr[i] * S_arr[i_prime] * integral_combo / denom
    return float(np.real(val))



def relu_cov(x, x_prime, variance=1., scale=1., w=1., b=5., alpha=1e-6):
    """
    Covariance function for a ReLU based neural network (arc-cosine kernel).

    This implements the arc-cosine kernel which is the covariance function
    for ReLU neural networks in the infinite width limit.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall scale of the covariance
    :type variance: float, optional
    :param scale: Overall scale of the weights on the input
    :type scale: float, optional
    :param w: Weight scale parameter
    :type w: float, optional
    :param b: Bias parameter
    :type b: float, optional
    :param alpha: Small positive constant for numerical stability
    :type alpha: float, optional
    :returns: Covariance value
    :rtype: float
    """
    # Compute dot products with scaling
    x_scaled = x * scale
    x_prime_scaled = x_prime * scale

    # Compute the inner products
    inner = np.dot(x_scaled, x_prime_scaled) + b
    inner_1 = np.dot(x_scaled, x_scaled) + b
    inner_2 = np.dot(x_prime_scaled, x_prime_scaled) + b

    # Add small constant for numerical stability
    inner_1 = inner_1 + alpha
    inner_2 = inner_2 + alpha

    # Compute norms
    norm_1 = np.sqrt(inner_1)
    norm_2 = np.sqrt(inner_2)

    # Compute cosine of angle between vectors
    cos_theta = inner / (norm_1 * norm_2)

    # Clip to avoid numerical issues
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    # Compute the arc-cosine kernel
    theta = np.arccos(cos_theta)

    # The arc-cosine kernel formula
    k_relu = (norm_1 * norm_2) / (2 * np.pi) * (np.pi - theta)

    return variance * k_relu


def polynomial_cov(x, x_prime, variance=1., degree=2., w=1., b=1.):
    """
    Polynomial covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param degree: Degree of the polynomial
    :type degree: int, optional
    :param w: Overall scale of the weights on the input.
    :type w: float, optional
    :param b: Overall scale of the bias on the input
    :type b: float, optional
    :returns: Covariance value
    :rtype: float
    """
    return variance*(np.dot(x, x_prime)*w + b)**degree

def linear_cov(x, x_prime, variance=1.):
    """
    Linear covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :returns: Covariance value
    :rtype: float
    """
    return variance*np.dot(x, x_prime)

def bias_cov(x, x_prime, variance=1.):
    """
    Bias covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :returns: Covariance value
    :rtype: float
    """
    return variance

def arccos_cov(x, x_prime, variance=1., w=1., b=5., alpha=1.):
    """
    Arc-cosine covariance for an MLP with a ReLU-style activation.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param w: Overall scale of the weights on the input.
    :type w: float, optional
    :param b: Overall scale of the bias on the input
    :type b: float, optional
    :param alpha: Smoothness of the relu activation
    :type alpha: float, optional
    :returns: Covariance value
    :rtype: float
    """
    inner = np.dot(x, x_prime)*w + b
    norm = np.sqrt(np.dot(x, x)*w + b + alpha)*np.sqrt(np.dot(x_prime, x_prime)*w + b+alpha)
    arg = np.clip(inner/norm, -1, 1)  # clip as numerically can be > 1
    theta = np.arccos(arg)
    return variance*0.5*(1. - theta/np.pi)

def mlp_cov(x, x_prime, variance=1., w=1., b=1.):
    """
    MLP covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param w: Overall scale of the weights on the input.
    :type w: float, optional
    :param b: Overall scale of the bias on the input
    :type b: float, optional
    :returns: Covariance value
    :rtype: float
    """
    return variance*np.arcsin((w*np.dot(x, x_prime) + b)/np.sqrt((np.dot(x, x)*w +b + 1)*(np.dot(x_prime, x_prime)*w + b + 1)))

def sinc_cov(x, x_prime, variance=1., w=1.):
    """
    Sinc covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param w: Overall scale of the weights on the input.
    :type w: float, optional
    :returns: Covariance value
    :rtype: float
    """
    r = np.linalg.norm(x-x_prime, 2)
    return variance*np.sinc(np.pi*w*r)

def ou_cov(x, x_prime, variance=1., lengthscale=1.):
    """
    Ornstein Uhlenbeck covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param lengthscale: Lengthscale parameter
    :type lengthscale: float, optional
    :returns: Covariance value
    :rtype: float
    """
    r = np.linalg.norm(x-x_prime, 2)
    return variance*np.exp(-r/lengthscale)

def brownian_cov(t, t_prime, variance=1.):
    """
    Brownian motion covariance function.

    :param t: First time point
    :type t: float
    :param t_prime: Second time point
    :type t_prime: float
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :returns: Covariance value
    :rtype: float
    """
    if t>=0 and t_prime>=0:
        return variance*np.min([t, t_prime])
    else:
        raise ValueError("For Brownian motion covariance only positive times are valid.")

def periodic_cov(x, x_prime, variance=1., lengthscale=1., w=1.):
    """
    Periodic covariance function

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param lengthscale: Lengthscale parameter
    :type lengthscale: float, optional
    :param w: Overall scale of the weights on the input.
    :type w: float, optional
    :returns: Covariance value
    :rtype: float
    """
    r = np.linalg.norm(x-x_prime, 2)
    return variance*np.exp(-2./(lengthscale*lengthscale)*np.sin(np.pi*r*w)**2)

def ratquad_cov(x, x_prime, variance=1., lengthscale=1., alpha=1.):
    """
    Rational quadratic covariance function

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param variance: Overall variance of the covariance
    :type variance: float, optional
    :param lengthscale: Lengthscale parameter
    :type lengthscale: float, optional
    :param alpha: Smoothness parameter
    :type alpha: float, optional
    :returns: Covariance value
    :rtype: float
    """
    r = np.linalg.norm(x-x_prime, 2)
    return variance*(1. + r*r/(2*alpha*lengthscale*lengthscale))**-alpha

def prod_cov(x, x_prime, kerns, kern_args):
    """
    Product covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param kerns: List of kernel functions
    :type kerns: list of functions
    :param kern_args: List of dictionaries of kernel arguments
    :type kern_args: list of dicts
    :returns: Product of covariance values
    :rtype: float
    """
    k = 1.
    for kern, kern_arg in zip(kerns, kern_args):
        k*=kern(x, x_prime, **kern_arg)
    return k

def add_cov(x, x_prime, kerns, kern_args):
    """
    Additive covariance function.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param kerns: List of kernel functions
    :type kerns: list of functions
    :param kern_args: List of dictionaries of kernel arguments
    :type kern_args: list of dicts
    :returns: Summed covariance value
    :rtype: float
    """
    k = 0.
    for kern, kern_arg in zip(kerns, kern_args):
        k+=kern(x, x_prime, **kern_arg)
    return k

def basis_cov(x, x_prime, basis):
    """
    Basis function covariance.

    :param x: First data point
    :type x: numpy.ndarray
    :param x_prime: Second data point
    :type x_prime: numpy.ndarray
    :param basis: Basis function object
    :type basis: Basis
    :returns: Covariance value
    :rtype: float
    """
    return (basis.Phi(x)*basis.Phi(x_prime)).sum()

def contour_data(model, data, length_scales, log_SNRs):
    """
    Evaluate the GP objective function for a given data set for a range of
    signal to noise ratios and a range of lengthscales.

    :param model: The GP model to evaluate
    :type model: GP
    :param data: The data dictionary containing 'Y'
    :type data: dict
    :param length_scales: a list of length scales to explore for the contour plot.
    :type length_scales: list of floats
    :param log_SNRs: a list of base 10 logarithm signal to noise ratios to explore for the contour plot.
    :type log_SNRs: list of floats
    :returns: Array of log-likelihood values for different length scales and SNRs
    :rtype: numpy.ndarray
    """


    lls = []
    total_var = np.var(data['Y'])
    for log_SNR in log_SNRs:
        SNR = 10.**log_SNR
        noise_var = total_var / (1. + SNR)
        signal_var = total_var - noise_var
        model.kern['.*variance'] = signal_var
        model.likelihood.variance = noise_var
        length_scale_lls = []

        for length_scale in length_scales:
            model['.*lengthscale'] = length_scale
            length_scale_lls.append(model.log_likelihood())

        lls.append(length_scale_lls)

    return np.asarray(lls)

