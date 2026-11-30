"""Implements the non-associative linearized Taylor Kalman filter."""

from jax import ShapeDtypeStruct, custom_jvp, hessian, tree, value_and_grad
from jax import numpy as jnp

from cuthbert.gaussian.taylor.types import (
    GetDynamicsLogDensity,
    GetObservationFunc,
    LogConditionalDensity,
    LogPotential,
)
from cuthbert.gaussian.types import LinearizedKalmanFilterState
from cuthbert.gaussian.utils import linearized_kalman_filter_state_dummy_elem
from cuthbert.utils import dummy_tree_like
from cuthbertlib.kalman import filtering
from cuthbertlib.linalg import block_marginal_sqrt_cov
from cuthbertlib.linearize import linearize_log_density
from cuthbertlib.types import Array, ArrayLike, ArrayTreeLike, KeyArray, LogDensity


def _precision_spectrum(
    precision: Array, rtol: float | None
) -> tuple[Array, Array, Array, Array]:
    """Return the eigenbasis and retained square-root and inverse-square-root spectra."""
    eigenvalues, basis = jnp.linalg.eigh(precision)
    # Match the singular-value magnitudes and cutoff used by symmetric_inv_sqrt.
    magnitudes = jnp.abs(eigenvalues)
    if rtol is None:
        rtol = 10.0 * precision.shape[0] * float(jnp.finfo(precision.dtype).eps)
    retained = magnitudes > rtol * magnitudes.max()
    roots = jnp.sqrt(jnp.where(retained, magnitudes, 1.0))
    return (
        eigenvalues,
        basis,
        jnp.where(retained, roots, 0.0),
        jnp.where(retained, 1.0 / roots, 0.0),
    )


@custom_jvp
def _precision_factors(precision: Array, rtol: float | None) -> tuple[Array, Array]:
    """Return the symmetric retained precision square root and its pseudoinverse."""
    _, basis, roots, inv_roots = _precision_spectrum(precision, rtol)
    return (basis * roots) @ basis.T, (basis * inv_roots) @ basis.T


@_precision_factors.defjvp
def _precision_factors_jvp(
    primals: tuple[Array, float | None], tangents: tuple[Array, Array | None]
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    """Differentiate the spectral functions with a fixed retained spectrum."""
    (precision, rtol), (precision_dot, _) = primals, tangents
    eigenvalues, basis, roots, inv_roots = _precision_spectrum(precision, rtol)

    # Use divided differences in the eigenbasis. For retained eigenvalues of
    # the same sign, rationalize the square-root difference to handle repeats.
    both_retained = (roots[:, None] > 0) & (roots[None, :] > 0)
    signs = jnp.sign(eigenvalues)
    same_sign_retained = both_retained & (signs[:, None] == signs[None, :])
    root_sum = jnp.where(same_sign_retained, roots[:, None] + roots[None, :], 1.0)
    gaps = eigenvalues[:, None] - eigenvalues[None, :]
    safe_gaps = jnp.where(gaps != 0, gaps, 1.0)
    root_slopes = jnp.where(
        same_sign_retained,
        signs[:, None] / root_sum,
        (roots[:, None] - roots[None, :]) / safe_gaps,
    )
    inv_root_slopes = jnp.where(
        both_retained,
        -root_slopes * inv_roots[:, None] * inv_roots[None, :],
        (inv_roots[:, None] - inv_roots[None, :]) / safe_gaps,
    )
    tangent_in_basis = basis.T @ ((precision_dot + precision_dot.T) * 0.5) @ basis

    factors = (basis * roots) @ basis.T, (basis * inv_roots) @ basis.T
    factor_tangents = (
        basis @ (root_slopes * tangent_in_basis) @ basis.T,
        basis @ (inv_root_slopes * tangent_in_basis) @ basis.T,
    )
    return factors, factor_tangents


def process_observation(
    observation_output: tuple[LogConditionalDensity, Array, Array]
    | tuple[LogPotential, Array],
    rtol: float | None = None,
    ignore_nan_dims: bool = False,
) -> tuple[Array, Array, Array, Array, Array]:
    """Prepare a Gaussian observation for the Taylor Kalman update.

    For a unary log potential, use a unit-noise pseudo-observation whose
    observation matrix is the negative square root of the retained precision.
    Directions with zero retained curvature have zero measurement sensitivity.
    The additive correction matches the log potential at the linearization point
    to preserve its scale when updating `log_normalizing_constant`.

    Args:
        observation_output: Either `(log_conditional_density, point, observation)`
            or `(log_potential, point)` for a unary observation potential.
        rtol: Relative singular-value cutoff for precision matrices during
            linearization.
        ignore_nan_dims: Whether to treat coordinates with NaN on the diagonal
            of the precision matrix as missing.

    Returns:
        Tuple `(H, d, chol_R, y, correction)` with the observation matrix, offset,
            square-root noise covariance, observation or pseudo-observation, and
            additive log-evidence correction. Conditional densities and skipped
            unary observations have zero correction.
    """
    if len(observation_output) == 3:
        observation_cond_log_density, linearization_point, observation = (
            observation_output
        )
        H, d, chol_R = linearize_log_density(
            observation_cond_log_density,
            linearization_point,
            observation,
            rtol=rtol,
            ignore_nan_dims=ignore_nan_dims,
        )
        return H, d, chol_R, observation, jnp.zeros((), dtype=d.dtype)

    observation_log_potential, linearization_point = observation_output
    skip = jnp.isnan(linearization_point).all()
    anchor = jnp.where(skip, 0.0, linearization_point)
    value, gradient = value_and_grad(observation_log_potential)(anchor)
    precision = -hessian(observation_log_potential)(anchor)
    missing = skip | (ignore_nan_dims & jnp.isnan(jnp.diag(precision)))
    precision = jnp.where(missing[:, None] | missing[None, :], 0.0, precision)
    anchor = jnp.where(missing, 0.0, anchor)
    gradient = jnp.where(missing, 0.0, gradient)

    root, inv_root = _precision_factors(precision, rtol)
    observation = -inv_root @ gradient
    # At the anchor the pseudo-observation has mean zero and unit noise.
    correction = value + 0.5 * (
        observation @ observation + anchor.size * jnp.log(2 * jnp.pi)
    )
    chol_R = jnp.eye(anchor.size, dtype=root.dtype)
    return (
        -root,
        root @ anchor,
        chol_R,
        jnp.where(skip, jnp.nan, observation),
        jnp.where(skip, 0.0, correction),
    )


def init_prepare(
    init_log_density: LogDensity,
    init_linearization_point: ArrayLike,
    rtol: float | None = None,
    ignore_nan_dims: bool = False,
    key: KeyArray | None = None,
) -> LinearizedKalmanFilterState:
    """Prepare the initial state for the linearized Taylor Kalman filter.

    Args:
        init_log_density: Initial log density log p(x_0). For factorial models,
            this is the sum of the log densities for all factors.
        init_linearization_point: Linearization point for the initial log density.
        rtol: The relative tolerance for the singular values of precision matrices
            when passed to `symmetric_inv_sqrt` during linearization.
            Cutoff for small singular values; singular values smaller than
            `rtol * largest_singular_value` are treated as zero.
            The default is determined based on the floating point precision of the dtype.
            See https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.pinv.html.
        ignore_nan_dims: Whether to treat dimensions with NaN on the diagonal of the
            precision matrices (found via linearization) as missing and ignore all rows
            and columns associated with them.
        key: JAX random key - not used.

    Returns:
        State for the linearized Taylor Kalman filter.
            Contains mean, chol_cov (generalised Cholesky factor of covariance)
            and log_normalizing_constant.
    """
    linearization_point = jnp.asarray(init_linearization_point)

    # Handle factorial axis if present
    linearization_shape = linearization_point.shape
    flat_linearization_point = linearization_point.reshape(-1)

    def flat_init_log_density(_, flat_x):
        return init_log_density(flat_x.reshape(linearization_shape))

    _, m0, chol_P0 = linearize_log_density(
        flat_init_log_density,
        flat_linearization_point,
        flat_linearization_point,
        rtol=rtol,
        ignore_nan_dims=ignore_nan_dims,
    )
    m0 = m0.reshape(linearization_shape)

    if linearization_point.ndim > 1:
        chol_P0 = block_marginal_sqrt_cov(chol_P0, linearization_point.shape[-1])

    prior_state = linearized_kalman_filter_state_dummy_elem(
        mean=m0,
        chol_cov=chol_P0,
        log_normalizing_constant=jnp.array(0.0),
        model_inputs=None,
        mean_prev=dummy_tree_like(m0),
    )
    return prior_state


def filter_prepare(
    model_inputs: ArrayTreeLike,
    array_to_infer_shape: ArrayLike,
    key: KeyArray | None = None,
) -> LinearizedKalmanFilterState:
    """Prepare a state for a linearized Taylor Kalman filter step.

    Just passes through model inputs.

    Args:
        model_inputs: Model inputs.
        array_to_infer_shape: Array with shape matching state or mean, used to infer the
            state shape.
        key: JAX random key - not used.

    Returns:
        Prepared state for linearized Taylor Kalman filter.
    """
    model_inputs = tree.map(lambda x: jnp.asarray(x), model_inputs)
    dummy_mean = dummy_tree_like(jnp.asarray(array_to_infer_shape))
    dummy_chol_cov = dummy_tree_like(
        ShapeDtypeStruct(dummy_mean.shape + dummy_mean.shape[-1:], dummy_mean.dtype)
    )

    return linearized_kalman_filter_state_dummy_elem(
        mean=dummy_mean,
        chol_cov=dummy_chol_cov,
        log_normalizing_constant=jnp.array(0.0),
        model_inputs=model_inputs,
        mean_prev=dummy_mean,
    )


def filter_combine(
    state_1: LinearizedKalmanFilterState,
    state_2: LinearizedKalmanFilterState,
    get_dynamics_log_density: GetDynamicsLogDensity,
    get_observation_func: GetObservationFunc,
    rtol: float | None = None,
    ignore_nan_dims: bool = False,
) -> LinearizedKalmanFilterState:
    """Combine previous filter state with state prepared from latest model inputs.

    Applies linearized Taylor Kalman predict + filter update in covariance square
    root form.
    Not suitable for associative scan.

    Args:
        state_1: State from previous time step.
        state_2: State prepared (only access model_inputs attribute).
        get_dynamics_log_density: Function to get dynamics log density log p(x_t+1 | x_t)
            and linearization points (for the previous and current time points)
        get_observation_func: Function to get observation function (either conditional
            log density or log potential), linearization point and optional observation
            (not required for log potential functions).
        rtol: The relative tolerance for the singular values of precision matrices
            when passed to `symmetric_inv_sqrt` during linearization.
            Cutoff for small singular values; singular values smaller than
            `rtol * largest_singular_value` are treated as zero.
            The default is determined based on the floating point precision of the dtype.
            See https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.pinv.html.
        ignore_nan_dims: Whether to treat dimensions with NaN on the diagonal of the
            precision matrices (found via linearization) as missing and ignore all rows
            and columns associated with them.

    Returns:
        Predicted and updated linearized Taylor Kalman filter state.
            Contains mean, chol_cov (generalised Cholesky factor of covariance)
            and log_normalizing_constant.
    """
    log_dynamics_density, linearization_point_prev, linearization_point_curr = (
        get_dynamics_log_density(state_1, state_2.model_inputs)
    )

    F, c, chol_Q = linearize_log_density(
        log_dynamics_density,
        linearization_point_prev,
        linearization_point_curr,
        rtol=rtol,
        ignore_nan_dims=ignore_nan_dims,
    )

    # If both linearization points are all NaN, skip the predict step
    skip_predict_flag = jnp.logical_and(
        jnp.all(jnp.isnan(linearization_point_curr)),
        jnp.all(jnp.isnan(linearization_point_prev)),
    )
    F = jnp.where(skip_predict_flag, jnp.eye(F.shape[0]), F)
    c = jnp.where(skip_predict_flag, jnp.zeros_like(c), c)
    chol_Q = jnp.where(skip_predict_flag, jnp.zeros_like(chol_Q), chol_Q)

    predict_mean, predict_chol_cov = filtering.predict(
        state_1.mean, state_1.chol_cov, F, c, chol_Q
    )

    predict_state = linearized_kalman_filter_state_dummy_elem(
        mean=predict_mean,
        chol_cov=predict_chol_cov,
        log_normalizing_constant=state_1.log_normalizing_constant,
        model_inputs=state_2.model_inputs,
        mean_prev=state_1.mean,
    )

    observation_output = get_observation_func(predict_state, state_2.model_inputs)

    H, d, chol_R, observation, correction = process_observation(
        observation_output,
        rtol=rtol,
        ignore_nan_dims=ignore_nan_dims,
    )

    (update_mean, update_chol_cov), log_normalizing_constant = filtering.update(
        predict_mean,
        predict_chol_cov,
        H,
        d,
        chol_R,
        observation,
        log_normalizing_constant=correction,
    )

    return linearized_kalman_filter_state_dummy_elem(
        mean=update_mean,
        chol_cov=update_chol_cov,
        log_normalizing_constant=state_1.log_normalizing_constant
        + log_normalizing_constant,
        model_inputs=state_2.model_inputs,
        mean_prev=state_1.mean,
    )
