import pytest
from hypothesis import given, assume, settings, strategies as st
from hypothesis.extra.numpy import arrays
import numpy as np
import riemopt.manifold as rm
import riemopt.algorithm as ra
from .utils import rayleigh_quotient


def test_diagonal_matrix():
    a = np.diag([2.0, 3.0, -1.0])
    f = rayleigh_quotient(a)

    opt = ra.GradientDescent(
        step_size=1e-3,
        max_steps=5000,
        gradient_threshold=1e-3,
    )

    r = opt.minimize(rm.Sphere(2), f, np.array([1.0, 1.0, 1.0]) / np.sqrt(3))

    assert r.converged is True

    assert r.value_opt is not None
    assert np.isclose(-3.0, r.value_opt)

    assert r.point_opt is not None
    np.testing.assert_almost_equal(
        np.array([0.0, 1.0, 0.0]),
        np.abs(r.point_opt),
        decimal=3,
    )


def test_operation_count():
    a = np.diag([2.0, 3.0, -1.0])
    f = rayleigh_quotient(a)

    opt = ra.GradientDescent(
        step_size=1e-3,
        max_steps=1,
        gradient_threshold=1e-3,
    )

    r = opt.minimize(rm.Sphere(2), f, np.array([1.0, 1.0, 1.0]) / np.sqrt(3))

    assert len(r.history) == 2
    assert r.evals.function_evals == 0
    assert r.evals.gradient_evals == 1


@given(data=st.data(), n=st.integers(min_value=3, max_value=30))
def test_global_convergence(data, n: int):
    gap = data.draw(st.floats(0.05, 0.5))  # = lam_0 - lam_1
    width = data.draw(st.floats(0.0, 99.0 * gap))  # ~ lam_0 - lam_{n-1}
    offset = data.draw(st.floats(-1e3, 1e3))

    lam = np.empty(n)
    lam[1:] = offset + width * np.sort(data.draw(arrays(np.float64, (n-1, ), elements=st.floats(0.0, 1.0))))[::-1]
    lam[0] = lam[1] + gap
    # lam[0] = max(lam_i), lam[-1] = min(lam_i)
    spread = lam[0] - lam[-1]

    q, _ = np.linalg.qr(data.draw(arrays(np.float64, (n, n), elements=st.floats(-1e6, 1e6))))
    a = q @ np.diag(lam) @ q.T
    v = q[:, 0]
    f = rayleigh_quotient(a)  # we're minimizing `-x^T A x`

    theta = data.draw(st.floats(0.0, np.pi / 2 - 1e-5))

    w = data.draw(arrays(np.float64, (n, ), elements=st.floats(-1.0, 1.0)))
    w -= (v @ w) * v  # remove component along v
    w_norm = np.linalg.norm(w)
    w = w / w_norm if w_norm > 1e-8 else q[:, -1]  # just pick a random vector if aligned

    v_start = np.cos(theta) * v + np.sin(theta) * w
    v_start /= np.linalg.norm(v_start)  # remove rounding error

    tol = 1e-6
    rho = 1 - gap / (2 * spread)
    tan_angle = max(np.tan(theta), 1e-300)  # theta == 0 is allowed
    max_steps = max(1, int(np.ceil(np.log(tol / (2 * spread * tan_angle)) / np.log(rho))) + 1)

    opt = ra.GradientDescent(
        step_size=1 / (2 * spread),
        max_steps=max_steps,
        gradient_threshold=tol,
    )
    r = opt.minimize(rm.Sphere(n - 1), f, v_start)

    assert r.converged is True

    assert r.value_opt is not None
    assert np.isclose(-lam[0], r.value_opt, atol=tol**2 / gap + 1e-10 * spread)

    assert r.point_opt is not None
    assert np.isclose(np.abs(v @ r.point_opt), 1.0, atol=tol / gap)


@settings(deadline=400)
@given(data=st.data(), n=st.integers(3, 20), scale=st.floats(0.1, 1.5))
def test_convergence_rate(data, n: int, scale: float):
    gap = data.draw(st.floats(0.05, 0.5))  # = lam_0 - lam_1
    width = data.draw(st.floats(0.0, 99.0 * gap))  # ~ lam_0 - lam_{n-1}
    offset = data.draw(st.floats(-1e3, 1e3))

    lam = np.empty(n)
    lam[1:] = offset + width * np.sort(data.draw(arrays(np.float64, (n-1, ), elements=st.floats(0.0, 1.0))))[::-1]
    lam[0] = lam[1] + gap
    # lam[0] = max(lam_i), lam[-1] = min(lam_i)
    spread = lam[0] - lam[-1]

    q, _ = np.linalg.qr(data.draw(arrays(np.float64, (n, n), elements=st.floats(-1e6, 1e6))))
    a = q @ np.diag(lam) @ q.T
    v_optimal = q[:, 0]
    f = rayleigh_quotient(a)  # we're minimizing `-x^T A x`

    lipschitz_constant = 2 * (lam[0] - lam[-1])
    step_size = scale / lipschitz_constant
    convergence_factors = np.abs(1 - 2 * step_size * (lam[0] - lam[1:]))

    # start close to optimal point to guarantee linear convergence rate (if
    # correctly implemented)
    theta = data.draw(st.floats(1e-3, np.pi / 10))

    w = data.draw(arrays(np.float64, (n, ), elements=st.floats(-1.0, 1.0)))
    w -= (v_optimal @ w) * v_optimal  # remove component along v
    w_norm = np.linalg.norm(w)
    w = w / w_norm if w_norm > 1e-8 else q[:, -1]  # just pick a random vector if aligned

    v_start = np.cos(theta) * v_optimal + np.sin(theta) * w
    v_start /= np.linalg.norm(v_start)  # remove rounding error

    tol = 1e-6
    rho = max(convergence_factors.max(), 1e-3)
    tan_angle = np.tan(theta)
    max_steps = max(1, int(np.ceil(np.log(tol / (2 * spread * tan_angle)) / np.log(rho))) + 10)

    opt = ra.GradientDescent(
        step_size=step_size,
        max_steps=max_steps,
        gradient_threshold=tol,
    )
    r = opt.minimize(rm.Sphere(n - 1), f, v_start)

    V = np.array([s.point for s in r.history])
    dot_product = V @ v_optimal
    angle = np.arctan2(np.linalg.norm(V - np.outer(dot_product, v_optimal), axis=1), dot_product)
    mask = (1e-8 < angle) & (angle < 1e-4)  # don't use steps that are too far away or too close
    mask = mask[1:] & mask[:-1]
    assume(mask.sum() >= 1)

    ratios = angle[1:][mask] / angle[:-1][mask]

    # Q-linear convergence since limsup e_{k+1} / e_k <= \mu
    rtol = 1e-5
    assert ratios.max() <= convergence_factors.max() * (1 + rtol)
