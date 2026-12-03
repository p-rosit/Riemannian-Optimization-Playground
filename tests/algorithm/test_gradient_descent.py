import pytest
from hypothesis import given, assume, strategies as st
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
    gap = data.draw(st.floats(0.05, 0.5))
    width = data.draw(st.floats(0.0, 99.0 * gap))
    offset = data.draw(st.floats(-1e3, 1e3))

    lam = np.empty(n)
    lam[:-1] = offset + width * np.sort(data.draw(arrays(np.float64, (n-1, ), elements=st.floats(0.0, 1.0))))
    lam[-1] = lam[-2] + gap
    spread = lam[-1] - lam[0]

    q, _ = np.linalg.qr(data.draw(arrays(np.float64, (n, n), elements=st.floats(-1e6, 1e6))))
    a = q @ np.diag(lam) @ q.T
    v = q[:, -1]
    f = rayleigh_quotient(a)  # we're minimizing `-x^T A x

    v_start = data.draw(arrays(np.float64, (n, ), elements=st.floats(-1.0, 1.0)))
    assume((v_norm := np.linalg.norm(v_start)) > 1e-3)
    v_start /= v_norm
    cos_angle = abs(v @ v_start)
    assume(cos_angle >= 1e-5)  # start is not orthogonal to solution
    assume(cos_angle <= 1.0 - 1e-5)  # start is not aligned with solution

    tol = 1e-6
    rho = 1 - gap / (2 * spread)
    tan_angle = np.sqrt(1 - cos_angle**2) / cos_angle
    max_steps = max(1, int(np.ceil(np.log(tol / (2 * spread * tan_angle)) / np.log(rho))) + 1)

    opt = ra.GradientDescent(
        step_size=1 / (2 * spread),
        max_steps=max_steps,
        gradient_threshold=tol,
    )
    r = opt.minimize(rm.Sphere(n - 1), f, v_start)

    assert r.converged is True

    assert r.value_opt is not None
    assert np.isclose(-lam[-1], r.value_opt, atol=tol**2 / gap + 1e-10 * spread)

    assert r.point_opt is not None
    assert np.isclose(np.abs(v @ r.point_opt), 1.0, atol=tol / gap)
