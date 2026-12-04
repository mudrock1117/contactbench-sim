import numpy as np

from force_bench.appendix_tasks._allen_key import (
    sat_overlap,
    sat_overlap_batch,
)


def _rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _compare(cases):
    Ra = np.stack([case[0] for case in cases])
    ca = np.stack([case[1] for case in cases])
    ha = np.stack([case[2] for case in cases])
    Rb = np.stack([case[3] for case in cases])
    cb = np.stack([case[4] for case in cases])
    hb = np.stack([case[5] for case in cases])
    expected = np.array([
        sat_overlap(*case) for case in cases])
    actual = sat_overlap_batch(Ra, ca, ha[0], Rb, cb, hb[0])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_sat_batch_contact_separation_penetration_and_threshold():
    eye = np.eye(3)
    half = np.array([0.01, 0.02, 0.03])
    cases = [
        (eye, np.zeros(3), half, eye, np.array([0.02, 0, 0]), half),
        (eye, np.zeros(3), half, eye, np.array([0.021, 0, 0]), half),
        (eye, np.zeros(3), half, eye, np.array([0.01925, 0, 0]), half),
        (eye, np.zeros(3), half, eye, np.array([0.019249999, 0, 0]), half),
    ]
    _compare(cases)


def test_sat_batch_random_rotations_matches_reference_axis_order():
    rng = np.random.RandomState(7)
    half = np.array([0.00875, 0.0076, 0.00925])
    cases = []
    for _ in range(128):
        qa = rng.normal(size=(3, 3))
        qb = rng.normal(size=(3, 3))
        Ra, _ = np.linalg.qr(qa)
        Rb, _ = np.linalg.qr(qb)
        if np.linalg.det(Ra) < 0:
            Ra[:, 0] *= -1
        if np.linalg.det(Rb) < 0:
            Rb[:, 0] *= -1
        cases.append((
            Ra, rng.uniform(-0.02, 0.02, 3), half,
            Rb, rng.uniform(-0.02, 0.02, 3), half,
        ))
    _compare(cases)


def test_sat_batch_parallel_axes_degenerate_cross_products():
    eye = np.eye(3)
    half = np.array([0.01, 0.01, 0.01])
    _compare([
        (eye, np.zeros(3), half, eye, np.zeros(3), half),
        (eye, np.zeros(3), half, eye, np.array([0, 0, 0.03]), half),
    ])
