import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from lebre._core import Core, _bounded_square, _screen_component, SCREEN_W


@pytest.mark.parametrize("xy,xx,yy,expected", [
    (1e175, 1e175, 1e175, 1.0),
    (5e174, 1e175, 1e175, 0.25),
    (1e-150, 1e-100, 1e-100, 1e-288),
    (math.inf, 1.0, 1.0, 0.0),
    (1.0, -1.0, 1.0, 0.0),
])
def test_screen_arithmetic(xy, xx, yy, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert _screen_component(xy, xx, yy) == pytest.approx(expected, abs=0)


def test_all_structural_screen_paths_preserve_order_and_are_finite():
    ss = SimpleNamespace(sr_xy=np.array([1e175, 5e174]), sr_xx=np.full(2, 1e175), sr_yy=np.float64(1e175),
                         sc_xy=np.array([[1e175], [5e174]]), sc_xx=np.full((2, 1), 1e175), sc_yy=np.array([1e175]),
                         sp={("split", 0, 1, 3): (1e175, 1e175, 1e175)})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        a = Core.screen_stat(ss, ("res",))
        b = Core.screen_stat(ss, ("in", 0))
        c = Core.screen_stat(ss, ("split", 0, 1, 3))
    assert a == b == pytest.approx(1.25 / (SCREEN_W / (2 - SCREEN_W)))
    assert a > c > 0


@pytest.mark.parametrize("error,scale,expected", [
    (1e200, 1e-140, 1.0), (1e-220, 2e-220, 0.25),
    (1e200, 2e200, 0.25), (-1.0, 2.0, 0.25),
    (0.0, 1e-220, 0.0), (1.0, 0.0, 1.0),
])
def test_bounded_loss_boundary(error, scale, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert _bounded_square(np.float64(error), np.float64(scale)) == expected
