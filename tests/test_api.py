import math
from importlib.metadata import version

import numpy as np
import pytest

from lebre import ALGORITHM_VERSION, CORE_ALGORITHM_VERSION, Event, Forecast, Lebre, LebreCore, __version__


def _data(T=3000, seed=0):
    rng = np.random.default_rng(seed); X = rng.standard_normal((T, 2))
    y = 0.8 * np.r_[np.zeros(3), X[:-3, 0]] + 0.3 * rng.standard_normal(T)
    return X, y


def test_versions():
    assert __version__ == version("lebre")
    assert ALGORITHM_VERSION == "LEBRE v0.55"
    assert CORE_ALGORITHM_VERSION == "LEBRE v0.52-r1"


def test_predict_observe_equals_step():
    X, y = _data()
    a, b = Lebre(2), Lebre(2)
    for t in range(len(y)):
        fa = a.predict(X[t]); a.observe(y[t])
        fb = b.step(X[t], y[t])
        assert fa.t == fb.t and np.array_equal([fa.value, fa.lower, fa.upper], [fb.value, fb.lower, fb.upper], equal_nan=True)


def test_forecast_and_interval():
    X, y = _data()
    m = Lebre(2)
    f0 = m.predict(X[0])
    assert isinstance(f0, Forecast) and math.isnan(f0.lower) and f0.t == 0
    m.observe(y[0])
    for t in range(1, len(y)):
        f = m.step(X[t], y[t])
    assert f.lower <= f.value <= f.upper
    assert 0.8 < m.coverage < 0.98


def test_call_order_is_enforced():
    m = Lebre(1)
    with pytest.raises(RuntimeError):
        m.observe(1.0)
    m.predict([0.0])
    with pytest.raises(RuntimeError):
        m.predict([0.0])


def test_input_validation():
    m = Lebre(2)
    with pytest.raises(ValueError):
        m.predict([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        Lebre(0)


def test_missing_target_and_inputs():
    X, y = _data(500)
    m = Lebre(2)
    for t in range(len(y)):
        x = X[t].copy()
        if t % 50 == 0:
            x[1] = np.nan
        f = m.step(x, None if t % 7 == 0 else y[t])
        assert math.isfinite(f.value)


def test_events_and_structure_are_reported():
    X, y = _data(8000)
    m = Lebre(2)
    for t in range(len(y)):
        m.step(X[t], y[t])
    assert all(isinstance(e, Event) for e in m.events)
    acc = [e for e in m.events if e.outcome == "accepted"]
    assert any(e.added == "x0" for e in acc)
    assert "x0" in m.structure
    resp = m.response("x0")
    assert all(isinstance(seg, tuple) for seg, _ in resp)
    assert "x0" in m.equivalent_inputs("x0")
    assert 100 < m.cost_per_step < 2000


def test_save_load_roundtrip(tmp_path):
    X, y = _data(2000)
    a = Lebre(2, season=24)
    for t in range(1000):
        a.step(X[t], y[t])
    p = tmp_path / "state.pkl"; a.save(p)
    b = Lebre.load(p)
    for t in range(1000, 2000):
        fa, fb = a.step(X[t], y[t]), b.step(X[t], y[t])
        assert np.array_equal([fa.value, fa.lower, fa.upper], [fb.value, fb.lower, fb.upper], equal_nan=True)


def test_load_rejects_foreign_pickle(tmp_path):
    import pickle
    p = tmp_path / "x.pkl"; pickle.dump({"a": 1}, open(p, "wb"))
    with pytest.raises(ValueError):
        Lebre.load(p)


def test_reference_validation_and_default():
    assert Lebre(1).reference == "persistence" and Lebre(1, season=24).reference == "seasonal"
    assert Lebre(1, reference="zero").reference == "zero"
    with pytest.raises(ValueError):
        Lebre(1, reference="seasonal")
    with pytest.raises(ValueError):
        Lebre(1, reference="mean")


def test_layer_weights_and_gate_events():
    X, y = _data(3000)
    m = Lebre(2)
    for t in range(len(y)):
        m.step(X[t], y[t])
    w = m.layer_weights
    assert set(w) == {"m1", "m1_inputs", "h", "w", "s"} and 0.0 <= w["m1"] <= 1.0 and 0.0 < w["s"] < 1.0
    assert abs(sum(w["h"]) - 1) < 1e-12 and abs(sum(w["w"]) - 1) < 1e-12
    assert all(e.added in ("adaptive", "reference") for e in m.events if e.change == "gate")
    assert m.cost_per_step > LebreCore(2).cost_per_step if LebreCore(2).n_steps else True


def test_core_state_files_of_0_1_0_still_load(tmp_path):
    X, y = _data(500)
    a = LebreCore(2)
    for t in range(500):
        a.step(X[t], y[t])
    p = tmp_path / "core.pkl"; a.save(p)
    b = Lebre.load(p)
    assert isinstance(b, LebreCore) and b.n_steps == 500


V053 = dict(dormancy=False, cheap_equivalents=False, triggered_removal=False, anchored=False)


@pytest.mark.parametrize("flags", [dict(dormancy=d, cheap_equivalents=c, triggered_removal=r, anchored=a)
                                   for d in (False, True) for c in (False, True) for r in (False, True)
                                   for a in (False, True) if not a or (c and r)])
def test_save_load_roundtrip_for_every_combination(tmp_path, flags):
    X, y = _data(1600)
    a = Lebre(2, **flags)
    for t in range(800):
        a.step(X[t], y[t])
    p = tmp_path / "state.pkl"; a.save(p)
    b = Lebre.load(p)
    assert type(b.core._core) is type(a.core._core) and (b.dormancy, b.cheap_equivalents, b.triggered_removal,
                                                          b.anchored) == (
        flags["dormancy"], flags["cheap_equivalents"], flags["triggered_removal"], flags["anchored"])
    for t in range(800, 1600):
        fa, fb = a.step(X[t], y[t]), b.step(X[t], y[t])
        assert np.array_equal([fa.value, fa.lower, fa.upper], [fb.value, fb.lower, fb.upper], equal_nan=True)


def test_dormancy_state():
    X, y = _data(6000)
    m = Lebre(2)
    for t in range(len(y)):
        m.step(X[t], y[t])
    st = m.dormancy_state
    assert set(st) == {"dormant", "sleeps", "wakes", "trials", "dormant_steps"} and st["sleeps"] >= 1
    assert Lebre(2, dormancy=False).dormancy_state is None and Lebre(2, core_only=True).dormancy_state is None


def test_state_files_of_0_2_0_still_load_and_go_on_as_v053(tmp_path):
    import pickle
    X, y = _data(1600)
    a, ref = Lebre(2, **V053), Lebre(2, **V053)
    for t in range(800):
        a.step(X[t], y[t]); ref.step(X[t], y[t])
    for k in V053:                                     # a Lebre of lebre 0.2.0 has none of these attributes
        del a.__dict__[k]
    p = tmp_path / "v020.pkl"
    pickle.dump({"format": "lebre-state", "version": 2, "model": a}, open(p, "wb"))
    b = Lebre.load(p)
    assert (b.dormancy, b.cheap_equivalents, b.triggered_removal) == (False, False, False) and b.dormancy_state is None
    for t in range(800, 1600):
        assert b.step(X[t], y[t]).value == ref.step(X[t], y[t]).value
    assert "dormancy=False" in repr(b)


def test_flags_off_is_v053_and_defaults_are_v055():
    m = Lebre(2)
    assert (m.dormancy, m.cheap_equivalents, m.triggered_removal, m.anchored) == (True, True, True, True)
    assert type(m.core._core).__name__ == "AnchoredCore" and type(m._m1).__name__ == "DormantPrecisionExpert"
    assert type(Lebre(2, anchored=False).core._core).__name__ == "TriggeredRemovalCheapCore"
    with pytest.raises(ValueError):
        Lebre(2, triggered_removal=False)
    v = Lebre(2, **V053)
    assert type(v.core._core).__name__ == "Core" and type(v._m1).__name__ == "PrecisionExpert"


def test_state_files_of_0_3_0_still_load_and_go_on_as_v054(tmp_path):
    import pickle
    X, y = _data(1600)
    a, ref = Lebre(2, anchored=False), Lebre(2, anchored=False)
    for t in range(800):
        a.step(X[t], y[t]); ref.step(X[t], y[t])
    del a.__dict__["anchored"]                         # a Lebre of lebre 0.3.0 has no such attribute
    p = tmp_path / "v030.pkl"
    pickle.dump({"format": "lebre-state", "version": 3, "model": a}, open(p, "wb"))
    b = Lebre.load(p)
    assert b.anchored is False and type(b.core._core).__name__ == "TriggeredRemovalCheapCore"
    for t in range(800, 1600):
        assert b.step(X[t], y[t]).value == ref.step(X[t], y[t]).value
