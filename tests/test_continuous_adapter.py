from dataclasses import asdict
import json
import pytest

from policy_value_isomorph.continuous_adapter import ContinuousAdapter, History


def test_history_dependent_continuous_round_trip():
    adapter = ContinuousAdapter(
        ((-2, 2),),
        lambda h: (sum(v[0] for v in h.observations),),
        lambda h, a: (h.observations[-1][0] + a[0],),
    )
    start = History(((0.25,),))
    follow = adapter.transition(start, adapter.action(start))
    observed = json.loads(json.dumps(asdict(follow)))
    replay = History(**{k: tuple(map(tuple, v)) for k, v in observed.items()})
    assert replay == follow and adapter.action(replay) == (0.75,)
    assert adapter.encode(replay) == (2, 1, 1, 0.25, 0.25, 0.5)
    assert "sample_candidates" in adapter.capabilities
    menu = adapter.candidates(replay, draws=7, seed=3)
    assert menu == adapter.candidates(replay, draws=7, seed=3)
    assert menu.closest_distance((0,), adapter.distance) == min(abs(a[0]) for a in menu.values)
    with pytest.raises(ValueError):
        adapter.transition(start, (2.1,))
