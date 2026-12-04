from dataclasses import asdict, replace
import json
from random import Random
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


def test_restricted_query_uses_the_supplied_rule_and_checks_the_menu():
    history = History(((0.0,),))
    adapter = ContinuousAdapter(((-2.0, 2.0),), lambda h: (0.0,), lambda h, a: a)
    assert "constrained" not in adapter.capabilities
    with pytest.raises(NotImplementedError):
        adapter.constrained(history, ((1.0,),), Random(0))
    custom = replace(adapter, choose_menu=lambda h, offered, rng: offered[-1])
    assert "constrained" in custom.capabilities
    assert custom.constrained(history, ((0.0,), (2.0,)), Random(1)) == (2.0,)
    for invalid in ((), ((0.0,), (0.0,)), ((3.0,),), ((0.0, 1.0),)):
        with pytest.raises(ValueError):
            custom.constrained(history, invalid, Random(0))
    with pytest.raises(ValueError):
        replace(custom, choose_menu=lambda h, offered, rng: (1.0,)).constrained(
            history, ((0.0,),), Random(1)
        )
