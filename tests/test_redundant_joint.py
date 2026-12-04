import pytest

pytest.importorskip("scipy")
from policy_value_isomorph.continuous_adapter import History
from policy_value_isomorph.redundant_joint import allocate, enumeration, robot


def test_equal_net_torque_and_changed_motor_cost():
    data = enumeration()
    assert data["distinct_net_commands"] == 9
    assert data["equal_net_pairs_per_state"] == 30
    assert data["max_return_difference"] == data["max_state_distance"] == 0
    assert data["max_first_step_squared_motor_effort_difference"] == 2
    assert allocate(1.25, True) == (1, 0.25)
    with pytest.raises(ValueError):
        robot(True).transition(History(((0.0, 0.0),)), (1.5, -0.5))
