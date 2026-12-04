import numpy as np

from policy_value_isomorph.hidden_units import choices, gradients, linear, tail


def test_final_unit_change_is_readout_weight_times_activity_change():
    first_weight = np.array([[1.0, -0.2], [0.4, 1.0]])
    params = [
        (first_weight, np.array([-0.1, 0.0])),
        (np.array([[2.0, 1.0], [-3.0, 0.5]]), np.array([0.25, 0.1])),
    ]
    h = np.array([[1.0, 2.0], [2.0, 1.0]])
    final = np.maximum(h @ first_weight + params[0][1], 0)
    grad = gradients([h, final], [None, *params])
    old = tail(final, params[-1:])
    donor = final.copy()
    donor[:, 1] = final[::-1, 1]
    np.testing.assert_allclose(
        tail(donor, params[-1:]) - old, grad[-1][:, 1] * (donor[:, 1] - final[:, 1])
    )
    np.testing.assert_allclose(tail(h + 0.001, params) - tail(h, params), 0.001 * grad[0].sum(1))


def test_move_replacement_masks_illegal_scores_and_keeps_lowest_legal_tie():
    values = np.array([[100.0, 1.0, 2.0], [1.0, 1.0, 0.0]])
    mask = np.array([[False, True, True], [True, True, True]])
    flip, rank = choices(values, mask, np.array([1, 1]), np.array([2.0, 1.1]))
    np.testing.assert_array_equal(flip, [True, True])
    np.testing.assert_array_equal(rank, [-1, -1])


def test_probe_centers_on_fitting_cases_even_when_the_test_mean_shifts():
    train = np.array([[0.0], [1.0], [2.0]])
    np.testing.assert_allclose(linear(train, 2 * train + 5, np.array([[10.0]]), penalty=0), [[25.0]])
