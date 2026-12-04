import numpy as np

from policy_value_isomorph.sequence_outcomes import forced_values,greedy_path
from policy_value_isomorph.token_recovery import joint


def test_likelihood_greedy_and_expected_reward_choose_different_paths():
    p=np.array([[.55,.45,0,0],[.51,.49,0,0],[.01,.99,0,0],[1,0,0,0],[1,0,0,0]])
    assert greedy_path(p)==0
    assert joint(p).argmax()==5
    rewards=np.zeros((4,4))
    rewards[0,1]=1
    np.testing.assert_array_equal(forced_values(p,rewards),[.49,0,0,0])
