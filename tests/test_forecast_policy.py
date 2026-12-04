import numpy as np

from policy_value_isomorph.forecast_policy import Tape, conditional_mean, menu_probabilities, series, train_forecaster


def test_passive_forecast_interventions_and_history_order():
    tape = Tape((1.,2.,-1.,0.))
    h = tape.initial()
    left, loss = tape.reveal(h,1.)
    right, other = tape.reveal(h,-1.)
    assert left.observations == right.observations and left.actions != right.actions
    assert (loss,other) == (4.,0.)
    assert tape.reveal(left,2.)[0].observations[-1] == (-1.,0.)
    history,actual = series(np.random.default_rng(1),4)
    np.testing.assert_array_equal(history[:,1:,1],actual[:,:-1])
    assert conditional_mean(np.array([2.,1.])) == .85-1.1
    source = train_forecaster(10)
    mu = source.center(history)
    options = np.stack((mu-1,mu+.2),axis=-1)
    np.testing.assert_allclose(source.menu(history,options),mu+.2)
    probs = menu_probabilities(mu,source.width,options)
    np.testing.assert_allclose(probs.sum(-1),1.)
