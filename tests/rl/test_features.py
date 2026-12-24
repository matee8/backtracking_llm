# pylint: disable=missing-module-docstring
# pylint: disable=missing-function-docstring

import numpy as np
import pytest
import torch

from backtracking_llm.rl import features


@pytest.mark.parametrize('position, chosen_probability', [(0, 0.75), (1, 0.25)])
def test_observation_contains_state_features(position, chosen_probability):
    observation = features.compute_observation(torch.tensor([0.75, 0.25]),
                                               position=position,
                                               step_count=5,
                                               max_seq_length=20,
                                               history=['a', 'b', 'a', 'a'])

    entropy = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    np.testing.assert_allclose(observation,
                               [0.25, 0.75, entropy, 0.5, chosen_probability],
                               rtol=1e-6)
