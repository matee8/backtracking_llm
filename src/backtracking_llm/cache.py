"""Provides a model cache that can remove the most recent tokens."""

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from torch import Tensor
from transformers import DynamicCache, PretrainedConfig
from transformers.cache_utils import (DummyLayer, DynamicLayer,
                                      DynamicSlidingWindowLayer,
                                      LinearAttentionLayer)

MAX_SNAPSHOTS = 16

_States = Dict[int, Optional[Tensor]]
_LayerSnapshot = Tuple[_States, _States, Tensor]


def _clone_states(states: _States) -> _States:
    """Copies the state tensors of a recurrent layer."""
    return {
        index: None if state is None else state.clone()
        for index, state in states.items()
    }


def _clone_snapshot(snapshot: _LayerSnapshot) -> _LayerSnapshot:
    """Copies a snapshot, because models update layer states in place."""
    conv_states, recurrent_states, length = snapshot
    return (_clone_states(conv_states), _clone_states(recurrent_states),
            length.clone())


class RollbackCache(DynamicCache):
    """A dynamic cache that can return to an earlier sequence length.

    Attention layers keep every token, so they can always be cropped. This
    includes sliding window layers, where the attention mask of the model still
    applies the window. Recurrent and convolutional layers overwrite their
    state, so the cache keeps snapshots of their most recent states.
    """

    def __init__(self, config: PretrainedConfig) -> None:
        """Initializes an empty cache.

        Args:
            config: The configuration of the model that will use the cache.
        """
        super().__init__(config=config)

        self.layers = [
            DynamicLayer()
            if layer.__class__ is DynamicSlidingWindowLayer else layer
            for layer in self.layers
        ]
        self._length = 0
        self._snapshots: Deque[Tuple[int, List[_LayerSnapshot]]] = deque(
            maxlen=MAX_SNAPSHOTS)

    def save(self, length: int) -> None:
        """Records the current state, so that `rollback` can return to it.

        Args:
            length: The number of tokens the model has processed.
        """
        self._length = length
        recurrent_layers = self._recurrent_layers()
        if recurrent_layers:
            self._snapshots.append((length, [
                _clone_snapshot((layer.conv_states, layer.recurrent_states,
                                 layer.cumulative_length_linear))
                for layer in recurrent_layers
            ]))

    def rollback(self, n_tokens: int) -> bool:
        """Removes the last tokens.

        Args:
            n_tokens: The number of tokens to remove.

        Returns:
            Whether the tokens were removed. If not, the cache is no longer
            usable and the remaining tokens must be processed again.
        """
        length = self._length - n_tokens
        if length <= 0 or not self._can_restore_layers():
            return False

        recurrent_layers = self._recurrent_layers()
        if recurrent_layers:
            while self._snapshots and self._snapshots[-1][0] > length:
                self._snapshots.pop()
            if not self._snapshots or self._snapshots[-1][0] != length:
                return False
            for layer, snapshot in zip(recurrent_layers,
                                       self._snapshots[-1][1]):
                (layer.conv_states, layer.recurrent_states,
                 layer.cumulative_length_linear) = _clone_snapshot(snapshot)

        for layer in self.layers:
            if isinstance(layer, DynamicLayer):
                layer.crop(-n_tokens)

        self._length = length
        return True

    def _recurrent_layers(self) -> List[LinearAttentionLayer]:
        """Returns the layers whose state must be restored from snapshots."""
        return [
            layer for layer in self.layers
            if isinstance(layer, LinearAttentionLayer)
        ]

    def _can_restore_layers(self) -> bool:
        """Checks that no layer has a type with unknown rollback behavior."""
        return all(
            type(layer) in (DynamicLayer, LinearAttentionLayer, DummyLayer)
            for layer in self.layers)
