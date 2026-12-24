"""Provides model caches that can remove the most recent tokens."""

import dataclasses
from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import DynamicCache, PretrainedConfig
from transformers.cache_utils import (DummyLayer, DynamicLayer,
                                      DynamicSlidingWindowLayer,
                                      LinearAttentionLayer)

MAX_SNAPSHOTS = 16

_States = Dict[int, Optional[Tensor]]
_LayerSnapshot = Tuple[_States, _States, Tensor]
_Snapshots = Deque[Tuple[int, List[_LayerSnapshot]]]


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


def _find_snapshot(snapshots: _Snapshots,
                   length: int) -> Optional[List[_LayerSnapshot]]:
    """Drops snapshots of more than `length` tokens, returns the one of it."""
    while snapshots and snapshots[-1][0] > length:
        snapshots.pop()
    if not snapshots or snapshots[-1][0] != length:
        return None
    return snapshots[-1][1]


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
        self._snapshots: _Snapshots = deque(maxlen=MAX_SNAPSHOTS)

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
            snapshots = _find_snapshot(self._snapshots, length)
            if snapshots is None:
                return False
            for layer, snapshot in zip(recurrent_layers, snapshots):
                (layer.conv_states, layer.recurrent_states,
                 layer.cumulative_length_linear) = _clone_snapshot(snapshot)

        for layer in self.layers:
            if isinstance(layer, DynamicLayer):
                layer.crop(-n_tokens)

        self._length = length
        return True

    def to_row(self) -> '_Row':
        """Returns what a batch must know about this cache besides its layers.

        Raises:
            ValueError: If a layer has a type that cannot be batched.
        """
        if not self._can_restore_layers():
            raise ValueError(
                'The cache of this model does not support batches. '
                'Use `Generator.generate` instead.')
        return _Row(self._length, self._snapshots)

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


@dataclasses.dataclass
class _Row:
    """The state of one batch row.

    Attributes:
        length: The number of tokens in the cache.
        snapshots: The recent states of the recurrent layers.
    """
    length: int
    snapshots: _Snapshots


class BatchCache(DynamicCache):
    """A cache of several sequences that can be shortened independently.

    The newest tokens of all rows are in the last column. Shorter rows start
    with unused columns, which `attention_mask` hides.
    """

    def __init__(self) -> None:
        """Initializes a cache without rows."""
        super().__init__()
        self._rows: List[_Row] = []

    @property
    def lengths(self) -> List[int]:
        """The number of tokens in each row."""
        return [row.length for row in self._rows]

    def attention_mask(self) -> Tensor:
        """Returns the mask for processing one more token in every row."""
        lengths = torch.tensor(self.lengths)
        columns = torch.arange(max(self.lengths) + 1)
        return (columns >= lengths.max() - lengths[:, None]).long()

    def add_row(self, cache: RollbackCache) -> None:
        """Adds a sequence as the last row.

        Args:
            cache: The cache of the sequence, which must not be used afterwards.

        Raises:
            ValueError: If the cache has a layer that cannot be batched.
        """
        row = cache.to_row()
        if not self._rows:
            self.layers = cache.layers
            self._rows.append(row)
            return

        width = max(*self.lengths, row.length)
        for layer, new_layer in zip(self.layers, cache.layers):
            if isinstance(layer, LinearAttentionLayer):
                for states, new_states in ((layer.conv_states,
                                            new_layer.conv_states),
                                           (layer.recurrent_states,
                                            new_layer.recurrent_states)):
                    for i, state in states.items():
                        if state is not None:
                            states[i] = torch.cat([state, new_states[i]])
            elif isinstance(layer, DynamicLayer):
                layer.keys = _concatenate(layer.keys, new_layer.keys, width)
                layer.values = _concatenate(layer.values, new_layer.values,
                                            width)
        self._rows.append(row)

    def keep_rows(self, indices: Sequence[int]) -> None:
        """Removes all rows except the given ones."""
        width = max(self.lengths)
        self._rows = [self._rows[i] for i in indices]
        if not self._rows:
            return

        for layer in self.layers:
            if isinstance(layer, LinearAttentionLayer):
                for states in (layer.conv_states, layer.recurrent_states):
                    for i, state in states.items():
                        if state is not None:
                            states[i] = state[indices]
            elif isinstance(layer, DynamicLayer):
                layer.keys = layer.keys[indices]
                layer.values = layer.values[indices]
        self._drop_unused_columns(width)

    def save(self) -> None:
        """Records that the model processed one more token in every row."""
        recurrent_layers = self._recurrent_layers()
        for i, row in enumerate(self._rows):
            row.length += 1
            if recurrent_layers:
                row.snapshots.append((row.length, [
                    _clone_snapshot(
                        (_select_row(layer.conv_states, i),
                         _select_row(layer.recurrent_states,
                                     i), layer.cumulative_length_linear))
                    for layer in recurrent_layers
                ]))

    def rollback(self, index: int, n_tokens: int) -> bool:
        """Removes the last tokens of a row.

        Args:
            index: The index of the row.
            n_tokens: The number of tokens to remove.

        Returns:
            Whether the tokens were removed. If not, the row is no longer usable
            and its remaining tokens must be processed again.
        """
        row = self._rows[index]
        length = row.length - n_tokens
        if length <= 0:
            return False

        recurrent_layers = self._recurrent_layers()
        if recurrent_layers:
            snapshots = _find_snapshot(row.snapshots, length)
            if snapshots is None:
                return False
            for layer, snapshot in zip(recurrent_layers, snapshots):
                _write_row(layer.conv_states, index, snapshot[0])
                _write_row(layer.recurrent_states, index, snapshot[1])

        width = max(self.lengths)
        first = width - row.length
        for layer in self.layers:
            if isinstance(layer, DynamicLayer):
                for tensor in (layer.keys, layer.values):
                    kept = tensor[index, :, first:width - n_tokens].clone()
                    tensor[index, :, first + n_tokens:] = kept

        row.length = length
        self._drop_unused_columns(width)
        return True

    def _drop_unused_columns(self, width: int) -> None:
        """Removes the leading columns that no row uses."""
        n_unused = width - max(self.lengths)
        if n_unused == 0:
            return
        for layer in self.layers:
            if isinstance(layer, DynamicLayer):
                layer.keys = layer.keys[:, :, n_unused:]
                layer.values = layer.values[:, :, n_unused:]

    def _recurrent_layers(self) -> List[LinearAttentionLayer]:
        """Returns the layers whose state must be restored from snapshots."""
        return [
            layer for layer in self.layers
            if isinstance(layer, LinearAttentionLayer)
        ]


def _concatenate(rows: Tensor, new_row: Tensor, width: int) -> Tensor:
    """Joins keys or values after padding them on the left to `width`."""
    return torch.cat([
        F.pad(tensor, (0, 0, width - tensor.shape[-2], 0))
        for tensor in (rows, new_row)
    ])


def _select_row(states: _States, index: int) -> _States:
    """Returns the states of one row."""
    return {
        i: None if state is None else state[index:index + 1]
        for i, state in states.items()
    }


def _write_row(states: _States, index: int, row_states: _States) -> None:
    """Overwrites the states of one row."""
    for i, state in states.items():
        if state is not None:
            state[index] = row_states[i][0]
