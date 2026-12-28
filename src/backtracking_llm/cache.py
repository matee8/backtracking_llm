"""Provides model caches that can remove the most recent tokens."""

import copy
import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import DynamicCache, PretrainedConfig
from transformers.cache_utils import (CacheLayerMixin, DummyLayer, DynamicLayer,
                                      DynamicSlidingWindowLayer,
                                      LinearAttentionLayer)

# Snapshots are large, so only a few are kept: the one of the prompt, the newest
# ones, and a few at multiples of `SNAPSHOT_SPACING` tokens.
N_RECENT_SNAPSHOTS = 4
N_SPACED_SNAPSHOTS = 4
SNAPSHOT_SPACING = 64

_States = Dict[int, Optional[Tensor]]
_LayerSnapshot = Tuple[_States, _States]
_Snapshot = Tuple[int, List[_LayerSnapshot]]


def _clone_states(states: _States) -> _States:
    """Copies the state tensors of a recurrent layer."""
    return {
        index: None if state is None else state.clone()
        for index, state in states.items()
    }


def _copy_layers(layers: List[_LayerSnapshot]) -> List[_LayerSnapshot]:
    """Copies the states of a snapshot."""
    return [(_clone_states(conv_states), _clone_states(recurrent_states))
            for conv_states, recurrent_states in layers]


def _restore_layer(layer: LinearAttentionLayer, snapshot: _LayerSnapshot,
                   length: int) -> None:
    """Returns a recurrent layer to the state after `length` tokens."""
    conv_states, recurrent_states = snapshot
    # Models update layer states in place, so the snapshot must be copied.
    layer.conv_states = _clone_states(conv_states)
    layer.recurrent_states = _clone_states(recurrent_states)
    layer.cumulative_length_linear = torch.full_like(
        layer.cumulative_length_linear, length)


def _recurrent(layers: Sequence[CacheLayerMixin]) -> List[LinearAttentionLayer]:
    """Selects the layers whose state must be restored from snapshots."""
    return [
        layer for layer in layers if isinstance(layer, LinearAttentionLayer)
    ]


def _add_snapshot(snapshots: List[_Snapshot], length: int,
                  layers: List[_LayerSnapshot]) -> None:
    """Adds a snapshot and drops the ones that are no longer kept."""
    snapshots.append((length, layers))
    older = snapshots[:-N_RECENT_SNAPSHOTS]
    spaced = [s for s in older[1:] if s[0] % SNAPSHOT_SPACING == 0]
    snapshots[:] = (older[:1] + spaced[-N_SPACED_SNAPSHOTS:] +
                    snapshots[-N_RECENT_SNAPSHOTS:])


def _find_snapshot(snapshots: List[_Snapshot],
                   length: int) -> Optional[_Snapshot]:
    """Drops snapshots of more than `length` tokens, returns the newest."""
    while snapshots and snapshots[-1][0] > length:
        snapshots.pop()
    return snapshots[-1] if snapshots else None


class RollbackCache(DynamicCache):
    """A dynamic cache that can return to an earlier sequence length.

    Attention layers keep every token, so they can always be cropped. This
    includes sliding window layers, where the attention mask of the model still
    applies the window. Recurrent and convolutional layers overwrite their
    state, so the cache keeps snapshots of some earlier states.

    Attributes:
        length: The number of tokens in the cache.
    """
    # Transformers declares states that are never None here as optional.
    layers: List[Any]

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
        self.length = 0
        self._snapshots: List[_Snapshot] = []

    def save(self, length: int) -> None:
        """Records the current state, so that `rollback` can return to it.

        Args:
            length: The number of tokens the model has processed.
        """
        self.length = length
        recurrent_layers = _recurrent(self.layers)
        if recurrent_layers:
            _add_snapshot(self._snapshots, length,
                          [(_clone_states(layer.conv_states),
                            _clone_states(layer.recurrent_states))
                           for layer in recurrent_layers])

    def rollback(self, n_tokens: int) -> bool:
        """Removes the last tokens.

        Without a snapshot of the exact length, more tokens are removed. The
        model must process everything after `length` again.

        Args:
            n_tokens: The number of tokens to remove.

        Returns:
            Whether the tokens were removed. If not, the cache is no longer
            usable and all remaining tokens must be processed again.
        """
        length = self.length - n_tokens
        if length <= 0 or not self._can_restore_layers():
            return False

        recurrent_layers = _recurrent(self.layers)
        if recurrent_layers:
            snapshot = _find_snapshot(self._snapshots, length)
            if snapshot is None:
                return False
            length, states = snapshot
            for layer, layer_states in zip(recurrent_layers, states):
                _restore_layer(layer, layer_states, length)

        for layer in self.layers:
            if isinstance(layer, DynamicLayer):
                layer.crop(length - self.length)

        self.length = length
        return True

    def load(self, length: int, layers: List[CacheLayerMixin],
             snapshots: List[_Snapshot]) -> None:
        """Replaces the content of the cache.

        Args:
            length: The number of tokens in the layers.
            layers: The layers, which must not be used elsewhere.
            snapshots: Earlier states of the recurrent layers.
        """
        self.length = length
        self.layers = layers
        self._snapshots = snapshots

    def to_row(self) -> '_Row':
        """Returns what a batch must know about this cache besides its layers.

        Raises:
            ValueError: If a layer has a type that cannot be batched.
        """
        if not self._can_restore_layers():
            raise ValueError(
                'The cache of this model does not support batches. '
                'Use `Generator.generate` instead.')
        return _Row(self.length, self._snapshots)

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
        snapshots: Earlier states of the recurrent layers.
    """
    length: int
    snapshots: List[_Snapshot]


class BatchCache(DynamicCache):
    """A cache of several sequences that can be shortened independently.

    The newest tokens of all rows are in the last column. Shorter rows start
    with unused columns, which `attention_mask` hides.
    """
    layers: List[Any]

    def __init__(self, config: PretrainedConfig, keep_snapshots: bool) -> None:
        """Initializes a cache without rows.

        Args:
            config: The configuration of the model that will use the cache.
            keep_snapshots: Whether to save the states that `rollback` needs for
                recurrent layers.
        """
        super().__init__()
        self._config = config
        self._keep_snapshots = keep_snapshots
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
        # Copying all rows at once needs fewer operations than one by one. The
        # snapshots of the rows are views of that copy.
        states = []
        if self._keep_snapshots:
            states = [(_clone_states(layer.conv_states),
                       _clone_states(layer.recurrent_states))
                      for layer in _recurrent(self.layers)]
        for i, row in enumerate(self._rows):
            row.length += 1
            if not states:
                continue
            layers = [(_select_row(conv, i), _select_row(recurrent, i))
                      for conv, recurrent in states]
            if row.length % SNAPSHOT_SPACING == 0:
                # This snapshot can be kept for long. As a view, it would keep
                # the states of the whole batch in memory.
                layers = _copy_layers(layers)
            _add_snapshot(row.snapshots, row.length, layers)

    def rollback(self, index: int, n_tokens: int) -> bool:
        """Removes the last tokens of a row.

        Args:
            index: The index of the row.
            n_tokens: The number of tokens to remove.

        Returns:
            Whether the tokens were removed. If not, the row must leave the
            batch, and `copy_row` returns what can still be used of it.
        """
        row = self._rows[index]
        length = row.length - n_tokens
        snapshot = _find_snapshot(row.snapshots, length)
        if length <= 0:
            return False

        recurrent_layers = _recurrent(self.layers)
        if recurrent_layers:
            if snapshot is None or snapshot[0] != length:
                return False
            for layer, states in zip(recurrent_layers, snapshot[1]):
                _write_row(layer.conv_states, index, states[0])
                _write_row(layer.recurrent_states, index, states[1])
            # Repeated rollbacks can keep these for long as well.
            row.snapshots[-N_RECENT_SNAPSHOTS:] = [
                (saved_length, _copy_layers(layers))
                for saved_length, layers in row.snapshots[-N_RECENT_SNAPSHOTS:]
            ]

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

    def copy_row(self, index: int) -> Optional[RollbackCache]:
        """Copies a row as it was at its newest snapshot.

        Returns:
            A cache of the row, or None if it has no snapshot.
        """
        row = self._rows[index]
        if not row.snapshots:
            return None

        length, states = row.snapshots[-1]
        first = max(self.lengths) - row.length
        cache = RollbackCache(self._config)
        cache.load(length, [copy.copy(layer) for layer in self.layers],
                   row.snapshots)
        for layer in cache.layers:
            if isinstance(layer, DynamicLayer):
                columns = slice(first, first + length)
                layer.keys = layer.keys[index:index + 1, :, columns].clone()
                layer.values = layer.values[index:index + 1, :, columns].clone()
        for layer, layer_states in zip(_recurrent(cache.layers), states):
            _restore_layer(layer, layer_states, length)
        return cache

    def _drop_unused_columns(self, width: int) -> None:
        """Removes the leading columns that no row uses."""
        n_unused = width - max(self.lengths)
        if n_unused == 0:
            return
        for layer in self.layers:
            if isinstance(layer, DynamicLayer):
                layer.keys = layer.keys[:, :, n_unused:]
                layer.values = layer.values[:, :, n_unused:]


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
            state[index] = cast(Tensor, row_states[i])[0]
