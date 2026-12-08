# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Deterministic keyed sums without atomics (bit-identical run to run).

A float ``atomic_add`` accumulates in thread-arrival order, so two runs of one step round differently. The per-key sums
here are fixed-order instead:

1. the records are sorted by key with a stable radix sort (within a key, records keep their index order);
2. each chunk of ``CHUNK`` sorted records is summed sequentially by one thread, which writes the partial sum of every
   key segment ending inside the chunk at the segment's last position;
3. one thread per key adds the chunk partials of its segment in chunk order.

Every association depends only on the record indices and keys, never on scheduling. Records with key ``< 0`` or
``>= key_count`` are ignored; keys without records get a zero sum. No host synchronization, CUDA-graph capturable
(the radix sort runs over the record capacity, a host constant).
"""

from __future__ import annotations

import warp as wp
from warp.fem import cache

__all__ = ["SegmentedSum", "segment_bounds"]

CHUNK = wp.constant(64)
"""Sorted records summed sequentially per thread in the first level (the second level adds one partial per chunk)."""

DIRECT_KEYS = 64
"""Up to this many keys, tiles stride over the records per key (two launches, no sort): the cost ``keys x records``
stays below a sort's passes. Both paths are fixed-order (each deterministic); larger key sets sort."""

DIRECT_SPAN = 16
"""Records per lane of one direct-path block: a block covers ``DIRECT_SPAN * tile`` consecutive records of one key, so
long record arrays spread over many blocks instead of one serial tile per key."""

_TILE = 128
"""Threads of a per-key tile (CUDA; CPU blocks are single threads)."""


@wp.kernel
def _sort_inputs(keys: wp.array[int], key_count: int, sort_keys: wp.array[int], sort_index: wp.array[int]):
    i = wp.tid()
    k = keys[i]
    if k < 0 or k >= key_count:
        k = key_count
    sort_keys[i] = k
    sort_index[i] = i


@wp.kernel
def segment_bounds(sort_keys: wp.array[int], count: int, key_count: int, start: wp.array[int], end: wp.array[int]):
    i = wp.tid()
    k = sort_keys[i]
    if k >= key_count:
        return
    if i == 0:
        start[k] = i
    elif sort_keys[i - 1] != k:
        start[k] = i
    if i == count - 1:
        end[k] = i + 1
    elif sort_keys[i + 1] != k:
        end[k] = i + 1


def _make_kernels(dtype):
    @cache.dynamic_kernel(suffix=dtype.__name__)
    def chunk_partials(
        sort_keys: wp.array[int],
        sort_index: wp.array[int],
        values: wp.array[dtype],
        count: int,
        key_count: int,
        partial: wp.array[dtype],
    ):
        c = wp.tid()
        begin = c * CHUNK
        stop = wp.min(begin + CHUNK, count)
        acc = dtype(0.0)
        i = begin
        while i < stop:
            k = sort_keys[i]
            if k < key_count:
                acc += values[sort_index[i]]
                last = bool(i + 1 == stop)
                if not last:
                    last = sort_keys[i + 1] != k
                if last:
                    partial[i] = acc
                    acc = dtype(0.0)
            i += 1

    @cache.dynamic_kernel(suffix=dtype.__name__)
    def key_sums(
        start: wp.array[int],
        end: wp.array[int],
        partial: wp.array[dtype],
        scale: float,
        out: wp.array[dtype],
    ):
        k = wp.tid()
        b = start[k]
        e = end[k]
        acc = dtype(0.0)
        if e > b:
            c = b // CHUNK
            c_last = (e - 1) // CHUNK
            while c <= c_last:
                acc += partial[wp.min((c + 1) * CHUNK, e) - 1]
                c += 1
        out[k] = scale * acc

    @cache.dynamic_kernel(suffix=dtype.__name__)
    def direct_partials(
        keys: wp.array[int],
        values: wp.array[dtype],
        count: int,
        groups: int,
        span: int,
        partial: wp.array[dtype],
    ):
        """Block ``(key, group)``: lanes stride over the group's records in index order, then a tile reduction."""
        b, lane = wp.tid()
        k = b // groups
        begin = (b % groups) * span
        stop = wp.min(begin + span, count)
        acc = dtype(0.0)
        i = begin + lane
        while i < stop:
            if keys[i] == k:
                acc += values[i]
            i += wp.block_dim()
        total = wp.tile_sum(wp.tile(acc, preserve_type=True))
        if lane == 0:
            partial[b] = wp.tile_extract(total, 0)

    @cache.dynamic_kernel(suffix=dtype.__name__)
    def direct_totals(partial: wp.array[dtype], groups: int, scale: float, out: wp.array[dtype]):
        """Block per key: the group partials in group order (lane stride), then a tile reduction."""
        k, lane = wp.tid()
        acc = dtype(0.0)
        g = lane
        while g < groups:
            acc += partial[k * groups + g]
            g += wp.block_dim()
        total = wp.tile_sum(wp.tile(acc, preserve_type=True))
        if lane == 0:
            out[k] = scale * wp.tile_extract(total, 0)

    @cache.dynamic_kernel(suffix=dtype.__name__)
    def segment_sums(
        start: wp.array[int],
        end: wp.array[int],
        sort_index: wp.array[int],
        values: wp.array[dtype],
        scale: float,
        out: wp.array[dtype],
    ):
        """One thread per key: its sorted segment in order (short segments, see :meth:`SegmentedSum.reduce_prepared`)."""
        k = wp.tid()
        acc = dtype(0.0)
        for i in range(start[k], end[k]):
            acc += values[sort_index[i]]
        out[k] = scale * acc

    return chunk_partials, key_sums, (direct_partials, direct_totals), segment_sums


_KERNELS = {}


def _kernels(dtype):
    k = _KERNELS.get(dtype)
    if k is None:
        k = _make_kernels(dtype)
        _KERNELS[dtype] = k
    return k


class SegmentedSum:
    """Reusable buffers of the deterministic keyed sum of ``dtype`` records (see the module docstring).

    ``capacity``: records per call (host constant); ``key_count``: number of output keys. Buffers grow on demand
    (outside graph capture) when a call needs more.
    """

    def __init__(self, dtype, capacity: int = 0, key_count: int = 0, device=None):
        self.dtype = dtype
        self.device = wp.get_device(device)
        self._capacity = 0
        self._key_count = 0
        self._prepared = (0, 0)
        self.require(capacity, key_count)

    def require(self, capacity: int, key_count: int):
        capacity = max(1, int(capacity))
        key_count = max(1, int(key_count))
        with wp.ScopedDevice(self.device):
            if capacity > self._capacity:
                self.sort_keys = wp.empty(2 * capacity, dtype=int)
                self.sort_index = wp.empty(2 * capacity, dtype=int)
                self.partial = wp.empty(capacity, dtype=self.dtype)
                self._capacity = capacity
            if key_count > self._key_count:
                self.start = wp.empty(key_count, dtype=int)
                self.end = wp.empty(key_count, dtype=int)
                self._key_count = key_count
            direct = self._direct_groups(self._capacity) * min(self._key_count, DIRECT_KEYS)
            if direct > getattr(self, "_direct_size", 0):
                self.direct_partial = wp.empty(direct, dtype=self.dtype)
                self._direct_size = direct

    def _direct_tile(self) -> int:
        return _TILE if self.device.is_cuda else 1

    def _direct_groups(self, count: int) -> int:
        span = DIRECT_SPAN * self._direct_tile()
        return max(1, (int(count) + span - 1) // span)

    def prepare(self, keys: wp.array, key_count: int, count: int | None = None):
        """Sort ``keys`` once; :meth:`reduce_prepared` then sums any number of value arrays with these keys."""
        count = int(keys.shape[0] if count is None else count)
        key_count = int(key_count)
        self.require(count, key_count)
        self._prepared = (count, key_count)
        if count == 0 or key_count == 0:
            return
        device = self.device
        wp.launch(_sort_inputs, dim=count, inputs=[keys, key_count], outputs=[self.sort_keys, self.sort_index],
                  device=device)
        wp.utils.radix_sort_pairs(self.sort_keys, self.sort_index, count, end_bit=int(key_count).bit_length())
        self.start.zero_()
        self.end.zero_()
        wp.launch(segment_bounds, dim=count, inputs=[self.sort_keys, count, key_count],
                  outputs=[self.start, self.end], device=device)

    def reduce_prepared(self, values: wp.array, out: wp.array, scale: float = 1.0, short_segments: bool = False):
        """``out[k] = scale * sum(values[i] for keys[i] == k)`` with the keys of the last :meth:`prepare`.

        ``short_segments``: every key holds a bounded handful of records (e.g. the fine nodes of a 2 x 2 x 2 block), so one
        thread per key sums its segment directly (one launch)."""
        count, key_count = self._prepared
        if key_count == 0:
            return
        if count == 0:
            out.zero_()
            return
        chunk_partials, key_sums, _direct, segment_sums = _kernels(self.dtype)
        if short_segments:
            wp.launch(segment_sums, dim=key_count, inputs=[self.start, self.end, self.sort_index, values, float(scale)],
                      outputs=[out], device=self.device)
            return
        wp.launch(chunk_partials, dim=(count + CHUNK - 1) // CHUNK,
                  inputs=[self.sort_keys, self.sort_index, values, count, key_count], outputs=[self.partial],
                  device=self.device)
        wp.launch(key_sums, dim=key_count, inputs=[self.start, self.end, self.partial, float(scale)], outputs=[out],
                  device=self.device)

    def reduce(self, keys: wp.array, values: wp.array, out: wp.array, count: int | None = None, scale: float = 1.0):
        """``out[k] = scale * sum(values[i] for i < count if keys[i] == k)`` for every ``k < out.shape[0]``."""
        key_count = int(out.shape[0])
        count = int(keys.shape[0] if count is None else count)
        if 0 < key_count <= DIRECT_KEYS and count > 0:
            _chunk, _key, (direct_partials, direct_totals), _segment = _kernels(self.dtype)
            self.require(count, key_count)
            tile = self._direct_tile()
            groups = self._direct_groups(count)
            wp.launch(direct_partials, dim=(key_count * groups, tile),
                      inputs=[keys, values, count, groups, DIRECT_SPAN * tile], outputs=[self.direct_partial],
                      block_dim=tile, device=self.device)
            wp.launch(direct_totals, dim=(key_count, tile), inputs=[self.direct_partial, groups, float(scale)],
                      outputs=[out], block_dim=tile, device=self.device)
            return
        self.prepare(keys, key_count, count)
        self.reduce_prepared(values, out, scale)
