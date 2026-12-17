"""Reusable tmpfs array transport across the models' different Python environments.

The receiver takes an owned copy: native agents may retain or modify observations
after replying, so views of a reusable shared buffer would corrupt their history.
No multiprocessing resource tracker or model-specific dependency is required.
"""
from __future__ import annotations

import mmap
from pathlib import Path

import numpy as np


class ArrayWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.stream = self.path.open('w+b')
        self.mapping = None
        self.capacity = 0

    def pack(self, arrays):
        entries, offset = {}, 0
        for name, value in arrays.items():
            value = np.asarray(value)
            if value.dtype.hasobject or value.dtype.fields:
                raise ValueError('Model transport requires non-object, unstructured arrays')
            offset = (offset + 63) // 64 * 64
            entries[name] = dict(offset=offset, shape=list(value.shape), dtype=value.dtype.str)
            offset += value.nbytes
        required = max(offset, 1)
        if required > self.capacity:
            if self.mapping is not None:
                self.mapping.close()
            self.capacity = max(mmap.PAGESIZE, 1 << (required - 1).bit_length())
            self.stream.truncate(self.capacity)
            self.mapping = mmap.mmap(self.stream.fileno(), self.capacity)
        for name, entry in entries.items():
            np.copyto(np.ndarray(entry['shape'], dtype=entry['dtype'],
                buffer=self.mapping, offset=entry['offset']), np.asarray(arrays[name]))
        return dict(format='mmap_v1', path=str(self.path), capacity=self.capacity, entries=entries)

    def close(self):
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        self.stream.close()


class ArrayReader:
    def __init__(self):
        self.mapping = None
        self.identity = None

    def unpack(self, payload):
        if isinstance(payload, str):
            with np.load(payload, allow_pickle=False) as packed:
                return {key: packed[key] for key in packed.files}
        if payload['format'] != 'mmap_v1':
            raise ValueError('Unknown model array transport')
        identity = (payload['path'], payload['capacity'])
        if identity != self.identity:
            self.close()
            with open(payload['path'], 'rb') as stream:
                self.mapping = mmap.mmap(stream.fileno(), payload['capacity'], access=mmap.ACCESS_READ)
            self.identity = identity
        return {name: np.ndarray(entry['shape'], dtype=entry['dtype'], buffer=self.mapping,
            offset=entry['offset']).copy() for name, entry in payload['entries'].items()}

    def close(self):
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        self.identity = None
