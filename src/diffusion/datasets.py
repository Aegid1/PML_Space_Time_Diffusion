"""Disk-backed trajectory dataset."""
import os
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


class HDF5Dataset(Dataset):
    """Read one coordinate frame per access without caching frames in memory.

    Each process opens its own read-only HDF5 handle on first access.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._file = None
        self._coordinates = None
        self._pid = None
        with h5py.File(self.path, "r") as data:
            self.n_samples = len(data["coordinates"])

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        if index < 0:
            index += self.n_samples
        if not 0 <= index < self.n_samples:
            raise IndexError(index)
        if self._file is None or self._pid != os.getpid():
            self.close()
            self._file = h5py.File(self.path, "r")
            self._coordinates = self._file["coordinates"]
            self._pid = os.getpid()
        return torch.from_numpy(self._coordinates[index]).float()

    def close(self):
        if getattr(self, "_file", None) is not None:
            self._file.close()
        self._file = None
        self._coordinates = None
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_file=None, _coordinates=None, _pid=None)
        return state

    def __del__(self):
        self.close()
