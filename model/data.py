"""Disk-backed trajectory datasets with per-sample transformations."""
import os
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_PATHS = {"aldp": "aldp/AImplicitUnconstrained/traj0.h5", "mueller_brown": "mueller_brown/traj0.h5"}


class HDF5Dataset(Dataset):
    """Read one coordinate frame and apply its transformation on every access.

    Construction reads only metadata. Each process opens its own read-only file
    on first access, retaining it until close() or destruction. No frames are cached.
    """

    def __init__(self, path, start=0, stop=None, transformation=None):
        self.path = Path(path)
        self.transformation = transformation
        self._file = None
        self._coordinates = None
        self._pid = None
        with h5py.File(self.path, "r") as data:
            n_samples = len(data["coordinates"])
        self.start = start
        self.stop = n_samples if stop is None else stop

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._file is None or self._pid != os.getpid():
            self.close()
            self._file = h5py.File(self.path, "r")
            self._coordinates = self._file["coordinates"]
            self._pid = os.getpid()
        # HDF5 indexing returns an independent NumPy array; float() matches the model dtype.
        sample = torch.from_numpy(self._coordinates[self.start + index]).float()
        return self.transformation(sample) if self.transformation is not None else sample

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


def load_datasets(dataset="aldp", transformation=None, n_train=None, n_test=None, root=DATA_DIR, validation_transformation=None):
    """Return re-iterable disk-backed training/test splits, without reading frames.

    transformation runs on each training fetch. 
    Validation is unaugmented unless validation_transformation is provided. 
    """
    path = Path(root) / DATA_PATHS[dataset]
    with h5py.File(path, "r") as data:
        n_samples = len(data["coordinates"])
    n_train = int(0.8 * n_samples) if n_train is None else n_train
    n_test = n_samples - n_train if n_test is None else n_test
    return HDF5Dataset(path, 0, n_train, transformation), HDF5Dataset(path, n_samples - n_test, n_samples, validation_transformation)
