"""Read-only raw Zarr I/O for preprocessing."""
import os
from pathlib import Path

import zarr


def discard_cache(fd):
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


class StreamingStore(zarr.DirectoryStore):
    def __getitem__(self, key):
        try:
            with open(Path(self.path) / key, "rb") as handle:
                value = handle.read()
                discard_cache(handle.fileno())
                return value
        except (FileNotFoundError, IsADirectoryError) as error:
            raise KeyError(key) from error


def open_source(path):
    store = StreamingStore(str(path))
    if ".zmetadata" in store:
        return zarr.open_consolidated(store, mode="r")
    return zarr.open_group(store, mode="r")
