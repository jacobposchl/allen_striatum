"""Recording discovery, source identity, and compressed scientific arrays."""
import hashlib
import json
import math
from pathlib import Path
import re

import h5py
import numpy as np


def discover(root):
    root = Path(root).expanduser().resolve()
    found = {}
    for asset in sorted(root.iterdir()):
        if not asset.is_dir():
            continue
        match = re.match(r"ecephys_(\d+)_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})", asset.name)
        if not match:
            continue
        animal, session = match.groups()
        for path in sorted([*asset.glob("*.nwb"), *(asset / "nwb").glob("*.nwb")]):
            rec = re.search(r"experiment(\d+)_recording(\d*)\.nwb$", path.name)
            if not rec or not path.is_dir():
                continue
            recording = f"experiment{rec[1]}_recording{rec[2]}"
            key = (animal, session, recording)
            item = dict(animal=animal, session=session, recording=recording,
                        asset=str(asset), source=str(path),
                        id=f"{animal}_{session}_{recording}")
            if key in found and not asset.name.endswith("_nwb"):
                continue
            found[key] = item
    if not found:
        raise ValueError(f"No active NWB-Zarr recordings found in {root}")
    return [found[k] for k in sorted(found)]


def sidecars(item):
    result = {}
    for name in ("session.json", "data_description.json", "subject.json", "processing.json"):
        path = Path(item["asset"]) / name
        if path.is_file():
            result[name] = json.loads(path.read_text())
    return result


def source_identity(item):
    """Content identity of source metadata plus every chunk's size/mtime.

    Array values receive independent SHA256 digests during conversion. This
    cheaper signature detects normal source changes before an existing output
    is reused, without rereading the entire dataset on each invocation.
    """
    root = Path(item["source"])
    digest = hashlib.sha256(json.dumps(sidecars(item), sort_keys=True).encode())
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        digest.update(f"{path.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        if path.name.startswith(".z"):
            digest.update(path.read_bytes())
    # Recording placement also depends on acquisition sample-clock metadata.
    # Include every acquisition in this asset because a later recording uses
    # its primary recording's clock as well as its own.
    asset = Path(item["asset"])
    clocks = [*asset.glob("curated/*/numpysorting_info.json"),
              *asset.glob("curated/*/spikes.npy"),
              *asset.glob("postprocessed/*/recording_info/.zattrs")]
    for path in sorted(clocks):
        stat = path.stat()
        digest.update(f"{path.relative_to(asset)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        if path.suffix != ".npy":
            digest.update(path.read_bytes())
    return digest.hexdigest()


def data_group(parent, name):
    group = parent.create_group(name, track_order=True)
    group.attrs.update(object="Data", absolute_start=0.0)
    return group


def blocks(array, target_bytes=16 * 1024**2):
    if array.ndim == 0:
        yield ()
        return
    # Zarr source chunks keep large waveform/LFP reads bounded, even when one
    # complete first-axis row exceeds the target buffer size.
    chunks = array.chunks or array.shape
    sizes = [max(1, min(int(c), max(1, int(n)))) for c, n in zip(chunks, array.shape)]
    while math.prod(sizes) * max(array.dtype.itemsize, 8) > target_bytes:
        axis = int(np.argmax(sizes))
        sizes[axis] = max(1, sizes[axis] // 2)
    for index in np.ndindex(*(math.ceil(n / c) for n, c in zip(array.shape, sizes))):
        yield tuple(slice(i*c, min((i+1)*c, n)) for i, c, n in zip(index, sizes, array.shape))


def normalized(value):
    value = np.asarray(value)
    if value.dtype.kind in "OU":
        def text(x):
            if isinstance(x, bytes):
                return x.decode("utf-8")
            if isinstance(x, (str, np.str_)):
                return str(x)
            raise TypeError(f"Unsupported non-text object in source array: {type(x)}")
        return np.asarray([text(x) for x in value.flat], dtype=object).reshape(value.shape)
    return value


def hash_update(digest, value):
    value = normalized(value)
    if value.dtype.kind == "O":
        for entry in value.flat:
            encoded = entry.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    else:
        digest.update(np.ascontiguousarray(value).tobytes())


def copy_array(source, target, name=None, timestamp_cache=None):
    """Copy scientific numeric/text arrays with lossless compression and checksums."""
    name = name or source.name.rsplit("/", 1)[-1]
    codecs = [c.get_config().get("id") for c in (getattr(source, "filters", None) or [])]
    if source.dtype.kind == "O" and "vlen-utf8" not in codecs:
        raise ValueError(f"NWB references require an explicit mapping: {source.name}")
    dtype = h5py.string_dtype("utf-8") if source.dtype.kind in "OU" else source.dtype
    if timestamp_cache is not None:
        values = normalized(source[:])
        key = (hashlib.sha256(values.tobytes()).hexdigest(), values.dtype.str, values.shape)
        if key in timestamp_cache:
            target[name] = target.file[timestamp_cache[key]]
            return target[name]
    options = {}
    if source.ndim and all(source.shape):
        chunks = [max(1, min(c, n)) for c, n in zip(source.chunks or source.shape, source.shape)]
        while math.prod(chunks) * max(source.dtype.itemsize, 8) > 1024**2:
            axis = int(np.argmax(chunks))
            chunks[axis] = max(1, chunks[axis] // 2)
        options = dict(chunks=tuple(chunks), compression="lzf", shuffle=source.dtype.kind not in "OU")
    result = target.create_dataset(name, shape=source.shape, dtype=dtype, **options)
    digest = hashlib.sha256()
    for selection in blocks(source):
        values = normalized(source[selection])
        result[selection] = values
        reread = result.asstr()[selection] if source.dtype.kind in "OU" else result[selection]
        equal = (np.array_equal(values, reread, equal_nan=True) if values.dtype.kind in "fc"
                 else np.array_equal(values, reread))
        if not equal:
            raise ValueError(f"Source/output mismatch: {result.name}")
        hash_update(digest, values)
    result.attrs.update(source_path=source.name.lstrip("/"), source_sha256=digest.hexdigest())
    for field, value in source.attrs.items():
        if field not in {"object_id", "namespace", "neurodata_type", "zarr_dtype"} and isinstance(value, (str, int, float, bool)):
            result.attrs[field] = value
    if timestamp_cache is not None:
        timestamp_cache[key] = result.name
    return result
