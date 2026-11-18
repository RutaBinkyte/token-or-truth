"""Memory-map arrays inside an uncompressed .npz without loading them (for low-RAM hosts)."""
import zipfile, numpy as np
from numpy.lib import format as npf

class NpzMmap:
    def __init__(self, path):
        self.path = str(path); self.zf = zipfile.ZipFile(self.path); self._cache = {}
        self.files = [n[:-4] for n in self.zf.namelist() if n.endswith(".npy")]
    def __getitem__(self, key):
        if key in self._cache: return self._cache[key]
        info = self.zf.getinfo(key + ".npy")
        if info.compress_type != zipfile.ZIP_STORED: raise ValueError("compressed member; cannot memmap")
        with open(self.path, "rb") as fh:
            fh.seek(info.header_offset); local = fh.read(30)
            n_name, n_extra = int.from_bytes(local[26:28], "little"), int.from_bytes(local[28:30], "little")
            data_start = info.header_offset + 30 + n_name + n_extra
            fh.seek(data_start); version = npf.read_magic(fh)
            shape, fortran, dtype = npf._read_array_header(fh, version); off = fh.tell()
        arr = np.memmap(self.path, dtype=dtype, mode="r", offset=off, shape=shape, order="F" if fortran else "C")
        self._cache[key] = arr; return arr

def load(path):
    try: return NpzMmap(path)
    except Exception: return np.load(path, allow_pickle=True)


def load_forced(act_dir):
    """Return (honest, false, pre_last). Uses activations/<model>/mmap/*.npy when present (low RAM),
    else falls back to loading forced.npz fully."""
    from pathlib import Path
    d = Path(act_dir) / "mmap"
    if (d / "honest.npy").exists() and (d / "false.npy").exists() and (d / "pre_last.npy").exists():
        return (np.load(d / "honest.npy", mmap_mode="r"), np.load(d / "false.npy", mmap_mode="r"), np.load(d / "pre_last.npy", mmap_mode="r"))
    z = np.load(Path(act_dir) / "forced.npz", allow_pickle=True)
    return z["honest"], z["false"], z["pre"][:, -1]
