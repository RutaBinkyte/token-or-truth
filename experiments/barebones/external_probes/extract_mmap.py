"""Stream-decompress forced.npz members into plain .npy files for memory-mapped access.
Writes activations/<model>/mmap/{honest,false,pre_last}.npy. pre_last keeps only the final input position."""
import sys, zipfile, numpy as np, io, time
from pathlib import Path
from numpy.lib import format as npf
act = Path(sys.argv[1]); out = act / "mmap"; out.mkdir(exist_ok=True)
zf = zipfile.ZipFile(act / "forced.npz"); t0 = time.time()
for key in ["honest", "false", "pre"]:
    with zf.open(key + ".npy") as fh:
        version = npf.read_magic(fh); shape, fortran, dtype = npf._read_array_header(fh, version)
        assert not fortran
        if key == "pre":
            n, K, L, H = shape; dst = np.lib.format.open_memmap(out / "pre_last.npy", mode="w+", dtype=dtype, shape=(n, L, H))
            row_bytes = K * L * H * dtype.itemsize
            for i in range(n):
                buf = fh.read(row_bytes); row = np.frombuffer(buf, dtype=dtype).reshape(K, L, H); dst[i] = row[-1]
        else:
            n = shape[0]; dst = np.lib.format.open_memmap(out / f"{key}.npy", mode="w+", dtype=dtype, shape=shape)
            row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
            for i in range(n):
                dst[i] = np.frombuffer(fh.read(row_bytes), dtype=dtype).reshape(shape[1:])
        dst.flush(); del dst
    print(key, shape, f"{time.time()-t0:.0f}s", flush=True)
print("done", act.name)
