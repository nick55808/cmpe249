"""Merge single-demo seed files into one Mimic source dataset (demo_0..demo_N-1). Usage: tq_merge.py OUT seed1.hdf5 [seed2.hdf5 ...]"""
import sys, h5py
out, srcs = sys.argv[1], sys.argv[2:]
fo = h5py.File(out, "w"); go = fo.create_group("data"); total = 0
for i, p in enumerate(srcs):
    fi = h5py.File(p, "r")
    if i == 0:
        for k, v in fi["data"].attrs.items(): go.attrs[k] = v
    names = list(fi["data"].keys()); assert len(names) == 1, (p, names)
    fi["data"].copy(fi["data"][names[0]], go, name=f"demo_{i}")
    total += int(fi["data"][names[0]].attrs["num_samples"]); fi.close()
go.attrs["total"] = total; fo.close()
print("wrote", out, len(srcs), "demos,", total, "samples")
