"""Minimal NIfTI-1 (``.nii.gz``) reader, sufficient for the XDen-1K volumes."""
from __future__ import annotations

import gzip
import struct

import numpy as np

_DTYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}


def load_nifti(path):
    """Read a gzip-compressed NIfTI-1 file.

    Returns
    -------
    data : ndarray in Fortran (x, y, z) index order, scaled by the header slope / intercept
    voxel_sizes : tuple of floats (header ``pixdim``)
    """
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dim = struct.unpack(endian + "8h", raw[40:56])
    (datatype,) = struct.unpack(endian + "h", raw[70:72])
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    offset, slope, intercept = struct.unpack(endian + "3f", raw[108:120])
    shape = dim[1:1 + dim[0]]
    data = np.frombuffer(raw, dtype=np.dtype(endian + _DTYPES[datatype]), count=int(np.prod(shape)),
                         offset=int(offset)).reshape(shape, order="F")
    if slope not in (0.0, 1.0) or intercept != 0.0:
        data = data * (slope if slope != 0 else 1.0) + intercept
    return data, pixdim[1:1 + dim[0]]
