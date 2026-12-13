# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""NumPy's max/min family propagates NaN, fmax/fmin ignore it."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes import Reduce

# NaNs in the middle of rows and columns, so that later elements follow them
DATA = [[1.0, 5.0, np.nan, 2.0], [3.0, -1.0, 0.0, 4.0]]


def _run(func, *args, implementation=None):
    """Runs ``func`` as a DaCe program on copies of ``args`` and compares the result with NumPy."""
    expected = np.asarray(func(*args))
    func.__annotations__ = {name: dace.data.create_datadescriptor(a) for name, a in zip("AB", args)}
    sdfg = dace.program(func).to_sdfg(simplify=False)
    if implementation:
        reductions = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
        assert reductions
        for node in reductions:
            node.implementation = implementation
    result = sdfg(**{name: a.copy() for name, a in zip("AB", args)})
    np.testing.assert_array_equal(result, expected.reshape(result.shape))


def max_all(A):
    return np.max(A)


def min_all(A):
    return np.min(A)


def max_axis(A):
    return np.max(A, axis=0)


def min_axis(A):
    return np.min(A, axis=1)


def max_method(A):
    return A.max()


def min_method(A):
    return A.min()


def maximum_reduce(A):
    return np.maximum.reduce(A, axis=0)


def minimum_reduce(A):
    return np.minimum.reduce(A, axis=0)


def maximum(A, B):
    return np.maximum(A, B)


def minimum(A, B):
    return np.minimum(A, B)


def fmax(A, B):
    return np.fmax(A, B)


def fmin(A, B):
    return np.fmin(A, B)


def clip(A):
    return np.clip(A, 0, 3)


REDUCTIONS = [max_all, min_all, max_axis, min_axis, max_method, min_method, maximum_reduce, minimum_reduce]


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("func", REDUCTIONS)
def test_reduction(func, dtype):
    _run(func, np.array(DATA, dtype))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
@pytest.mark.parametrize("func", REDUCTIONS[:4])
def test_openmp_reduction(func, dtype):
    data = np.array(DATA)
    if dtype is np.int32:
        data = np.nan_to_num(data)
    _run(func, data.astype(dtype), implementation="OpenMP")


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("func", [maximum, minimum, fmax, fmin, clip])
def test_elementwise(func, dtype):
    A = np.array([np.nan, 1, np.nan, 2, -1, 4, 0, 5], dtype)
    B = np.array([1, np.nan, np.nan, 3, -2, 1, 0, 6], dtype)
    _run(func, *((A,) if func is clip else (A, B)))


@pytest.mark.parametrize("data", [[1, 5, np.nan, 2, 9, np.nan, 0, 3], [np.nan, 5, 1, 2, -9, 4, 0, 3]])
@pytest.mark.parametrize("func", ["argmax", "argmin"])
def test_argminmax(func, data):
    # Sequential: with several NaNs the parallel reduction does not fix which index arrives first
    @dace.program
    def argmax(A: dace.float64[8], out: dace.int32[1]):
        out[:] = np.argmax(A, result_type=dace.int32)

    @dace.program
    def argmin(A: dace.float64[8], out: dace.int32[1]):
        out[:] = np.argmin(A, result_type=dace.int32)

    sdfg = {"argmax": argmax, "argmin": argmin}[func].to_sdfg(simplify=False)
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.Sequential
    A = np.array(data, np.float64)
    out = np.zeros(1, np.int32)
    sdfg(A=A.copy(), out=out)
    assert out[0] == getattr(np, func)(A)


if __name__ == "__main__":
    for dtype in (np.float16, np.float32, np.float64):
        for func in REDUCTIONS:
            test_reduction(func, dtype)
        for func in (maximum, minimum, fmax, fmin, clip):
            test_elementwise(func, dtype)
    for dtype in (np.float16, np.float32, np.float64, np.int32):
        for func in REDUCTIONS[:4]:
            test_openmp_reduction(func, dtype)
    for data in ([1, 5, np.nan, 2, 9, np.nan, 0, 3], [np.nan, 5, 1, 2, -9, 4, 0, 3]):
        for func in ("argmax", "argmin"):
            test_argminmax(func, data)
