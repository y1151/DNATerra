"""Resolve a positional copy_file_range implementation for the host ABI."""

from collections.abc import Callable
from functools import cache
import os
import struct
import sys


_COPY_FILE_RANGE_X86_64 = 326
_OFF_T_MIN = -(1 << 63)
_OFF_T_MAX = (1 << 63) - 1
_SIZE_T_MAX = (1 << 64) - 1


@cache
def copy_file_range_function() -> Callable[[int, int, int, int, int], int] | None:
    """Use Python's wrapper when available, then the Linux x86-64 LP64 syscall."""
    native = getattr(os, "copy_file_range", None)
    if native is not None:
        return native
    if sys.platform != "linux" or struct.calcsize("P") != 8 or os.uname().machine != "x86_64":
        return None

    try:
        import ctypes

        syscall = ctypes.CDLL(None, use_errno=True).syscall
    except (ImportError, AttributeError, OSError):
        return None

    # syscall takes the number as a fixed argument and platform-typed varargs.
    syscall.argtypes = (ctypes.c_long,)
    syscall.restype = ctypes.c_long

    def copy_range(src: int, dst: int, count: int, offset_src: int, offset_dst: int) -> int:
        if not (_OFF_T_MIN <= offset_src <= _OFF_T_MAX and _OFF_T_MIN <= offset_dst <= _OFF_T_MAX):
            raise OverflowError("copy_file_range offset is outside signed 64-bit range")
        if not 0 <= count <= _SIZE_T_MAX:
            raise OverflowError("copy_file_range count is outside unsigned 64-bit range")

        start = ctypes.c_int64(offset_src)
        stop = ctypes.c_int64(offset_dst)
        copied = syscall(
            _COPY_FILE_RANGE_X86_64,
            ctypes.c_int(src), ctypes.byref(start),
            ctypes.c_int(dst), ctypes.byref(stop),
            ctypes.c_size_t(count), ctypes.c_uint(0),
        )
        if copied < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return copied

    return copy_range
