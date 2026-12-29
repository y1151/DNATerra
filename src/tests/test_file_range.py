"""Tests for the production range-copy selection and explicit offsets."""

import errno
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.io.file_range import copy_file_range_function

_LINUX_X86_64 = (
    sys.platform == "linux" and struct.calcsize("P") == 8 and os.uname().machine == "x86_64"
)
_UNAVAILABLE = {
    errno.ENOSYS, errno.EPERM, errno.EINVAL, errno.EXDEV,
    getattr(errno, "ENOTSUP", errno.EINVAL), getattr(errno, "EOPNOTSUPP", errno.EINVAL),
}


class FileRangeTests(unittest.TestCase):
    def setUp(self):
        copy_file_range_function.cache_clear()
        self.addCleanup(copy_file_range_function.cache_clear)

    def test_prefers_the_python_wrapper(self):
        wrapper = Mock(return_value=3)
        with patch.object(os, "copy_file_range", wrapper, create=True):
            copy = copy_file_range_function()
            self.assertIs(copy, wrapper)
            self.assertEqual(copy(1, 2, 3, 4, 5), 3)
        wrapper.assert_called_once_with(1, 2, 3, 4, 5)

    def test_missing_wrapper_on_other_platform(self):
        with patch.object(os, "copy_file_range", None, create=True), patch.object(sys, "platform", "win32"):
            self.assertIsNone(copy_file_range_function())

    @unittest.skipUnless(_LINUX_X86_64, "requires Linux x86-64 with 64-bit pointers")
    def test_direct_syscall_preserves_offsets_and_propagates_errors(self):
        with patch.object(os, "copy_file_range", None, create=True):
            copy = copy_file_range_function()
            self.assertIsNotNone(copy)

        with TemporaryDirectory() as root:
            source_path = Path(root, "source")
            dest_path = Path(root, "dest")
            source_path.write_bytes(b"abcdefghijklmnop")
            dest_path.write_bytes(b"_" * 16)

            with source_path.open("rb") as source, dest_path.open("r+b") as dest:
                source.seek(2)
                dest.seek(3)
                try:
                    copied = copy(source.fileno(), dest.fileno(), 5, 4, 7)
                except OSError as error:
                    if error.errno in _UNAVAILABLE:
                        self.skipTest(f"direct syscall unavailable on this filesystem: {error}")
                    raise
                self.assertEqual(copied, 5)
                self.assertEqual(source.tell(), 2)
                self.assertEqual(dest.tell(), 3)
                with self.assertRaises(OSError) as thrown:
                    copy(-1, dest.fileno(), 5, 4, 7)
                self.assertEqual(thrown.exception.errno, errno.EBADF)

            self.assertEqual(dest_path.read_bytes(), b"_______efghi____")


if __name__ == "__main__":
    unittest.main()
