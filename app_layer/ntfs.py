"""Windows handle-based maintenance. Do not reopen a checked path to modify it."""
from __future__ import annotations

import ctypes
import os
import stat
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple


class Allocation(NamedTuple):
    before: int
    after: int


def _likely_to_shrink(fd: int, length: int) -> bool:
    """Bounded in-memory estimate, not a second encoding of the actual file."""
    if length < 64 * 1024 * 1024:
        return True
    block, count = 65536, 20
    packed = 0
    # A dense float or rank matrix can take minutes to rewrite for almost
    # no savings. Probe disjoint 64 KiB blocks with a short dictionary.
    for i in range(count):
        index = (length // block) * (2 * i + 1) // (2 * count)
        os.lseek(fd, index * block, os.SEEK_SET)
        sample = os.read(fd, block)
        if len(sample) != block:
            raise OSError("incomplete compression sample")
        packed += len(zlib.compress(sample, level=1, wbits=-12))
    return packed < 0.9 * block * count


class WindowsCompression:
    """NTFS on a local fixed volume. Acquire a file handle that excludes writers."""

    def __init__(self, directory: Path):
        from ctypes import wintypes as w

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        ptr = ctypes.c_void_p

        def api(name, result, *args):
            f = getattr(k, name)
            f.argtypes = args
            f.restype = result
            return f

        volume = api("GetVolumePathNameW", w.BOOL, w.LPCWSTR, w.LPWSTR, w.DWORD)
        drive = api("GetDriveTypeW", w.UINT, w.LPCWSTR)
        info = api("GetVolumeInformationW", w.BOOL, w.LPCWSTR, ptr, w.DWORD, ptr, ptr, ptr, w.LPWSTR, w.DWORD)
        root, system, flags = ctypes.create_unicode_buffer(32768), ctypes.create_unicode_buffer(64), w.DWORD()
        self.supported = bool(
            volume(str(directory), root, len(root))
            and drive(root.value) == 3  # DRIVE_FIXED
            and info(root.value, None, 0, None, None, ctypes.byref(flags), system, len(system))
            and system.value.upper() == "NTFS" and flags.value & 0x10  # FILE_FILE_COMPRESSION
        )
        self._create = api("CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, ptr, w.DWORD, w.DWORD, w.HANDLE)
        self._close = api("CloseHandle", w.BOOL, w.HANDLE)
        self._control = api("DeviceIoControl", w.BOOL, w.HANDLE, w.DWORD, ptr, w.DWORD, ptr, w.DWORD, ptr, ptr)
        self._info = api("GetFileInformationByHandleEx", w.BOOL, w.HANDLE, ctypes.c_int, ptr, w.DWORD)
        self._set_info = api("SetFileInformationByHandle", w.BOOL, w.HANDLE, ctypes.c_int, ptr, w.DWORD)

    def _allocated(self, handle):
        class FileStandardInfo(ctypes.Structure):
            _fields_ = [
                ("allocation", ctypes.c_int64), ("size", ctypes.c_int64),
                ("links", ctypes.c_uint32), ("pending", ctypes.c_byte), ("directory", ctypes.c_byte),
            ]

        item = FileStandardInfo()
        if not self._info(handle, 1, ctypes.byref(item), ctypes.sizeof(item)):
            raise ctypes.WinError(ctypes.get_last_error())
        if item.links != 1 or item.pending or item.directory:
            raise OSError("linked, pending deletion, or directory")
        return item.allocation

    @contextmanager
    def _verified(self, path: Path, expected: os.stat_result, *, deleting=False):
        import msvcrt

        # DELETE | FILE_READ_ATTRIBUTES, or GENERIC_READ | GENERIC_WRITE.
        # No write or delete sharing. A replaced parent or filename cannot
        # redirect the operation after the handle is opened.
        access = 0x10080 if deleting else 0xC0000000
        h = self._create(str(path), access, 1, None, 3, 0x00200000, None)
        if h in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(h, os.O_BINARY | (os.O_RDONLY if deleting else os.O_RDWR))
        except BaseException:
            self._close(h)
            raise
        try:
            self._validate(fd, expected)
            yield h, fd
        finally:
            os.close(fd)

    @staticmethod
    def _validate(fd, expected):
        info = os.fstat(fd)
        if (not expected.st_ino or not stat.S_ISREG(info.st_mode)
                or info.st_dev != expected.st_dev or info.st_ino != expected.st_ino
                or info.st_size != expected.st_size or info.st_mtime_ns != expected.st_mtime_ns
                or info.st_nlink != 1 or getattr(info, "st_file_attributes", 0) & 0x400):
            raise OSError("file identity or contents changed")

    def discard(self, path: Path, expected: os.stat_result) -> None:
        # FileDispositionInfo. Delete only the object referenced by this handle.
        with self._verified(path, expected, deleting=True) as (h, _):
            delete = ctypes.c_ubyte(1)
            if not self._set_info(h, 4, ctypes.byref(delete), ctypes.sizeof(delete)):
                raise ctypes.WinError(ctypes.get_last_error())

    def compress(self, path: Path, expected: os.stat_result) -> Allocation | None:
        if not self.supported:
            raise OSError("NTFS compression unavailable")
        with self._verified(path, expected) as (h, fd):
            before = self._allocated(h)
            if path.suffix.lower() in {".npy", ".bin"} and not _likely_to_shrink(fd, expected.st_size):
                return None
            value = ctypes.c_ushort(1)  # COMPRESSION_FORMAT_DEFAULT
            count = ctypes.c_uint32()
            if not self._control(h, 0x9C040, ctypes.byref(value), 2, None, 0, ctypes.byref(count), None):
                raise ctypes.WinError(ctypes.get_last_error())
            value.value = 0
            if not self._control(h, 0x9003C, None, 0, ctypes.byref(value), 2, ctypes.byref(count), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if not value.value:
                raise OSError("NTFS did not enable compression")
            self._validate(fd, expected)
            return Allocation(before, self._allocated(h))


def for_volume(directory: Path) -> WindowsCompression | None:
    if os.name != "nt":
        return None
    compressor = WindowsCompression(directory)
    return compressor if compressor.supported else None
