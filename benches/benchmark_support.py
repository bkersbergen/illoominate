"""Shared hashing, numerical validation and Windows process measurement."""
import ctypes
from ctypes import wintypes
import hashlib
import math
import os
import struct
import subprocess
import time


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def values(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    assert [int(row[0]) for row in rows] == list(range(len(rows)))
    result = [int(row[1], 16) for row in rows]
    assert all(math.isfinite(as_float(bits)) for bits in result)
    return result

def as_float(bits):
    return struct.unpack(">d", bits.to_bytes(8, "big"))[0]

def compare(left, right):
    assert len(left) == len(right) > 0
    # Map finite signed IEEE754 encodings to monotonic integer positions.
    def position(bits):
        return (1 << 63) - (bits & ((1 << 63) - 1)) if bits >> 63 else (1 << 63) + bits

    return (sum(a != b for a, b in zip(left, right)),
            max(abs(as_float(a) - as_float(b)) for a, b in zip(left, right)),
            max(abs(position(a) - position(b)) for a, b in zip(left, right)))

def check_outputs(left, right, count):
    a, b = values(left), values(right)
    assert len(a) == len(b) == count, 'Incorrect contribution count'
    result = dict(zip(('unequal', 'max_abs', 'max_ulp'), compare(a, b)))
    assert result['max_abs'] <= 1e-12, result
    return result

class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                *[(name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]]

def measure(command, stdout, stderr, timeout_seconds=None):
    if os.name != "nt":
        raise RuntimeError("This collector uses Windows process high-water counters")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    started = time.perf_counter()
    with stdout.open("w") as out, stderr.open("w") as err:
        process = subprocess.Popen(command, stdout=out, stderr=err, env={
            **os.environ, "RUST_LOG": "info,illoominate::importance::k_mc_shapley=debug"})
        handle = kernel.OpenProcess(0x0400 | 0x0010, False, process.pid)
        if not handle:
            process.terminate()
            process.wait()
            raise ctypes.WinError(ctypes.get_last_error())
        peak = committed = 0
        try:
            while True:
                if timeout_seconds is not None and time.perf_counter() - started > timeout_seconds:
                    raise subprocess.TimeoutExpired(command, timeout_seconds)
                counters = MemoryCounters()
                counters.cb = ctypes.sizeof(counters)
                if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                    peak = max(peak, counters.PeakWorkingSetSize)
                    committed = max(committed, counters.PeakPagefileUsage)
                elif process.poll() is None:
                    raise ctypes.WinError(ctypes.get_last_error())
                if process.poll() is not None:
                    break
                time.sleep(0.1)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
            kernel.CloseHandle(handle)
    return {"process_wall_s": time.perf_counter() - started,
            "peak_working_set_bytes": peak, "peak_commit_bytes": committed}
