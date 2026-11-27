"""Run a declared large-workload matrix serially; retain resumable raw evidence.

Windows peak working set is the OS process high-water mark, including loading,
fit and computation. Allocation binaries run separately from runtime binaries.
"""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from run_yoochoose import values, compare
from prepare_yoochoose import sha256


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


def run(builds, data, matrix, output, modes, repeats):
    output.mkdir(parents=True, exist_ok=True)
    # A resumed campaign must use the exact same binaries, inputs and cases.
    identity = {"matrix": json.loads(matrix.read_text()),
                "build": json.loads((builds / "build-manifest.json").read_text()),
                "data": json.loads((data / "manifest.json").read_text())}
    identity_path = output / "campaign.json"
    for name in ("train", "valid"):
        assert sha256(data / (name + ".tsv")) == identity["data"]["files"][name]["sha256"]
    for name, digest in identity["build"]["binaries"].items():
        assert sha256(builds / name) == digest
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity
    else:
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    for case in identity["matrix"]:
        for mode in modes:
            binaries = {}
            for revision in ("main", "feature"):
                matches = list(builds.glob(f"{revision}-{mode}*.exe"))
                assert len(matches) == 1, matches
                binaries[revision] = matches[0]
            for repeat in range(repeats if mode == "time" else 1):
                paths = {}
                order = ("main", "feature") if repeat % 2 == 0 else ("feature", "main")
                for revision in order:
                    prefix = output / f"{case['name']}-{mode}-{repeat}-{revision}"
                    record = prefix.with_suffix(".json")
                    bits = prefix.with_suffix(".bits")
                    paths[revision] = bits
                    if record.exists():
                        assert hashlib.sha256(bits.read_bytes()).hexdigest() == json.loads(record.read_text())["output_sha256"]
                        continue
                    command = [str(binaries[revision]), str(data / "train.tsv"), str(data / "valid.tsv"),
                               *map(str, [case["training"], case["validation"], case["iterations"],
                                          case["workers"], mode, bits, case["m"], case["k"],
                                          case["threshold"], case["seed"]])]
                    print("START", prefix.name, time.strftime("%Y-%m-%dT%H:%M:%S%z"), flush=True)
                    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    metrics = measure(command, prefix.with_suffix(".stdout"), prefix.with_suffix(".stderr"))
                    row = prefix.with_suffix(".stdout").read_text().strip().split(",")
                    assert len(row) == 12, row
                    metrics.update(zip(("load_s", "fit_s", "compute_s", "end_to_end_s"), map(float, row[5:9])))
                    metrics.update(zip(("alloc_calls", "requested_bytes", "peak_extra_live_bytes"), map(int, row[9:12])))
                    log = prefix.with_suffix(".stderr").read_text()
                    finished = re.findall(r"finished after (\d+) iterations", log)
                    errors = re.findall(r"mc_error: ([^\s]+)", log)
                    assert len(finished) == 1
                    metrics.update(started_at=started_at, actual_iterations=int(finished[0]), final_mc_error=float(errors[-1]) if errors else None,
                                   output_sha256=hashlib.sha256(bits.read_bytes()).hexdigest(),
                                   command=command, case=case, revision=revision, repeat=repeat, mode=mode)
                    record.write_text(json.dumps(metrics, indent=2) + "\n")
                    print("DONE", prefix.name, json.dumps({k: v for k, v in metrics.items() if k not in ("command", "case")}), flush=True)
                records = [json.loads(paths[r].with_suffix(".json").read_text()) for r in ("main", "feature")]
                assert records[0]["actual_iterations"] == records[1]["actual_iterations"], "stopping iterations differ"
                a, b = [values(paths[r]) for r in ("main", "feature")]
                assert len(a) == len(b) == case["training"]
                unequal, absolute, ulp = compare(a, b)
                # MRR is in [0,1]. A 1e-12 absolute budget is below practical MC
                # resolution; relative error is unstable for near-zero Shapley values.
                equivalence = {"unequal": unequal, "max_absolute_error": absolute, "max_ulp": ulp,
                               "absolute_tolerance": 1e-12, "passed": absolute <= 1e-12,
                               "actual_iterations": records[0]["actual_iterations"],
                               "both_converged": all(r["final_mc_error"] is not None and
                                                     r["final_mc_error"] < case["threshold"] for r in records)}
                (output / f"{case['name']}-{mode}-{repeat}-equivalence.json").write_text(json.dumps(equivalence, indent=2) + "\n")
                assert equivalence["passed"], equivalence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("builds", "data", "matrix", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--modes", nargs="+", choices=["time", "alloc"], default=["time", "alloc"])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    assert args.repeats > 0
    run(args.builds.resolve(), args.data.resolve(), args.matrix.resolve(), args.output.resolve(), args.modes, args.repeats)
