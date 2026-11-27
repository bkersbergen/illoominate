"""Snapshot both revisions into NEW temporary build directories with one lockfile.

This keeps the dependency workaround separate from repository dependencies.
Supply an already resolved compatible Cargo.lock; both revisions get its bytes.
The current checkout supplies the common manifest and benchmark harness.
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import zipfile
from pathlib import Path


def prepare(root, lockfile, main, feature):
    repository = Path(__file__).resolve().parent.parent
    assert not any((root / name).exists() for name in ("main", "feature", "build-manifest.json")), root

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repository), *args])

    manifest = (repository / "Cargo.toml").read_text().split("[[bench]]")[0]
    metadata = {"lock_sha256": hashlib.sha256(lockfile.read_bytes()).hexdigest(),
                "harness_sha256": hashlib.sha256((repository / "benches/benchmark_yoochoose.rs").read_bytes()).hexdigest(),
                "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
                "build_environment": {key: value for key, value in os.environ.items()
                                      if key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTUP_TOOLCHAIN")
                                      or key.startswith("CARGO_PROFILE_RELEASE_")},
                "revisions": {}}
    for label, revision in (("main", main), ("feature", feature)):
        destination = root / label
        assert not destination.exists(), destination
        destination.mkdir(parents=True)
        ref = git("rev-parse", revision).decode().strip()
        with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", ref, "src"))) as archive:
            archive.extractall(destination)
        local_manifest = manifest.replace(
            "[lib]\n", "[lib]\npath=" + json.dumps((destination / "src/lib.rs").as_posix()) + "\n")
        local_manifest += '\n[[bench]]\nname="benchmark_yoochoose"\nharness=false\npath='
        local_manifest += json.dumps((repository / "benches/benchmark_yoochoose.rs").as_posix()) + "\n"
        (destination / "Cargo.toml").write_text(local_manifest)
        (destination / "Cargo.lock").write_bytes(lockfile.read_bytes())
        metadata["revisions"][label] = ref
    (root / "build-manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


def build(root, target, offline):
    # Cargo can reuse the package's rlib across manifests with the same package
    # identity in a shared target directory. Clean THIS package before switching
    # revisions; keep dependencies cached. Exported executables live outside it.
    environment = dict(os.environ, CARGO_TARGET_DIR=str(target))
    for revision in ("main", "feature"):
        manifest = str(root / revision / "Cargo.toml")
        subprocess.run(["cargo", "clean", "--release", "--manifest-path", manifest,
                        "-p", "illoominate"], env=environment, check=True)
        for mode in ("time", "alloc"):
            command = ["cargo", "rustc", "--release", "--locked", "--manifest-path",
                       manifest, "--bench", "benchmark_yoochoose"]
            if offline:
                command.append("--offline")
            command.append("--")
            if mode == "alloc":
                command.extend(["--cfg", "yoochoose_alloc"])
            command.extend(["-o", str(root / f"{revision}-{mode}.exe")])
            with (root / f"build-{revision}-{mode}.log").open("w") as log:
                subprocess.run(command, env=environment, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
    metadata_path = root / "build-manifest.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["rustc"] = subprocess.check_output(["rustc", "-Vv"], text=True)
    metadata["binaries"] = {}
    for binary in sorted(root.glob("*-*.exe")):
        with binary.open("rb") as stream:
            metadata["binaries"][binary.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lockfile", type=Path)
    parser.add_argument("--main", default="main")
    parser.add_argument("--feature", default="HEAD")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--target-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.root.resolve(), args.lockfile.resolve(), args.main, args.feature)
    if args.build:
        build(args.root.resolve(), (args.target_dir or args.root / "target").resolve(), args.offline)
