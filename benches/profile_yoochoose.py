"""Create a temporary, instrumented feature snapshot for serial phase attribution.

Arguments: an existing isolated feature build directory and a NEW destination.
Build the resulting manifest as benchmark_yoochoose, without yoochoose_alloc.
Timers preserve the reduction expression and floating-point operation order.
Use one worker: task durations overlap with multiple workers.
"""
import argparse
import csv
import shutil
import subprocess
from pathlib import Path


def prepare(source, destination):
    assert not destination.exists(), destination
    destination.mkdir(parents=True)
    shutil.copytree(source / "src", destination / "src")
    shutil.copyfile(source / "Cargo.lock", destination / "Cargo.lock")
    manifest = (source / "Cargo.toml").read_text()
    manifest = manifest.replace(source.as_posix(), destination.as_posix())
    (destination / "Cargo.toml").write_text(manifest)
    path = destination / "src/importance/k_mc_shapley.rs"
    code = path.read_text()

    def replace(old, new):
        nonlocal code
        assert code.count(old) == 1, old
        code = code.replace(old, new)

    counters = ["ZERO", "REDUCE", "TASK", "RANDOM", "SHUFFLE", "HISTORY", "ERROR"]
    code += "\nuse std::sync::atomic::{AtomicU64, Ordering::Relaxed};\n"
    for counter in counters:
        code += f"static {counter}: AtomicU64 = AtomicU64::new(0);\n"
    code += "fn record(counter: &AtomicU64, start: Instant) {\n"
    code += "    counter.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);\n}\n"
    replace("    let (random_score, _random_stddev_score) = random_score_dataset(model, metric_factory, valid);",
            "    let phase = Instant::now();\n"
            "    let (random_score, _random_stddev_score) = random_score_dataset(model, metric_factory, valid);\n"
            "    record(&RANDOM, phase);")
    replace("        workspace.shuffle(seed, qty_actual_iterations);",
            "        let phase = Instant::now();\n        workspace.shuffle(seed, qty_actual_iterations);\n"
            "        record(&SHUFFLE, phase);")
    replace("        mem_tmc.push(&workspace.training_keys, &marginal_contribs);",
            "        let phase = Instant::now();\n"
            "        mem_tmc.push(&workspace.training_keys, &marginal_contribs);\n"
            "        record(&HISTORY, phase);")
    replace("            mc_error = mem_tmc.error(min_shapley_num_iterations);",
            "            let phase = Instant::now();\n"
            "            mc_error = mem_tmc.error(min_shapley_num_iterations);\n"
            "            record(&ERROR, phase);")
    replace("            let mut local_contributions: Vec<f64> = vec![0.0; qty_training_keys];",
            "            let phase = Instant::now();\n"
            "            let mut local_contributions: Vec<f64> = vec![0.0; qty_training_keys];\n"
            "            record(&ZERO, phase);\n            let task = Instant::now();")
    replace("            local_contributions\n        })",
            "            record(&TASK, task);\n            local_contributions\n        })")
    replace("        .reduce_with(|left, right| left.into_iter().zip(right).map(|(x, y)| x + y).collect())",
            "        .reduce_with(|left, right| {\n            let phase = Instant::now();\n"
            "            let result: Vec<f64> = left.into_iter().zip(right).map(|(x, y)| x + y).collect();\n"
            "            record(&REDUCE, phase);\n            result\n        })")
    dump = "\n".join(f'    eprintln!("phase,{c.lower()},{{:.9}}", {c}.load(Relaxed) as f64 / 1e9);'
                     for c in counters)
    replace("    mem_tmc.into_means()", dump + "\n    mem_tmc.into_means()")
    path.write_text(code)


def measure(executable, data, output):
    output.mkdir(parents=True, exist_ok=False)
    phases = ["zero", "reduce", "task", "random", "shuffle", "history", "error"]
    cases = [(2048, 32, 120), (65536, 32, 120), (262144, 32, 120),
             (65536, 512, 120), (65536, 32, 500)]
    with (output / "phases.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["training", "validation", "iterations", "repeat", "compute_s",
                         *[phase + "_s" for phase in phases]])
        for training, validation, iterations in cases:
            for repeat in range(3):
                bits = output / f"profile-{training}-{validation}-{iterations}-{repeat}.bits"
                command = [str(executable), str(data / "train.tsv"), str(data / "valid.tsv"),
                           str(training), str(validation), str(iterations), "1", "time", str(bits)]
                result = subprocess.run(command, capture_output=True, text=True, check=True)
                row = next(csv.reader([result.stdout.strip()]))
                timings = {}
                for line in result.stderr.splitlines():
                    if line.startswith("phase,"):
                        _, name, value = line.split(",")
                        timings[name] = value
                writer.writerow([training, validation, iterations, repeat, row[7],
                                 *[timings[phase] for phase in phases]])
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("source", type=Path)
    preparation.add_argument("destination", type=Path)
    measurement = commands.add_parser("measure")
    measurement.add_argument("executable", type=Path)
    measurement.add_argument("data", type=Path)
    measurement.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source.resolve(), args.destination.resolve())
    else:
        measure(args.executable.resolve(), args.data.resolve(), args.output.resolve())
