import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "calculator/scripts"))
sys.path.insert(0, str(ROOT / "experiments/section72"))
from run_paper_mobilevec import build_command
import run_baselines


def workload(args, remote):
    if args.method != "mobilevec":
        args.name = f"{args.dataset}_{args.method}"
        cmd = run_baselines.command(args)
        if args.method != "hnsw":
            cmd[cmd.index("--repeats") + 1] = "1"
        return f"LD_PRELOAD={remote}/io_marker.so " + shlex.join(cmd)
    args.n = 8000 if args.dataset == "sift" else 800
    args.offset = args.n // 4
    args.verify = False
    args.energy = True
    args.label = "energy"
    args.results_dir = remote
    if args.batch is None:
        args.batch = 4 if args.dataset in ("sift", "msong") else 1
    cmd, _, _ = build_command(args, 1)
    return cmd


def main():
    p = argparse.ArgumentParser(
        description="Capture battery and USB samples around one Android workload."
    )
    p.add_argument("dataset", choices=run_baselines.IVF)
    p.add_argument("method", choices=("mobilevec", *run_baselines.METHODS))
    p.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    p.add_argument("--fixture", default=run_baselines.FIXTURE)
    p.add_argument("--storage", default=run_baselines.STORAGE)
    p.add_argument("--device-dir", default="/data/local/tmp/mobilevec/paper")
    p.add_argument("--out", type=Path, default=ROOT / "out/energy")
    p.add_argument("--run", action="store_true")
    p.add_argument("--interval-ms", type=int, default=200)
    p.add_argument("--mode", choices=("cpu", "serial", "double"), default="double")
    p.add_argument("--policy")
    p.add_argument("--batch", type=int)
    p.add_argument("--clip-offset", action="store_true")
    p.add_argument("--grid", help="One nprobe or efSearch value for baseline measurements")
    p.add_argument("--index")
    p.add_argument("--runner")
    p.add_argument("--base")
    p.set_defaults(cpu_mask="40", warmup=128)
    args = p.parse_args()
    if args.method != "mobilevec" and (not args.grid or not args.grid.isdigit() or int(args.grid) < 1):
        p.error("Choose one positive baseline setting with --grid")
    if not 100 <= args.interval_ms <= 5000:
        p.error("Sample interval must be between 100 and 5000 ms")
    tag = f"{args.dataset}_{args.method}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    remote = f"/data/local/tmp/mobilevec/energy/{tag}"
    cmd = workload(args, remote)
    print(cmd, flush=True)
    if not args.run:
        return
    if not args.serial:
        p.error("Select a device with --serial or ANDROID_SERIAL")
    adb = ["adb", "-s", args.serial]
    dst = args.out / tag
    dst.mkdir(parents=True)
    subprocess.run(adb + ["shell", "mkdir", "-p", remote], check=True)
    files = ["sample_board_power"]
    if args.method != "mobilevec":
        files.append("io_marker.so")
    for name in files:
        subprocess.run(adb + ["push", str(ROOT / "build/experiments" / name), remote + "/"], check=True)
    script = f"""set -eu
cd {remote}
chmod 755 sample_board_power
taskset 1 ./sample_board_power {args.interval_ms} > samples.csv &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
sleep 1
kill -0 "$sampler"
cat /proc/uptime > bounds
sleep 10
cat /proc/uptime >> bounds
( {cmd} ) > run.log 2>&1
cat /proc/uptime >> bounds
sleep 10
cat /proc/uptime >> bounds
kill -0 "$sampler"
"""
    status = subprocess.run(adb + ["shell", script])
    subprocess.run(adb + ["pull", remote + "/.", str(dst)], check=True)
    for name in files:
        (dst / name).unlink(missing_ok=True)
    status.check_returncode()
    print(dst)


if __name__ == "__main__":
    main()
