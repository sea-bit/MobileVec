#!/usr/bin/env python3

import argparse
import csv
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("serial")
    ap.add_argument("pids", type=int, nargs="+")
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()
    shell = "for p in " + " ".join(map(str, a.pids)) + "; do "
    shell += (
        'echo "pid: $p"; '
        'grep -E "^(Rss|Pss):" "/proc/$p/smaps_rollup"; '
        'grep "^read_bytes:" "/proc/$p/io"; done'
    )
    out = csv.writer(sys.stdout)
    out.writerow(("unix_time", "pid", "rss_kib", "pss_kib", "read_bytes"))
    try:
        while True:
            now = time.time()
            x = subprocess.check_output(["adb", "-s", a.serial, "shell", shell], text=True)
            rec = {}
            for line in x.splitlines():
                name, _, value = line.partition(":")
                if name not in ("pid", "Rss", "Pss", "read_bytes"):
                    continue
                if name == "pid":
                    rec = {}
                rec[name] = int(value.split()[0])
                if all(k in rec for k in ("pid", "Rss", "Pss", "read_bytes")):
                    out.writerow((f"{now:.6f}", rec["pid"], rec["Rss"], rec["Pss"], rec["read_bytes"]))
            sys.stdout.flush()
            time.sleep(a.interval)
    except (KeyboardInterrupt, BrokenPipeError):
        pass


if __name__ == "__main__":
    main()
