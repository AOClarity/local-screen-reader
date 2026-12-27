#!/usr/bin/env python3
"""Run a command under a hard RSS cap on macOS.

macOS has no kernel-enforceable per-process memory cap we can set from a shell
(`ulimit -v`/`-d` are rejected and launchd `ResidentSetSize` is only advisory).
This supervisor polls the child's resident set size and SIGKILLs it the moment
it exceeds the cap.

Usage:
    memcap.py <cap_mb> <cmd> [args...]

Prints: PEAK_RSS_MB=.. CAP_MB=.. RESULT=ok|KILLED EXIT=..
Exits with the child's code, or 137 when the cap fired.
"""
import subprocess
import sys
import time


def main():
    if len(sys.argv) < 3:
        print("usage: memcap.py <cap_mb> <cmd> [args...]", file=sys.stderr)
        return 2
    cap_mb = float(sys.argv[1])
    cmd = sys.argv[2:]
    cap_kb = cap_mb * 1024

    proc = subprocess.Popen(cmd)
    peak = 0
    killed = False
    while proc.poll() is None:
        rss = 0
        try:
            out = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(proc.pid)],
                stderr=subprocess.DEVNULL,
            )
            rss = int(out.strip() or 0)
        except Exception:
            pass
        if rss > peak:
            peak = rss
        if rss > cap_kb:
            killed = True
            proc.kill()
            proc.wait()
            break
        time.sleep(0.05)

    rc = 137 if killed else proc.returncode
    print(
        f"PEAK_RSS_MB={peak / 1024:.1f} CAP_MB={cap_mb:g} "
        f"RESULT={'KILLED' if killed else 'ok'} EXIT={rc}"
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
