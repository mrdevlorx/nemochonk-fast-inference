#!/usr/bin/env python3
"""Host telemetry sampler for the Q1--Q5 validation run.

Runs on luna and anna. One JSON object per line. Stdlib only.
Captures nvidia-smi clocks / power / temperature / clock-event reasons,
Linux unified-memory counters, Flare process RSS, and RoCE counters.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

STOP = False


def _signal(signum, frame):
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, _signal)
signal.signal(signal.SIGINT, _signal)

NVSMI_FIELDS = [
    "timestamp", "index", "utilization.gpu", "clocks.current.sm",
    "clocks.current.graphics", "power.draw", "temperature.gpu",
    "clocks_event_reasons.active", "clocks_event_reasons.gpu_idle",
    "clocks_event_reasons.applications_clocks_setting",
    "clocks_event_reasons.sw_power_cap", "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.hw_power_brake_slowdown",
    "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.sync_boost",
    "clocks_event_reasons_counters.sw_power_cap",
    "clocks_event_reasons_counters.sync_boost",
    "clocks_event_reasons_counters.sw_thermal_slowdown",
    "clocks_event_reasons_counters.hw_thermal_slowdown",
    "clocks_event_reasons_counters.hw_power_brake_slowdown",
]
NV_QUERY = ",".join(NVSMI_FIELDS)

ROCE_COUNTERS = [
    "port_rcv_data", "port_xmit_data", "port_rcv_packets", "port_xmit_packets",
    "port_rcv_errors", "port_xmit_discards", "port_xmit_wait", "link_downed",
    "link_error_recovery", "local_link_integrity_errors", "symbol_error",
    "port_rcv_remote_physical_errors", "VL15_dropped",
    "excessive_buffer_overrun_errors", "port_rcv_constraint_errors",
    "port_xmit_constraint_errors", "port_rcv_switch_relay_errors",
]


def nvsmi():
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={NV_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        r = {"rc": out.returncode}
        if out.returncode == 0:
            rows = []
            for line in out.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) != len(NVSMI_FIELDS):
                    rows.append({"unparsed": line})
                    continue
                d = dict(zip(NVSMI_FIELDS, parts))
                for key in ("index",):
                    try:
                        d[key] = int(d[key])
                    except Exception:
                        pass
                for key in ("utilization.gpu", "clocks.current.sm", "clocks.current.graphics",
                            "power.draw", "temperature.gpu"):
                    try:
                        d[key] = float(d[key])
                    except Exception:
                        pass
                for key in (
                    "clocks_event_reasons_counters.sw_power_cap",
                    "clocks_event_reasons_counters.sync_boost",
                    "clocks_event_reasons_counters.sw_thermal_slowdown",
                    "clocks_event_reasons_counters.hw_thermal_slowdown",
                    "clocks_event_reasons_counters.hw_power_brake_slowdown",
                ):
                    try:
                        d[key] = int(d[key])
                    except Exception:
                        pass
                try:
                    d["clocks_event_reasons.active_int"] = int(d["clocks_event_reasons.active"], 0)
                except Exception:
                    pass
                rows.append(d)
            r["gpus"] = rows
        else:
            r["stderr"] = out.stderr.strip()[:500]
        return r
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


def meminfo():
    d = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, rest = line.split(":", 1)
            num = rest.strip().split()[0]
            d[key] = int(num)
    except Exception as exc:  # noqa: BLE001
        d["error"] = repr(exc)
    return d


def loadavg():
    try:
        a = Path("/proc/loadavg").read_text().split()
        return {"1m": float(a[0]), "5m": float(a[1]), "15m": float(a[2]),
                "running": int(a[3].split("/")[0]) if "/" in a[3] else None}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


def unit_pid(unit):
    try:
        out = subprocess.run(["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"],
                             capture_output=True, text=True, timeout=4)
        pid = int(out.stdout.strip() or 0)
        return pid
    except Exception:
        return 0


def proc_stats(pid):
    d = {}
    if not pid:
        return d
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("Name:", "State:", "VmRSS:", "VmHWM:", "VmSize:", "Threads:")):
                k, v = line.split(":", 1)
                d[k] = v.strip()
    except Exception as exc:  # noqa: BLE001
        d["error"] = repr(exc)
    return d


def roce():
    base = Path("/sys/class/infiniband")
    result = {}
    if not base.exists():
        return result
    try:
        for dev in sorted(base.iterdir()):
            ports = dev / "ports"
            if not ports.exists():
                continue
            for port in sorted(ports.iterdir()):
                try:
                    state = (port / "state").read_text().strip()
                except Exception:
                    state = None
                counters = {}
                cdir = port / "counters"
                if cdir.exists():
                    for name in ROCE_COUNTERS:
                        try:
                            counters[name] = int((cdir / name).read_text().strip())
                        except Exception:
                            pass
                result[f"{dev.name}:{port.name}"] = {"state": state, "counters": counters}
    except Exception as exc:  # noqa: BLE001
        result["error"] = repr(exc)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--unit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--max-seconds", type=float, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    n = 0
    with out.open("a", encoding="utf-8", buffering=1) as fh:
        while not STOP:
            t0 = time.monotonic()
            try:
                pid = unit_pid(args.unit)
                rec = {
                    "host": args.host,
                    "sample": n,
                    "time_ns": time.time_ns(),
                    "monotonic_ns": time.monotonic_ns(),
                    "loadavg": loadavg(),
                    "meminfo_kb": meminfo(),
                    "flare_unit": args.unit,
                    "flare_pid": pid,
                    "flare_proc": proc_stats(pid),
                    "nvidia_smi": nvsmi(),
                    "roce": roce(),
                }
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            except Exception as exc:  # noqa: BLE001
                try:
                    fh.write(json.dumps({"host": args.host, "sample": n,
                                         "time_ns": time.time_ns(),
                                         "error": repr(exc)}) + "\n")
                except Exception:
                    pass
            n += 1
            if args.max_seconds and time.monotonic() - started >= args.max_seconds:
                break
            sleep = args.interval - (time.monotonic() - t0)
            if sleep > 0:
                time.sleep(sleep)
        fh.write(json.dumps({"host": args.host, "sample_end": n,
                             "time_ns": time.time_ns()}) + "\n")


if __name__ == "__main__":
    main()
