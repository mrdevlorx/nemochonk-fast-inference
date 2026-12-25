#!/usr/bin/env python3
"""Switch the serving core pair on luna+anna and wait for /health.

Core variants must be exported pairs already present locally. The current
(ref) files are backed up under raw/refs-*.txt before switching.
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve()
RUN = HERE.parents[1]
MODEL_DIR = "NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark"
REF = f"$HOME/.cache/flare/cores/models/{MODEL_DIR}/refs/{MODEL_DIR}"
# Compatibility with the actual path layout is checked by the shell command.
REF_ACTUAL = f"$HOME/.cache/flare/cores/refs/{MODEL_DIR}"


def ssh(host: str, command: str, check: bool = True, timeout: int = 420):
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", host, command],
                       capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"ssh {host} failed ({p.returncode}): {p.stderr[:1000]}")
    return p


def get_ref(host: str) -> str:
    p = ssh(host, f"cat {REF_ACTUAL}")
    return p.stdout.strip()


def set_ref(host: str, name: str):
    p = ssh(host, f"printf '%s\\n' '{name}' > {REF_ACTUAL} && cat {REF_ACTUAL}")
    return p.stdout.strip()


def health(host="luna") -> int:
    p = ssh(host, "curl -s -m 3 -o /dev/null -w '%{http_code}' http://100.64.0.7:8000/health", check=False, timeout=20)
    try:
        return int(p.stdout.strip())
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--luna", required=True, help="luna core name")
    ap.add_argument("--anna", required=True, help="anna core name")
    ap.add_argument("--label", default="switch")
    args = ap.parse_args()
    now = time.strftime("%Y%m%d-%H%M%S")
    log_path = RUN / "raw" / f"switch-{args.label}-{now}.log"
    lines = []

    def say(msg):
        print(msg, flush=True)
        lines.append(msg)

    say(f"switch {args.label} luna={args.luna} anna={args.anna}")
    old_l = get_ref("luna")
    old_a = get_ref("anna")
    say(f"refs before: luna={old_l} anna={old_a}")
    (RUN / "raw" / f"refs-before-{args.label}.json").write_text(
        __import__("json").dumps({"luna": old_l, "anna": old_a}, indent=2))
    say("stopping luna then anna")
    ssh("luna", "systemctl --user stop nemochonk.service")
    ssh("anna", "systemctl --user stop nemochonk-rank1.service")
    for _ in range(60):
        s1 = ssh("luna", "systemctl --user is-active nemochonk.service", check=False).stdout.strip()
        s2 = ssh("anna", "systemctl --user is-active nemochonk-rank1.service", check=False).stdout.strip()
        if s1 == "inactive" and s2 == "inactive":
            break
        time.sleep(2)
    say(f"stopped: luna={s1} anna={s2}")
    say(f"new ref luna={set_ref('luna', args.luna)}")
    say(f"new ref anna={set_ref('anna', args.anna)}")
    say("starting anna rank1 then luna rank0")
    ssh("anna", "systemctl --user start nemochonk-rank1.service")
    time.sleep(2)
    ssh("luna", "systemctl --user start nemochonk.service")
    t0 = time.time()
    code = 0
    for i in range(180):
        code = health()
        if code == 200:
            break
        time.sleep(2)
    say(f"health={code} after {time.time()-t0:.1f}s")
    say("luna active=" + ssh("luna", "systemctl --user is-active nemochonk.service", check=False).stdout.strip()
        + " anna active=" + ssh("anna", "systemctl --user is-active nemochonk-rank1.service", check=False).stdout.strip())
    if code != 200:
        for host, unit in (("luna", "nemochonk.service"), ("anna", "nemochonk-rank1.service")):
            j = ssh(host, f"journalctl --user -u {unit} -n 40 --no-pager 2>/dev/null", check=False)
            say(f"--- {host} journal tail ---\n" + j.stdout[-4000:])
        log_path.write_text("\n".join(lines) + "\n")
        raise SystemExit(1)
    # Capture /v1/models plus the last startup plan lines for provenance.
    state = ssh("luna", "curl -s -m 10 http://100.64.0.7:8000/v1/models", check=False).stdout
    (RUN / "raw" / f"models-after-{args.label}.json").write_text(state)
    log_path.write_text("\n".join(lines) + "\n")
    say("done")


if __name__ == "__main__":
    main()
