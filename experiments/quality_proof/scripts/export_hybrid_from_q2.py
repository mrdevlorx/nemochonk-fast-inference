#!/usr/bin/env python3
"""Export a quality-study head-ablation core: dual NVFP4 dense weights + MXFP8 target lm_head.

Prerequisite: weights.py on both hosts is patched with the
NEMOCHONK_HYBRID_BF16_LMHEAD env feature flag (see
patches_q2_hybrid_bf16_head.patch) and services are stopped. This driver
stops/starts nothing itself except launching the two export units; callers can
use switch_core.py after it returns.

It is intentionally narrow and logs everything under raw/head_export_*.log.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve()
RUN = HERE.parents[1]
MODEL_DIR = "$HOME/models/hf/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark"
CORE = "$HOME/.local/share/eurokitty/engines/hyperflare/core"
LOGDIR = "$HOME/nemochonk-validation"
PATCHED_SHA = "bb4db93f7a5ac63bae52ebf1db02501d017b72b17896875df549ab8056e26b08"


def ssh(host, command, check=False, timeout=300):
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", host, command],
                       capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"ssh {host}: {p.stderr[:1000]}")
    return p


def sh_quote(s):
    return shlex.quote(s)


def systemd_env_args(host):
    # Expand $HOME on the host by leaving those tokens unquoted as part of the
    # command string (systemd-run receives them after remote shell expansion).
    return [
        f'--setenv=PATH={CORE}/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
        '--setenv=LD_LIBRARY_PATH=$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu',
        '--setenv=PKG_CONFIG_PATH=$HOME/.local/opt/liburing/usr/lib/aarch64-linux-gnu/pkgconfig',
        '--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID',
        '--setenv=FLARE_DEVICE_WINDOW_HIGH=1',
        '--setenv=NEMOCHONK_TARGET_HEAD_MXFP8=1',
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="mxfp8head")
    args = ap.parse_args()
    prefix = args.prefix
    log0 = f"{LOGDIR}/export-{prefix}-r0.log"
    log1 = f"{LOGDIR}/export-{prefix}-r1.log"
    unit0 = f"nemochonk-export-{prefix}-r0"
    unit1 = f"nemochonk-export-{prefix}-r1"
    now = time.strftime("%Y%m%d-%H%M%S")
    locallog = RUN / "raw" / f"head_export_{prefix}_{now}.log"
    lines = []

    def say(msg):
        print(msg, flush=True)
        lines.append(msg)
        locallog.write_text("\n".join(lines) + "\n")

    for host in ("luna", "anna"):
        h = ssh(host, "sha256sum $HOME/.local/share/eurokitty/engines/hyperflare/recipes/hyperflare_recipes/recipes/mistral5/weights.py").stdout.split()[0]
        say(f"{host} patched weights.py sha256={h}")
        if h != PATCHED_SHA:
            raise SystemExit("unexpected weights.py hash; refusing export")
    # stop services
    ssh("luna", "systemctl --user stop nemochonk.service")
    ssh("anna", "systemctl --user stop nemochonk-rank1.service")
    for _ in range(60):
        s1 = ssh("luna", "systemctl --user is-active nemochonk.service").stdout.strip()
        s2 = ssh("anna", "systemctl --user is-active nemochonk-rank1.service").stdout.strip()
        if s1 == "inactive" and s2 == "inactive":
            break
        time.sleep(2)
    say(f"services stopped: luna={s1} anna={s2}")

    # fresh logs
    ssh("luna", f"mkdir -p {LOGDIR} && : > {log0}")
    ssh("anna", f"mkdir -p {LOGDIR} && : > {log1}")
    envargs = " ".join(systemd_env_args("luna"))

    export_args = [
        f"$HOME/.local/share/eurokitty/engines/hyperflare/core/.venv/bin/ignition export {MODEL_DIR}",
        "--repo-id elisepaul/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark",
        "--ranks 2 --gpus 0 --rendezvous 10.10.10.2:29630 --roce-ring",
        "--checkpoint-token-file $HOME/.config/flare/rendezvous.token",
        "--no-gpu-kv-codec --gdp-quantization mxfp8 --draft-head-quantization nvfp4",
        "--mtp-draft-tokens 3 --max-concurrency 16 --prefill-chunk-size 8192",
        "--image-concurrency 4 --speculative-token-capacity 64",
        "--autotune-effort default --verbose",
    ]
    cmd0 = (
        f"systemd-run --user --unit={unit0} --collect --working-directory={CORE} {envargs} "
        f"--property=StandardOutput=append:{log0} --property=StandardError=append:{log0} "
        + " ".join(export_args)
    )
    join_args = (
        f"{CORE}/.venv/bin/ignition join 10.10.10.2:29630 --rank 1 --ranks 2 --gpu 0 "
        f"--checkpoint-token-file $HOME/.config/flare/rendezvous.token"
    )
    cmd1 = (
        f"systemd-run --user --unit={unit1} --collect --working-directory={CORE} {envargs} "
        f"--property=StandardOutput=append:{log1} --property=StandardError=append:{log1} "
        + join_args
    )
    say("starting luna export unit " + unit0)
    p = ssh("luna", cmd0)
    say("luna systemd-run rc=" + str(p.returncode) + " " + (p.stderr or "").strip()[:300])
    time.sleep(2)
    say("starting anna join unit " + unit1)
    p = ssh("anna", cmd1)
    say("anna systemd-run rc=" + str(p.returncode) + " " + (p.stderr or "").strip()[:300])

    found = None
    started = time.time()
    last_print = 0
    while time.time() - started < 2400:
        p0 = ssh("luna", f"tail -c 20000 {log0}")
        p1 = ssh("anna", f"tail -c 20000 {log1}")
        tail = p0.stdout + p1.stdout
        # save periodic snapshots of the tails for diagnosis
        (RUN / "raw" / f"head_export_{prefix}_{now}_tail.txt").write_text(
            f"--- luna ---\n{p0.stdout}\n--- anna ---\n{p1.stdout}\n")
        # Check for exported line
        for line in (p0.stdout + "\n" + p1.stdout).splitlines():
            if "Exported cache entry" in line:
                found = line.strip()
                break
        if found:
            break
        # detect failed units or obvious errors
        active0 = ssh("luna", f"systemctl --user is-active {unit0}", check=False).stdout.strip()
        active1 = ssh("anna", f"systemctl --user is-active {unit1}", check=False).stdout.strip()
        if "Traceback (most recent call last)" in tail or "preparation failed:" in tail.lower():
            say("tail shows possible failure; see snapshot")
            break
        if time.time() - last_print > 30:
            last = (p0.stdout.strip().splitlines() or [""])[-1][:240]
            say(f"waiting {time.time()-started:.0f}s luna={active0} anna={active1} | {last}")
            last_print = time.time()
        if active0 in ("inactive", "failed") and active1 in ("inactive", "failed"):
            # give log flush a moment
            time.sleep(3)
            p0 = ssh("luna", f"tail -c 20000 {log0}")
            p1 = ssh("anna", f"tail -c 20000 {log1}")
            for line in (p0.stdout + "\n" + p1.stdout).splitlines():
                if "Exported cache entry" in line:
                    found = line.strip()
            if found:
                break
            say("both export units ended without an exported line; see snapshot")
            break
        time.sleep(10)

    say("found: " + str(found))
    # Save full tails.
    p0 = ssh("luna", f"tail -c 200000 {log0}")
    p1 = ssh("anna", f"tail -c 200000 {log1}")
    (RUN / "raw" / f"head_export_{prefix}_{now}_final_tail.txt").write_text(
        f"--- luna ---\n{p0.stdout}\n--- anna ---\n{p1.stdout}\n")
    (RUN / "raw" / f"head_export_{prefix}_{now}_luna_tail.txt").write_text(p0.stdout)
    (RUN / "raw" / f"head_export_{prefix}_{now}_anna_tail.txt").write_text(p1.stdout)

    # Parse core names from logs, else newest directories.
    say("luna core dirs newest:")
    lp = ssh("luna", "ls -1t $HOME/.cache/flare/cores/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark | head -3")
    say(lp.stdout.strip())
    ap_ = ssh("anna", "ls -1t $HOME/.cache/flare/cores/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Spark | head -3")
    say(ap_.stdout.strip())
    say("done")
    if not found:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
