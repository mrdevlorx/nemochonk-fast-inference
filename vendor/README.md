# Vendored core source snapshot

`hyperflare-inference-434b732f.bundle` is a Git bundle of the **Hyperflare
core** checkout used for the validated build. It contains commit
`434b732f30e3522d6c27b844be1b2cf6b7d83f1a`
(`v0.7.11-10-g434b732f`, committed 2026-12-24 by the lab checkout) and its
local/upstream ancestry. It is Apache-2.0 source (the upstream license is
included in the tree); it contains no build output, binaries or model weights.
Bundle SHA-256:
`900e28c856c740b1f7c2e5d2cca2c9472a7d7fdbc9e03b7fa977394a19023e05`.

## Why it is here

On 2026-12-25 the upstream/forks no longer serve the pinned core commit from
GitHub:

```text
git fetch https://github.com/abliter8-ai/hyperflare-inference.git 434b732f… 
fatal: remote error: upload-pack: not our ref 434b732f…
GET https://api.github.com/repos/abliter8-ai/hyperflare-inference/commits/434b732f… → HTTP 422
```

The commit was a lab-local merge of the then-current NVIDIA main
(`bdf5b568…`) and the local no-gpu-kv-codec work
(`aaa88ef1…`), plus one test adjustment. That exact tree was used for the
validated Core `gb10-tp2-202612250036`. GitHub's moving main or a different
commit is not a substitute. The bundle keeps the exact source available from
this repository.

## Use

From the repository root:

```bash
export HYPERFLARE_ROOT="$HOME/.local/share/eurokitty/engines/hyperflare"
git clone "$PWD/vendor/hyperflare-inference-434b732f.bundle" "$HYPERFLARE_ROOT/core"
git -C "$HYPERFLARE_ROOT/core" checkout --detach 434b732f30e3522d6c27b844be1b2cf6b7d83f1a
```

`docs/DEPLOYMENT.md` uses this path. The recipes and FlashInfer checkouts are
still cloned from their pinned public GitHub commits; only the core snapshot
is vendored here.

Verification:

```bash
git clone vendor/hyperflare-inference-434b732f.bundle /tmp/core-check
git -C /tmp/core-check checkout --detach 434b732f30e3522d6c27b844be1b2cf6b7d83f1a
git -C /tmp/core-check rev-parse HEAD   # 434b732f30e3522d6c27b844be1b2cf6b7d83f1a
```
