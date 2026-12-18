# ClusterManager

Distributed GPU training cluster manager, live multi-rank debugger, and performance monitor.

Download the latest binaries from **[Releases](https://github.com/findlamp/ClusterManager-releases/releases/latest)**.

## Install

### 1. macOS Client (Apple Silicon)

Download `ClusterManager-0.2.19-arm64.dmg` from [Releases](https://github.com/findlamp/ClusterManager-releases/releases/latest), drag `ClusterManager.app` into `/Applications`, then run once before first launch:

```bash
xattr -cr /Applications/ClusterManager.app
```

### 2. Linux Server & SDK Wheel (`x86_64`, Python 3.8+)

```bash
pip install https://github.com/findlamp/ClusterManager-releases/releases/download/v0.2.19/clustermanager-0.2.19-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
```

### 3. macOS Server & SDK Wheel (Apple Silicon `arm64`, macOS 12+, Python 3.8+)

```bash
pip install https://github.com/findlamp/ClusterManager-releases/releases/download/v0.2.19/clustermanager-0.2.19-py3-none-macosx_12_0_arm64.whl
```

## Quick Start

### Single Node

```bash
cm-node
```

### Multi-Node Cluster (Seed Auto-Discovery)

If your launcher already sets `RANK`, `WORLD_SIZE`, and `MASTER_ADDR` (Kubernetes / Slurm / TorchElastic), just run `cm-node` on every node.

Or specify them manually:

```bash
# Node 0 (seed/master, e.g. 10.0.0.1)
cm-node --rank=0 --world-size=2 --master=10.0.0.1

# Node 1 (e.g. 10.0.0.2; repeat for rank 2, 3, ...)
cm-node --rank=1 --world-size=2 --master=10.0.0.1
```

Open **ClusterManager.app** on macOS and attach to the seed address (`10.0.0.1:50351`) — all nodes are discovered automatically.

### Zero-SSH Security Zone / Single-Port Gateway Mode

If your training cluster runs inside an isolated security zone without SSH access:
- Start every node with `--exec-mode=local` (native local PTY, no `sshd` required inside containers).
- Forward **one** external endpoint (L4 TCP `gateway-host:port` or L7 HTTPS `https://gateway.example.com`) to Seed `node-0`'s gRPC port.
- In **ClusterManager.app → Attach Cluster**, choose **Jump server: Direct**, enter the forwarded gateway address as the Seed (plus `--token` if enabled), and click **Attach** — ClusterManager automatically detects the forwarded `Gateway URL` and multiplexes all nodes over that single gRPC channel.

### Auto-Start Training on Boot (`--auto-run-file` / `--auto-run`)

For unattended / Kubernetes / Slurm launches, `cm-node` can automatically create a Task Group and execute a training script once all `WORLD_SIZE` nodes have registered:

```bash
# Run the same command on every node (with RANK, WORLD_SIZE, MASTER_ADDR set):
cm-node \
  --auto-group=train-group \
  --auto-run-file=/path/to/train.sh
```

Or pass an inline command or environment variables, with optional batch auto-exit after all workers finish:

```bash
# Single-node or multi-node batch job that exits cleanly when training finishes
CM_AUTO_GROUP=train-group \
CM_AUTO_RUN_FILE=/path/to/train.sh \
CM_AUTO_EXIT=true \
  cm-node
```

| Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--auto-group <id>` | `CM_AUTO_GROUP` | `auto-group` | Task Group ID to create automatically on startup |
| `--auto-run <cmd>` | `CM_AUTO_RUN` | *(empty)* | Inline shell command to run once all workers are ready (takes precedence over `--auto-run-file`) |
| `--auto-run-file <path>` | `CM_AUTO_RUN_FILE` | *(empty)* | Path to a shell script read by rank 0 and dispatched to every node in the group |
| `--auto-run-timeout-secs <n>` | `CM_AUTO_RUN_TIMEOUT_SECS` | `300` | Timeout waiting for cluster registration, Raft election, and worker readiness |
| `--auto-exit` | `CM_AUTO_EXIT` | `false` | Shut down `cm-node` automatically once all workers finish (keep `false` to inspect logs/re-run in the UI) |
| `--auto-exit-grace-secs <n>` | `CM_AUTO_EXIT_GRACE_SECS` | `5` | Grace period before exiting under `--auto-exit` for final log/metric flush |

> **Notes:**
> - When all auto-start flags are omitted, `cm-node` behaves normally and waits for manual group creation in the UI.
> - In multi-node clusters, rank 0 orchestrates group creation and reads `--auto-run-file`, then broadcasts the script via Raft to all nodes. You can pass the exact same flags on every node (required on all nodes if `--auto-exit` is enabled so followers also exit cleanly after completion).
> - If you protect nodes with `--token <secret>` / `CM_NODE_TOKEN`, pass the same token on all nodes and when attaching in ClusterManager.app.

## Training Script Example (Breakpoint + Performance Monitor)

```python
from cm_sdk import dbg

dbg.init()
monitor = dbg.PerfMonitorClient()

for step, batch in enumerate(loader):
    monitor.record("data")
    with monitor.duration("forward"):
        loss = model(batch)
    with monitor.duration("backward"):
        loss.backward()
    with monitor.duration("optim"):
        optimizer.step()

    monitor.flush(step, enable=(step % 10 == 0), metadata={"loss": float(loss)})
    dbg.breakpoint("after-step")
```

## Training Guard (Fail-Fast, Auto-Restart) & Pure-RAM Checkpoints

Under **Debug Panel**, two new tabs provide cluster-side fault tolerance and fast in-memory checkpointing (100% pure Rust host-RAM storage, zero `pickle`, zero SSD spillover):

- **Training Guard** (runs on each group's Raft Leader 24/7):
  - **Fail-Fast Cleanup** (`--fail-fast` / `CM_FAIL_FAST`): kills lingering GPU workers via Raft `KillToIdle` when any rank exits non-zero, disconnects past `--disconnect-grace-secs` (default `60`), or all running ranks stay silent past `--hang-timeout-secs` (default `600`, automatically paused while stopped at a debugger breakpoint).
  - **Controlled Auto-Restart** (`--max-restarts` / `CM_MAX_RESTARTS`): runs `Cleaning → Healing → Cooldown → Restart`, injecting `CM_RESTART_COUNT`, `CM_LAST_FAIL_REASON`, and `CM_RECOVERED_STEP`.
- **Pure-RAM Checkpoints (`cm_sdk.ckpt`)**:
  - Stores **any arbitrary nested dict/list/tuple containing any tensors** (model weights, optimizer states with `int` keys, schedulers, RNG, `DTensor` shards, `bfloat16`/`fp8`, bytes) in `cm-node` host RAM via lazily allocated `/dev/shm` double-buffer pipes (`CM_CKPT_SOCK`).
  - **Ring Buddy Async Replication** (`--ckpt-max-buddy=1`, `--ckpt-buddy-stride=1`, `--ckpt-max-ram-gb=0` auto 40% host RAM ceiling): unique shards (`replica_size == 1`) are streamed asynchronously in the background to `(rank + stride) % world_size` so a single-node reboot heals directly from surviving peers' RAM (auto via Guard or one-click **Heal** in UI).
  - **Debug-Gated Breakpoint Load**: in **Debug Panel → RAM Checkpoints**, the `Load` and `Save` buttons unlock only when the top toolbar **Debug** toggle is lit.

### User Integration Guide (What to Change in Training Code)

- **Only using Training Guard (Fail-Fast cleanup + Auto-Restart)?** **Zero training code changes needed** — enable it directly in **Debug Panel → Training Guard** (it kills lingering/background GPU processes via `KillToIdle` and restarts with your existing BOS/disk resume script).
- **Want RAM Checkpoints (fast rollback / restart) or Frozen Model Caching (`text_encoder` / `vae`)?** Add the 4 marked blocks below once to your training script; afterwards, **everything is toggled and tuned live from the UI without modifying code or restarting training**:

```python
import os
import torch
import torch.distributed as dist
from cm_sdk import dbg
from cm_sdk.ckpt import TorchDistributedCkptClient

# [1] Initialize once at startup (safe no-op outside ClusterManager)
dbg.init(enabled=os.environ.get("CM_DBG_ENABLED", "0") == "1")
ckpt = TorchDistributedCkptClient(
    max_major_ckpt=2,          # manual/breakpoint snapshots
    max_minor_ckpt=3,          # default fallback; overridden live by UI "Keep Checkpoints"
    buddy_replication="auto",  # async ring-buddy backup when replica_size == 1
)

# [2] Frozen / read-only models (text_encoder, vae, etc.)
#     Controlled live by UI "Frozen Models Cache" toggle:
#     - OFF: calls loader_fn() directly with zero RAM cache overhead.
#     - ON : caches 1 shared copy per physical node (all 8 GPUs read concurrently on restart, saving 8x RAM).
ckpt.load_or_cache_fixed(
    "text_encoder",
    target=text_encoder,
    loader_fn=lambda: load_text_encoder_from_bos_or_disk(),
    shared=True,
)
ckpt.load_or_cache_fixed(
    "vae",
    target=vae,
    loader_fn=lambda: load_vae_from_bos_or_disk(),
    shared=True,
)

def build_state():
    # Arbitrary nested dict/list/tuple of tensors, DTensors, optimizer states, scalars, bytes
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }

def all_ranks_have_step(local_step: int | None) -> int:
    val = -1 if local_step is None else int(local_step)
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return val
    dev = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    t = torch.tensor([val], dtype=torch.int64, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())

# [3] Startup resume: Pre-BOS breakpoint -> RAM recovery -> BOS/disk fallback
restored_step = None
if ckpt.is_available():
    msg = dbg.breakpoint("before_bos_load")  # no-op when toolbar Debug toggle is OFF
    req_step = msg["data"].get("step") if isinstance(msg, dict) and msg.get("type") == "load_item" else None
    common = all_ranks_have_step(req_step if req_step is not None else ckpt.latest_train_step("train_state"))
    if common >= 0:
        restored_step = ckpt.load_train_checkpoint("train_state", common, build_state(), strict=True)

if restored_step is None:
    restored_step = load_latest_from_bos_or_pfs(model, optimizer, scheduler)

# [4] Training loop: UI-controlled periodic RAM save + arbitrary-step Debug Pause/Save/Load
for step in range(restored_step + 1, max_steps):
    train_one_step(...)

    # Rank 0 reads the live UI policy (enabled / save_every_steps / max_keep) and broadcasts
    # the exact decision to all ranks (zero NCCL deadlock risk; lambda is skipped when OFF).
    ckpt.maybe_save_step("train_state", step, build_state)

    msg = dbg.breakpoint("train_step")
    if isinstance(msg, dict) and ckpt.is_available():
        if msg.get("type") == "load_item":
            step = ckpt.load_train_checkpoint(msg["data"]["name"], msg["data"]["step"], build_state(), strict=True)
        elif msg.get("type") == "save":
            # Force-save a `major` snapshot even when periodic Training Checkpoints switch is OFF
            ckpt.store_major_checkpoint("train_state", step, build_state())
```

### Live Frontend Controls (**Debug Panel → RAM Checkpoints → Live Cache Policy**)

| Control | What it does (live across all nodes, zero restart) |
|---|---|
| **Training Checkpoints** (`ON / OFF`) | Master switch for `ckpt.maybe_save_step(...)`. When `OFF`, `build_state()` is never invoked (zero GPU/CPU/SHM overhead). |
| **Frozen Models Cache** (`ON / OFF`) | Independent switch for `ckpt.load_or_cache_fixed(...)` (`text_encoder`, `vae`). Can be left `ON` for 1s restarts even while Training Checkpoints is `OFF`. |
| **Keep Checkpoints** (`1–100`) | Rolling primary steps kept per model. Lowering it immediately evicts excess old steps to free host RAM (never evicts `fixed` frozen models). |
| **Save Every (steps)** (`0 = manual`) | Auto-save interval for `maybe_save_step`. Set `0` to only save manually via Debug **`Save`**, or lower it temporarily (e.g. `5` or `10`) when loss spikes. |
| **Max RAM / Node (GiB)** (`0 = Auto 40%`) | Per-node hard RAM ceiling. Eviction order: `buddy` → oldest `minor` → oldest `major` → `fixed` last. |
| **Buddy Replicas** (`0 = Off`, `1–16`) | Async ring backup copies on neighbor nodes for single-node reboot recovery. Setting `0` immediately drops existing buddy copies to halve RAM usage. |

**Pause & Save at Any Arbitrary Step:**
1. Click the toolbar **Debug toggle (bug icon)** mid-training — Rank 0 broadcasts the state so every rank pauses in lockstep on the exact same `step`.
2. Open **Debug Panel → RAM Checkpoints** and click **`Save`** (unlocked while Debug is active) — all ranks receive `{"type": "save", "data": None}` and save a `major` snapshot into host RAM (even if periodic auto-save is OFF).
3. Turn the **Debug toggle** off to release all ranks and continue full-speed training; any saved step can be hot-loaded later via **`Load`** when Debug is active.

## Multi-Node Clock Sync & Trace Alignment

Multi-node GPU clusters often exhibit tens to hundreds of milliseconds of OS wall-clock skew across hosts, causing PerfMonitor bars and merged Perfetto traces to stagger across nodes. ClusterManager compensates for this automatically without modifying OS clocks:

- **Intra-Cluster LAN Clock Calibration (`< 0.25 ms`)**: The seed `cm-node` measures each peer's clock offset over the cluster LAN via 4-timestamp `ClockPing` sampling (auto-refreshed every 5 minutes; also triggerable manually under **Cluster Settings → Clock Sync**).
- **PerfMonitor (`Auto | Step | Raw`)**: Defaults to `Auto` — uses LAN NTP offsets when cluster nodes run `v0.2.14+`, and automatically falls back to **Per-Node Step-Barrier Median Alignment** on older `cm-node` clusters (aligning running jobs with zero restarts while preserving intra-node GPU ordering and single-step stragglers).
- **Perfetto (`Align Clocks`)**: Automatically shifts multi-node trace timestamps during both local merge and remote Plan C viewing (toggleable in the Perfetto toolbar).

## MCP Server (Antigravity / Codex / Gemini CLI)

While `ClusterManager.app` (or headless `cm-server`) is running, it exposes a built-in Streamable HTTP MCP server at `http://127.0.0.1:50052/mcp`.

```bash
# Antigravity CLI (agy)
agy mcp add cluster http://127.0.0.1:50052/mcp

# Codex CLI
codex mcp add clustermanager --url http://127.0.0.1:50052/mcp

# Gemini CLI
gemini mcp add --scope user --transport http clustermanager http://127.0.0.1:50052/mcp
```

- **Read-only tools** (clusters, jump servers, workers, logs, GPU usage, `py-spy` stacks, PerfMonitor, Perfetto, experiments) are always available.
- **Write / control tools** (`attach_cluster`, `detach_cluster`, `set_group_command`, `start_group`, `stop_group`, `kill_group`, breakpoints) follow a strict two-step contract (`set_group_command` → `start_group`) and prompt for centered in-app approval (`Deny` / `Allow Once` / `Allow Session`) scoped per `Mcp-Session-Id`. Authorized external sessions appear as revocable tags on the target Task Group card.

## Documentation

- [System Monitor Guide (Data / Training / Inference Telemetry & Readiness)](docs/system-monitor.md)
- [cm-node gRPC Protocol (`proto/cm.proto`)](proto/cm.proto) — direct gRPC interface for `cm-node` (`authorization: Bearer <token>`, optional Seed L7 proxy header `x-cm-target-node`)
