# ClusterManager

Distributed GPU training cluster manager, live multi-rank debugger, and performance monitor.

Download the latest binaries from **[Releases](https://github.com/findlamp/ClusterManager-releases/releases/latest)**.

## Install

### 1. macOS Client (Apple Silicon)

Download `ClusterManager-0.2.15-arm64.dmg` from [Releases](https://github.com/findlamp/ClusterManager-releases/releases/latest), drag `ClusterManager.app` into `/Applications`, then run once before first launch:

```bash
xattr -cr /Applications/ClusterManager.app
```

### 2. Linux Server (`x86_64`, Python 3.8+)

```bash
pip install https://github.com/findlamp/ClusterManager-releases/releases/download/v0.2.14/clustermanager-0.2.14-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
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
