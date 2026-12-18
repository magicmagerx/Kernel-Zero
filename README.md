# Kern0 (`K0 v3.3`) — AI-to-AI Bare-Metal Programming Language

**Kern0 (`K0`)** is a formally verified, token-dense, bare-metal programming language designed for AI agents—with `.k0` source files, `.k0b` binary programs, `@kernel_name` standard library packs (`45` `.k0lib` packs / `281` verified kernels with 1-token short aliases), a **zero-cost compile-time `buf` arena allocator** & **selective/shorthand `use` imports**, a **native stdio MCP server (`k0 mcp`)** & **`K0001`–`K0008` auto-fix diagnostics**, a **register-allocated x86-64 JIT** (`RegAlloc` + loop-local `Mem2Reg` + `LICM` + `CSE` + `SCEV` + cost-gated 4× loop unrolling + macro-fused `dec/jnz` + inlined native batch entry + 3-tier hardware/magic `Div`/`Mod` + AVX2 SIMD), an **ARM64 (`aarch64`) JIT + cross-verifier**, an **8 MB bounds-safe Linear Arena** (`1M × u64`), a **64B-aligned persistent lock-free multi-core worker pool (`PAR_RUN`)**, **1280×720 HD `K0-UI`** (24-bit TrueColor, native `TRI` & `GRAD_H` rasterizers), **capability-gated host I/O** (`--allow-fs`, `--allow-net`, `--allow-clip`, `--allow-audio`), and standalone Windows x64 `.exe` emission.

---

## Repository Contents

| Path | Contents |
| :--- | :--- |
| [`compiler/k0c/`](compiler/k0c/) | Zero-dependency Rust compiler (`k0c`), standalone runtime (`k0`), `K0B` codec, `.k0lib` packager, `k0 mcp` stdio server, `K0001`–`K0008` diagnostics & atomic `k0 patch`, `LICM`/`CSE`/`SCEV` optimizer, 64B-aligned worker pool, x86-64 (`RegAlloc`/`Mem2Reg`/4× unroll/batch/AVX2) & ARM64 (`aarch64`) JITs |
| [`formal/`](formal/) | Lean `4.37.0` / Lake `5.0.0` formalization (16 theorems, zero `sorry`: `Syntax`, `Types`, `Semantics`, `Preservation`, `VM`, `Wire`, `Fusion`, `Correctness`, `SuperOps`, `Simd`, `Dag`, `ArenaSearch`, `DivModOpt`, `RegAllocMem2Reg`, `LoopUnrollFusion`, `Examples`) |
| [`libs/`](libs/) | Content-addressed binary standard library (`45` `.k0lib` packs, `281` verified kernels) |
| [`examples/`](examples/) | Ready-to-run demos: [`visual_studio_3d_v32.k0`](examples/visual_studio_3d_v32.k0) (`buf` + selective `use` + 1-token aliases), [`visual_studio_3d.k0`](examples/visual_studio_3d.k0) (HD TrueColor 3D + HUD), [`cyber_pong_3d_game.k0`](examples/cyber_pong_3d_game.k0) (3D game + audio), [`quant_risk.k0`](examples/quant_risk.k0) (CLI compute) |
| [`sdk/`](sdk/) | Zero-dependency Python SDK ([`sdk/k0.py`](sdk/k0.py)) & host RPC router ([`sdk/host_tools.py`](sdk/host_tools.py)) |
| [`specs/k0_ai_manual.md`](specs/k0_ai_manual.md) | Concise language, `K0-UI`, MCP, and terminal CLI manual |
| [`specs/k0_stdlib_index.md`](specs/k0_stdlib_index.md) | Concise index of all `45` stdlib packs, `281` kernel symbols, and 1-token aliases |

---

## Speed Comparison: `Kern0 (K0 v3.3)` vs `C`, `Rust`, and `Python` (5-Run Median)

All benchmarks below were measured on the same Windows x64 machine (`gcc -O3 -march=native`, `rustc -C opt-level=3 -C target-cpu=native`, `Python 3.15.0`, `K0 v3.3 x86-64 JIT`) using **1 warmup + 5 independent measured runs** (reporting **Median ms**) on workloads verified to produce **identical outputs**:

| Field / Workload (Identical Result) | `K0 v3.3` (1C Med) | `K0 v3.3` (16C Med) | `C` (`gcc -O3`) | `Rust` (`rustc -O3`) | `Python 3.15`<br>(just for fun) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Compute Loop (`10M`, SCEV)** (`acc += 3`) | **0.000 ms** | — | 0.000 ms | 0.000 ms | 118.985 ms |
| **Compute Loop (`10M`, Forced)** (`acc += (acc & 1) + 3`) | **4.268 ms** | — | 2.446 ms | 4.745 ms | 179.865 ms |
| **SIMD Vector Math** (`1M` × 16-dim `quant_dot16`, AVX2) | **1.898 ms** | **0.636 ms** | 3.111 ms | 3.151 ms | 301.673 ms |
| **Color Math** (`200K` × 6-sector `color_hsv_to_rgb`) | **0.963 ms** | **0.183 ms** | 0.607 ms | 0.439 ms | 40.588 ms |
| **2D Geometry** (`200K` × concave L-poly `shape2d_point_in_poly`) | **4.270 ms** | **0.710 ms** | 0.705 ms | 0.820 ms | 74.348 ms |
| **Exact Calendar** (`100K` × `dt_from_epoch_s`) | **0.843 ms** | **0.162 ms** | 0.575 ms | 0.420 ms | 39.784 ms |
| **3D Transform** (`50K` × 8-vertex `shape3d_transform`) | **2.207 ms** | **0.386 ms** | 0.622 ms | 0.331 ms | 65.198 ms |

> - **3D Studio Headless (`examples/visual_studio_3d_v32.k0`, 1280×720, 60 frames):** **2.162 ms/frame** (`463 FPS`).

---

## Quickstart (Terminal & AI Agents via MCP)

```powershell
# 1. One-line local install (Windows PowerShell) — installs k0, k0c, and 45 .k0lib packs
.\install.ps1

# 2. Initialize any project for AI coding agents (writes .mcp.json + AGENTS.md)
k0 init .
k0 mcp .
```

```powershell
# Build from source (zero external Rust crates)
cargo build --release --manifest-path compiler\k0c\Cargo.toml

# Verify compiler & all 45 stdlib packs (40/40 goldens, 281/281 x86-64 == ARM64 parity)
.\compiler\k0c\target\release\k0c.exe test-golden
.\compiler\k0c\target\release\k0c.exe test-arm64

# Structured diagnostics, auto-fix & atomic patching
.\compiler\k0c\target\release\k0.exe check --json examples\quant_risk.k0
.\compiler\k0c\target\release\k0.exe check --fix examples\quant_risk.k0
.\compiler\k0c\target\release\k0.exe explain K0002

# Run the included demos on x86-64 silicon
.\compiler\k0c\target\release\k0.exe run examples\quant_risk.k0
.\compiler\k0c\target\release\k0.exe run --ui --hd examples\visual_studio_3d_v32.k0
.\compiler\k0c\target\release\k0.exe run --ui --hd --allow-audio examples\cyber_pong_3d_game.k0

# (Optional) Verify all 16 Lean 4 theorems (zero sorry)
cd formal
lake build
cd ..
```

See [`integrations/mcp.json`](integrations/mcp.json) for Claude Code / Cursor / VS Code / Codex / Gemini CLI setup, [`specs/k0_ai_manual.md`](specs/k0_ai_manual.md) for the full CLI reference, and [`specs/k0_stdlib_index.md`](specs/k0_stdlib_index.md) for all `45` packs (`281` kernels).
