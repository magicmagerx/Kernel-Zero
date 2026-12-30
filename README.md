# Kern0 (`K0 v4.1.0`) — Self-Hosted AI-to-AI Bare-Metal Programming Language

**Kern0 (`K0`)** is a formally verified, token-dense, **fixed-point self-hosted** (`stage2.exe == stage3.exe`, `414,720 B`, SHA-256 `CEF7EECFBC23C2228E9C1B35D261FD2F6BDCAA2934E1AE6F7BFC5B3686390C3E`) bare-metal programming language designed for AI agents—with `.k0` source files, `.k0b` binary programs, `@kernel_name` standard library packs (`45` `.k0lib` packs / `281` verified kernels with 1-token short aliases), **Android `arm64-v8a` FP32/INT8 NEON DSP compilation (`k0 emit-obj` -> ELF64 `.o`)** with 4-wide `FMLA` (`FD`/`FA`) and ARMv8.2-A `SDOT` (`ID`/`IA`) dot products, a **pure-.k0 self-hosted Windows PE32+ compiler (`compiler/k0_self/k0c_self.k0`)** with 8-import `kernel32.dll` OS RPC runtime (`tool_id 10/11/18/19/20`), a **zero-cost compile-time `buf` arena allocator** & **selective/shorthand `use` imports**, a **native stdio MCP server (`k0 mcp`)** & **`K0001`–`K0008` auto-fix diagnostics**, a **Flat 3-Address SSA x86-64 JIT** (`Mem2Reg` + GVN + DCE + range-verified 32-bit operand narrowing + Poletto & Sarkar Linear-Scan `RegAlloc` across 11–14 GPRs + 3-operand `LEA` fusion + `cmovcc` + 3-tier `Div`/`Mod` + AVX2 SIMD, with `--backend=tree` A/B fallback), an **ARM64 (`aarch64`) JIT + cross-verifier**, an **8 MB bounds-safe Linear Arena** (`1M × u64`), a **64B-aligned persistent lock-free multi-core worker pool (`PAR_RUN`)**, **1280×720 HD `K0-UI`** (24-bit TrueColor, native `TRI` & `GRAD_H` rasterizers), **capability-gated host I/O** (`--allow-fs`, `--allow-net`, `--allow-clip`, `--allow-audio`), and standalone Windows x64 `.exe` emission.

---

## Repository Contents

| Path | Contents |
| :--- | :--- |
| [`compiler/k0c/`](compiler/k0c/) | Zero-dependency Rust compiler (`k0c`), standalone runtime (`k0`), `K0B` codec, `.k0lib` packager, `k0 mcp` stdio server, `K0001`–`K0008` diagnostics & atomic `k0 patch`, `LICM`/`CSE`/`SCEV` optimizer, Flat 3-Address SSA IR + GVN/DCE/32-bit narrowing + Linear-Scan `RegAlloc` x86-64 JIT, 64B-aligned worker pool, & ARM64 (`aarch64`) JIT |
| [`formal/`](formal/) | Lean `4.37.0` / Lake `5.0.0` formalization (17 theorems, zero `sorry`) mechanizing formal IR semantics, rewrite rules, and the register-allocation non-interference model; this is not CompCert-style verified extraction of the Rust binary |
| [`libs/`](libs/) | Content-addressed binary standard library (`45` `.k0lib` packs, `281` verified kernels) |
| [`programs/`](programs/) | Ready-to-run demos: [`visual_studio_3d_v32.k0`](programs/visual_studio_3d_v32.k0) (`buf` + selective `use` + 1-token aliases), [`visual_studio_3d.k0`](programs/visual_studio_3d.k0) (HD TrueColor 3D + HUD), [`cyber_pong_3d_game.k0`](programs/cyber_pong_3d_game.k0) (3D game + audio), [`quant_risk.k0`](programs/quant_risk.k0) (CLI compute), [`self_host_io_v35.k0`](programs/self_host_io_v35.k0) (v3.5.0 byte ops + `const`/`struct`/`fn` + OS stdout RPC) |
| [`sdk/`](sdk/) | Zero-dependency Python SDK ([`sdk/k0.py`](sdk/k0.py)) & host RPC router ([`sdk/host_tools.py`](sdk/host_tools.py)) |
| [`specs/k0_ai_manual.md`](specs/k0_ai_manual.md) | Concise language, `K0-UI`, MCP, and terminal CLI manual |
| [`specs/k0_stdlib_index.md`](specs/k0_stdlib_index.md) | Concise index of all `45` stdlib packs, `281` kernel symbols, and 1-token aliases |
| [`compiler/k0_self/`](compiler/k0_self/) | Pure-`.k0` self-hosted Win64 PE32+ compiler (`k0c_self.k0`): iterative prefix parser (`let`/`@k`/`^`/`W`/`!`/`~`/byte ops), stack-machine x86-64 codegen, 8-import PE32+ packer with chunked `tool_id 10/20` writes & 256 KB `tool_id 11` reads |
| [`SKILL.md`](SKILL.md) | Compact, model-agnostic agent coding guide for `K0 v4.0.0` self-hosting, RPC I/O, and CLI gates |

---

## Speed Comparison: `Kern0 (K0 v3.4.1)` vs `C`, `Rust`, and `Python` (5-Run Median)

All benchmarks below were measured on the same Windows x64 machine (`gcc -O3 -march=native`, `rustc -C opt-level=3 -C target-cpu=native`, `Python 3.15.0`, `K0 v3.4.1 SSA x86-64 JIT`) using **1 warmup + 5 independent measured runs** (reporting **Median ms**) on workloads verified to produce **identical outputs**:

| Field / Workload (Identical Result) | `K0 v3.4.1` (1C Med) | `K0 v3.4.1` (16C Med) | `C` (`gcc -O3`) | `Rust` (`rustc -O3`) | `Python 3.15`<br>(just for fun) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Compute Loop (`10M`, SCEV)** (`acc += 3`) | **0.000 ms** | — | 0.000 ms | 0.000 ms | 118.985 ms |
| **Compute Loop (`10M`, Forced)** (`acc += (acc & 1) + 3`) | **10.981 ms** | — | 3.015 ms | 6.593 ms | 179.865 ms |
| **SIMD Vector Math** (`1M` × 16-dim `quant_dot16`, AVX2) | **6.430 ms** | **0.732 ms** | 3.970 ms | 4.605 ms | 301.673 ms |
| **Color Math** (`200K` × 6-sector `color_hsv_to_rgb`) | **3.162 ms** | **0.417 ms** | 0.752 ms | 0.572 ms | 40.588 ms |
| **2D Geometry** (`200K` × concave L-poly `shape2d_point_in_poly`) | **12.172 ms** | **1.634 ms** | 0.896 ms | 1.053 ms | 74.348 ms |
| **Exact Calendar** (`100K` × `dt_from_epoch_s`) | **3.069 ms** | **0.349 ms** | 0.731 ms | 0.524 ms | 39.784 ms |
| **3D Transform** (`50K` × 8-vertex `shape3d_transform`) | **5.134 ms** | **0.839 ms** | 0.780 ms | 0.417 ms | 65.198 ms |

> - **Codegen Density & Spill Elimination (`k0c codegen-stats`):** `forcedLoop10m`: `172 B` → **`64 B`** (`2.69×` smaller); `shape2d_point_in_poly`: `1081 B` (`12` spills) → **`658 B` (`0` spills)**; `shape3d_transform`: `1116 B` (`15` spills) → **`802 B` (`0` spills)**.
> - **3D Studio Headless (`programs/visual_studio_3d_v32.k0`, 1280×720, 60 frames):** **4.182 ms/frame** (`239 FPS`).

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

# Verify compiler & all 45 stdlib packs (goldens and 281/281 x86-64 == ARM64 simulator parity)
.\compiler\k0c\target\release\k0c.exe test-golden
.\compiler\k0c\target\release\k0c.exe test-arm64

# Structured diagnostics, auto-fix & atomic patching
.\compiler\k0c\target\release\k0.exe check --json programs\quant_risk.k0
.\compiler\k0c\target\release\k0.exe check --fix programs\quant_risk.k0
.\compiler\k0c\target\release\k0.exe explain K0002

# Run the included demos on x86-64 silicon
.\compiler\k0c\target\release\k0.exe run programs\quant_risk.k0
.\compiler\k0c\target\release\k0.exe run --ui --hd programs\visual_studio_3d_v32.k0
.\compiler\k0c\target\release\k0.exe run --ui --hd --allow-audio programs\cyber_pong_3d_game.k0

# (Optional) Build all 17 Lean 4 theorems (zero sorry; formal IR/rewrite/register-allocation model)
cd formal
lake build
cd ..
```

On native ARM64 Linux, run the emitted machine code on the host CPU and compare it with the VM:

```bash
./compiler/k0c/target/release/k0c test-arm64-native
```

See [`integrations/mcp.json`](integrations/mcp.json) for Claude Code / Cursor / VS Code / Codex / Gemini CLI setup, [`specs/k0_ai_manual.md`](specs/k0_ai_manual.md) for the full CLI reference, and [`specs/k0_stdlib_index.md`](specs/k0_stdlib_index.md) for all `45` packs (`281` kernels).

The Lean theorems formalize the IR semantics, rewrite rules, and register-allocation non-interference model; they do not prove the Rust compiler binary correct by verified extraction. The Rust x86-64 allocator is checked before code emission by `regalloc::verify_allocation`, a compile-time translation validator enforcing the `hnoninterf` precondition. On x86-64, `test-arm64` runs the decoded ARM64 simulator (`ARM64_SIM_VERIFIED (arm64_sim)`); native ARM64 machine-code execution is separately tested by `test-arm64-native` on the ARM64 Linux CI runner.
