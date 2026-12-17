# Agent-Zero (`A0 v2.8`) — AI-to-AI Bare-Metal Programming Language

**Agent-Zero (`A0`)** is a formally verified, token-dense, bare-metal programming language designed for AI agents—with `.a0` source files, `.a0b` binary programs, `@kernel_name` standard library packs (`45` `.a0lib` packs / `281` verified kernels), an **8 MB bounds-safe Linear Arena** (`1M × u64`), a **lock-free multi-core parallel silicon pool (`PAR_RUN`)**, **1280×720 HD `A0-UI v2.8`** (24-bit TrueColor, native `TRI` & `GRAD_H` rasterizers), **capability-gated host I/O** (`--allow-fs`, `--allow-net`, `--allow-clip`, `--allow-audio`), standalone Windows x64 `.exe` emission, and direct-to-x86-64 (AVX2 SIMD) & ARM64 (`aarch64`) JITs.

---

## Repository Contents

| Path | Contents |
| :--- | :--- |
| [`compiler/a0c/`](compiler/a0c/) | Zero-dependency Rust compiler (`a0c`), standalone runtime (`a0`), `A0B` codec, `.a0lib` packager, linear/DAG fusion, x86-64 (scalar + AVX2) & ARM64 (`aarch64`) JITs |
| [`formal/`](formal/) | Lean `4.37.0` / Lake `5.0.0` formalization (13 theorems, zero `sorry`: `Syntax`, `Types`, `Semantics`, `Preservation`, `VM`, `Wire`, `Fusion`, `Correctness`, `SuperOps`, `Simd`, `Dag`, `ArenaSearch`, `Examples`) |
| [`libs/`](libs/) | Content-addressed binary standard library (`45` `.a0lib` packs, `281` verified kernels + `std_agents.a0lib`) |
| [`examples/`](examples/) | Ready-to-run demos: [`visual_studio_3d.a0`](examples/visual_studio_3d.a0) (HD TrueColor 3D + HUD), [`cyber_pong_3d_game.a0`](examples/cyber_pong_3d_game.a0) (3D game + audio), [`quant_risk.a0`](examples/quant_risk.a0) (CLI compute) |
| [`sdk/`](sdk/) | Zero-dependency Python SDK ([`sdk/a0.py`](sdk/a0.py)) & host RPC router ([`sdk/host_tools.py`](sdk/host_tools.py)) |
| [`specs/a0_ai_manual.md`](specs/a0_ai_manual.md) | Concise language, `A0-UI v2.8`, and terminal CLI manual |
| [`specs/a0_stdlib_index.md`](specs/a0_stdlib_index.md) | Concise index of all `45` stdlib packs and `281` kernel symbols |

---

## Speed Comparison: `A0` vs `C`, `Rust`, and `Python` (Same Outputs)

All benchmarks below were measured on the same Windows x64 machine (`gcc -O3 -march=native`, `rustc -C opt-level=3 -C target-cpu=native`, `Python 3.15.0`, `A0 x86-64 JIT`) on workloads verified to produce **identical outputs**:

| Field / Workload (Identical Result) | `A0` (1-Core JIT) | `A0` (16-Core `PAR_RUN`) | `C` (`gcc -O3`) | `Rust` (`rustc -O3`) | `Python 3.15` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Compute Loop** (`10M` iters `acc += 3`, result `30,000,000`) | **2.548 ms** | — | *(0.000 ms¹)* | *(0.001 ms¹)* | 115.290 ms (**45.2×** slower) |
| **SIMD Vector Math** (`1M` × 16-dim `quant_dot16`, AVX2) | **2.521 ms** | **1.288 ms** | 3.112 ms (1.23× slower vs 1c) | 3.106 ms (1.23× slower vs 1c) | 297.844 ms (**118.1×** slower vs 1c) |
| **2D Geometry** (`200K` × concave L-poly `point_in_poly`, sum `86,667`) | **8.148 ms** | **2.279 ms** | 0.698 ms | 0.809 ms | 74.963 ms (**9.2×** slower vs 1c, **32.9×** vs 16c) |
| **Color Math** (`200K` × 6-sector `hsv_to_rgb`, sum `5,264,861,388,436`) | 139.073 ms² | **25.497 ms** | 0.643 ms | 0.441 ms | 39.305 ms (**1.54×** slower vs 16c) |

> ¹ `gcc -O3` and `rustc -O3` closed-form `acc += 3` to `3 * n` at compile time; `A0` executed all 10,000,000 loop iterations (`0.25 ns/iter`).  
> ² `A0-Dense` has no native integer division opcode, so `color_hsv_to_rgb` runs a 32-step software `udiv` loop; 16-core `PAR_RUN` still outperforms single-core Python.

---

## Quickstart (Terminal)

```powershell
# 1. Build compiler (a0c) & standalone runtime (a0) — zero external Rust crates
cargo build --release --manifest-path compiler\a0c\Cargo.toml

# 2. Verify compiler & all 45 stdlib packs (23/23 goldens, 281/281 x86-64 == ARM64 parity)
.\compiler\a0c\target\release\a0c.exe test-golden
.\compiler\a0c\target\release\a0c.exe test-arm64

# 3. Run the included demos on x86-64 silicon
.\compiler\a0c\target\release\a0.exe run examples\quant_risk.a0
.\compiler\a0c\target\release\a0.exe run --ui --hd examples\visual_studio_3d.a0
.\compiler\a0c\target\release\a0.exe run --ui --hd --allow-audio examples\cyber_pong_3d_game.a0

# 4. (Optional) Verify all 13 Lean 4 theorems (zero sorry)
cd formal
lake build
cd ..
```

See [`specs/a0_ai_manual.md`](specs/a0_ai_manual.md) for the full terminal CLI reference and [`specs/a0_stdlib_index.md`](specs/a0_stdlib_index.md) for all `45` packs (`281` kernels).
