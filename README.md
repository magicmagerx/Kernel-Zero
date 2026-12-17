# Agent-Zero (`A0 v3.0.1`) — AI-to-AI Bare-Metal Programming Language

**Agent-Zero (`A0`)** is a formally verified, token-dense, bare-metal programming language designed for AI agents—with `.a0` source files, `.a0b` binary programs, `@kernel_name` standard library packs (`45` `.a0lib` packs / `281` verified kernels), a **register-allocated x86-64 JIT** (`RegAlloc` + loop-local `Mem2Reg` + `LICM` + `CSE` + `SCEV` + 3-tier hardware/magic `Div`/`Mod` + AVX2 SIMD), an **ARM64 (`aarch64`) JIT + cross-verifier**, an **8 MB bounds-safe Linear Arena** (`1M × u64`), a **persistent lock-free multi-core worker pool (`PAR_RUN`)**, **1280×720 HD `A0-UI`** (24-bit TrueColor, native `TRI` & `GRAD_H` rasterizers), **capability-gated host I/O** (`--allow-fs`, `--allow-net`, `--allow-clip`, `--allow-audio`), and standalone Windows x64 `.exe` emission.

---

## Repository Contents

| Path | Contents |
| :--- | :--- |
| [`compiler/a0c/`](compiler/a0c/) | Zero-dependency Rust compiler (`a0c`), standalone runtime (`a0`), `A0B` codec, `.a0lib` packager, `LICM`/`CSE`/`SCEV` optimizer, persistent worker pool, x86-64 (`RegAlloc`/`Mem2Reg`/AVX2) & ARM64 (`aarch64`) JITs |
| [`formal/`](formal/) | Lean `4.37.0` / Lake `5.0.0` formalization (15 theorems, zero `sorry`: `Syntax`, `Types`, `Semantics`, `Preservation`, `VM`, `Wire`, `Fusion`, `Correctness`, `SuperOps`, `Simd`, `Dag`, `ArenaSearch`, `DivModOpt`, `RegAllocMem2Reg`, `Examples`) |
| [`libs/`](libs/) | Content-addressed binary standard library (`45` `.a0lib` packs, `281` verified kernels + `std_agents.a0lib`) |
| [`examples/`](examples/) | Ready-to-run demos: [`visual_studio_3d.a0`](examples/visual_studio_3d.a0) (HD TrueColor 3D + HUD), [`cyber_pong_3d_game.a0`](examples/cyber_pong_3d_game.a0) (3D game + audio), [`quant_risk.a0`](examples/quant_risk.a0) (CLI compute) |
| [`sdk/`](sdk/) | Zero-dependency Python SDK ([`sdk/a0.py`](sdk/a0.py)) & host RPC router ([`sdk/host_tools.py`](sdk/host_tools.py)) |
| [`specs/a0_ai_manual.md`](specs/a0_ai_manual.md) | Concise language, `A0-UI`, and terminal CLI manual |
| [`specs/a0_stdlib_index.md`](specs/a0_stdlib_index.md) | Concise index of all `45` stdlib packs and `281` kernel symbols |

---

## Speed Comparison: `A0 v3.0.1` vs `C`, `Rust`, and `Python` (Same Outputs)

All benchmarks below were measured on the same Windows x64 machine (`gcc -O3 -march=native`, `rustc -C opt-level=3 -C target-cpu=native`, `Python 3.15.0`, `A0 v3.0.1 x86-64 JIT`) on workloads verified to produce **identical outputs**:

| Field / Workload (Identical Result) | `A0` (1-Core JIT) | `A0` (16-Core `PAR_RUN`) | `C` (`gcc -O3`) | `Rust` (`rustc -O3`) | `Python 3.15`<br>(just for fun) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Compute Loop (`10M`, SCEV)** (`acc += 3`) | **0.000 ms** | — | 0.000 ms | 0.000 ms | 118.985 ms |
| **Compute Loop (`10M`, Forced)** (`acc += (acc & 1) + 3`) | **4.104 ms** | — | 2.392 ms | 4.746 ms | 179.865 ms |
| **SIMD Vector Math** (`1M` × 16-dim `quant_dot16`, AVX2) | **2.147 ms** | **0.464 ms** | 3.042 ms | 3.202 ms | 301.673 ms |
| **Color Math** (`200K` × 6-sector `color_hsv_to_rgb`) | **1.009 ms** | **0.223 ms** | 0.629 ms | 0.431 ms | 40.588 ms |
| **2D Geometry** (`200K` × concave L-poly `shape2d_point_in_poly`) | **4.638 ms** | **0.825 ms** | 0.698 ms | 0.808 ms | 74.348 ms |
| **Exact Calendar** (`100K` × `dt_from_epoch_s`) | **0.859 ms** | **0.183 ms** | 0.589 ms | 0.414 ms | 39.784 ms |
| **3D Transform** (`50K` × 8-vertex `shape3d_transform`) | **2.262 ms** | **0.466 ms** | 0.611 ms | 0.328 ms | 65.198 ms |

> - **3D Studio Headless (`examples/visual_studio_3d.a0`, 1280×720, 60 frames):** **2.154 ms/frame** (`464 FPS`).

---

## Quickstart (Terminal)

```powershell
# 1. Build compiler (a0c) & standalone runtime (a0) — zero external Rust crates
cargo build --release --manifest-path compiler\a0c\Cargo.toml

# 2. Verify compiler & all 45 stdlib packs (31/31 goldens, 281/281 x86-64 == ARM64 parity)
.\compiler\a0c\target\release\a0c.exe test-golden
.\compiler\a0c\target\release\a0c.exe test-arm64

# 3. Run the included demos on x86-64 silicon
.\compiler\a0c\target\release\a0.exe run examples\quant_risk.a0
.\compiler\a0c\target\release\a0.exe run --ui --hd examples\visual_studio_3d.a0
.\compiler\a0c\target\release\a0.exe run --ui --hd --allow-audio examples\cyber_pong_3d_game.a0

# 4. (Optional) Verify all 15 Lean 4 theorems (zero sorry)
cd formal
lake build
cd ..
```

See [`specs/a0_ai_manual.md`](specs/a0_ai_manual.md) for the full terminal CLI reference and [`specs/a0_stdlib_index.md`](specs/a0_stdlib_index.md) for all `45` packs (`281` kernels).
