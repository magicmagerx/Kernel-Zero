# Agent-Zero (`A0 v2.8`) — Language & Terminal Manual

**Agent-Zero (`A0`)** is a formally verified, token-dense, bare-metal programming language that compiles directly to x86-64 (scalar + AVX2) and ARM64 (`aarch64`) machine code.

---

## 1. Types, Effects & `A0-Dense` Syntax

- **Effects:** `0` = `Pure` (no memory/I/O), `1` = `State` (256-word L1 `mem` + 8 MB `arena`), `2` = `Agent` (channel I/O `!` / `~`).
- **Types & Lambdas:** `N` = `u64`, `\N<eff><body>` = lambda (`\N0`, `\N1`, `\N2`), `a b c d` or `@i` = De Bruijn variables `0..3` / `i`.

| Op | Meaning | Effect |
| :--- | :--- | :---: |
| `#n` / `a..d` / `@i` | `u64` literal / De Bruijn var `0..3` / var `i` | `0` |
| `+` `-` `*` `=` `&` `\|` `>` | Wrapping add / Sat-sub / Mul / Eq (`1`/`0`) / AND / OR / Shr | `max` |
| `? c t f` / `$ f a` / `^ n i b` | Branch (`c==0`) / Apply / Loop `n` times (`a`=acc) | `max` |
| `W n init body` | Early-exit bounded loop (stops when `(acc >> 63) == 0`) | `max` |
| `[ idx` / `] idx val` | L1 scratchpad load/store (`mem[idx & 255]`) | `1` |
| `{ idx` / `} idx val` | 8 MB Arena load/store (`arena[idx & 0xFFFFF]`) | `1` |
| `C x lo hi` / `G x th hi lo` | Clamp `[lo, hi]` / Threshold gate (`x <= th ? lo : hi`) | `max` |
| `A slot delta` | Accumulate (`mem[slot] += delta`) | `1` |
| `K n wb xb` / `M n wb xb` | AVX2 dot product in L1 `mem` / 8 MB `arena` | `1` |
| `!ch e` / `~ch` | Emit `e` on channel `ch` / Receive `u64` from `ch` | `2` |

---

## 2. Surface Sugar & Standard Library Usage

- **Imports:** `use libs/<pack>.a0lib` loads verified kernels; invoke by `@kernel_name` (`$ @k a1`, `$$ @k a1 a2`, `$$$ @k a1 a2 a3`).
- **Bindings & Strings:** `let x = expr;` for lexical bindings; `str_def NAME @ idx = "TEXT";` + `@init_strings` for packed ASCII strings in `arena`.
- **UI (`A0-UI v2.8`, `--ui --hd` 1280×720):** `~21` reads packed input `(btn, key, my, mx, tick)`; `!20` emits draw commands (`0..63` palette or `0x01000000 | 0x00RRGGBB` 24-bit TrueColor, including `op=11 TRI`, `op=12 GRAD_H`, `op=13 ARENA_DRAW`).
- **Capabilities:** Host I/O is sandboxed by default and requires explicit opt-in flags: `--allow-fs`, `--allow-net`, `--allow-clip`, `--allow-audio`.

---

## 3. Terminal CLI Reference (`a0` & `a0c`)

Run all commands from the repository root:

```powershell
# Build compiler (a0c) and standalone runtime (a0) — zero external Rust crates
cargo build --release --manifest-path compiler\a0c\Cargo.toml

# Verify compiler & all 45 stdlib packs (23/23 goldens, 281/281 x86-64 == ARM64 parity)
.\compiler\a0c\target\release\a0c.exe test-golden
.\compiler\a0c\target\release\a0c.exe test-arm64

# Rebuild all 45 .a0lib packs in libs/
.\compiler\a0c\target\release\a0c.exe build-stdlib

# Run any .a0 or .a0b file on x86-64 silicon
.\compiler\a0c\target\release\a0.exe run examples\quant_risk.a0

# Launch a 1280x720 TrueColor UI app (with optional capability flags)
.\compiler\a0c\target\release\a0.exe run --ui --hd examples\visual_studio_3d.a0
.\compiler\a0c\target\release\a0.exe run --ui --hd --allow-audio examples\cyber_pong_3d_game.a0

# Headless UI test & PPM frame capture (CI-friendly)
.\compiler\a0c\target\release\a0.exe run --ui --hd --ui-headless 60 --click-at 130,560 --ppm frame.ppm examples\visual_studio_3d.a0

# Multi-core parallel silicon benchmark & standalone .exe emission
.\compiler\a0c\target\release\a0.exe bench-par examples\quant_risk.a0 --threads 16 --iters 1000000
.\compiler\a0c\target\release\a0.exe build examples\quant_risk.a0 -o quant_risk.a0b
.\compiler\a0c\target\release\a0.exe emit-exe examples\quant_risk.a0 -o quant_risk.exe
```
