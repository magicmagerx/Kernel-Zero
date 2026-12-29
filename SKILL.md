---
name: kern0
description: Write, verify, benchmark, and compile Kern0 (K0 v4.0.0) bare-metal programs to native x86-64/ARM64 machine code and standalone Windows PE32+ executables (fixed-point self-hosted).
---

# Kern0 (`K0 v4.0.0`) — Agent Coding Guide

Kern0 is a zero-dependency, AI-to-AI bare-metal language that compiles directly to x86-64 (AVX2 SSA JIT) and ARM64 (`aarch64`) machine code with strict effect sandboxing (`Pure < State < Agent`) and bit-exact `VM == x86-64 SSA == Tree == ARM64` parity.

## Quick Commands

- Run a `.k0` program:
  - `k0 run program.k0` (VM + SSA JIT, default-deny sandbox)
  - `k0 run --allow-fs program.k0` (enable sandboxed file I/O RPC `10`/`11`)
- Emit a standalone Windows x64 `.exe` (no external linker, 8 MB arena, live OS I/O):
  - `k0 emit-exe program.k0 -o out.exe`
- Emit canonical ASCII Core-K0 (used for fixed-point self-hosting):
  - `k0 emit-core compiler/k0_self/k0c_self.k0 -o k0c_self.core.k0`
- Fixed-point self-hosting bootstrap (`stage2.exe == stage3.exe`, `414,720 B`):
  - `k0 emit-exe compiler/k0_self/k0c_self.k0 -o stage1.exe`
  - `.\stage1.exe k0c_self.core.k0 stage2.exe`
  - `.\stage2.exe k0c_self.core.k0 stage3.exe`
- Compiler verification gates (run from repo root):
  - `cargo test --manifest-path compiler/k0c/Cargo.toml`
  - `k0c test-golden` (VM / SSA / Tree / K0B wire parity)
  - `k0c test-arm64` (ARM64 simulator parity across goldens + 281 stdlib kernels)
  - `k0c build-stdlib` (rebuild `libs/k0_stdlib.k0lib` + `specs/k0_stdlib_index.md`)

## `K0-Dense` Language Essentials (`v3.5.0`)

`K0-Dense` uses prefix Polish notation (`+ a b`, `* a b`, `> a #16`, `} idx val`, `{ idx`, `let x = expr; body`).

- **Compile-time constants & struct layouts (zero runtime cost):**
  ```k0
  const HEADER_BYTES = 0x10
  const BUF_WORDS = HEADER_BYTES * 2
  struct Token { kind, offset, len }   // defines Token_SIZE=3, Token_kind=0, Token_offset=1, Token_len=2
  buf scratch[BUF_WORDS]               // allocates arena words; `scratch` expands to its base word index
  ```
- **Hygienic local helpers (compile-time inlined, no call overhead):**
  ```k0
  fn byte_off(word_base, idx) = + * word_base #8 idx
  fn rpc_stdout(word_base, len) = | | * #19 #281474976710656 * & len #65535 #65536 & word_base #65535
  ```
- **Native byte-level arena access (8 MB arena, little-endian, aliases 64-bit `{`/`}`):**
  - `load8 <byte_idx>` (wire op `B`): zero-extended `u8` read (`0..=255`).
  - `store8 <byte_idx> <val>` (wire op `S`): writes `val & 0xFF` to byte offset `byte_idx`.
- **Unified OS I/O RPC (`!10 <req>` send request, `~11` read response):**
  - `tool_id = 10` (File Write): `(10 << 48) | (len << 32) | (buf_word << 16) | path_word`
  - `tool_id = 11` (File Read): `(11 << 48) | (max_len << 32) | (buf_word << 16) | path_word`
  - `tool_id = 18` (CLI Args Read): `(18 << 48) | (max_len << 16) | buf_word`
  - `tool_id = 19` (Stdout Write): `(19 << 48) | (len << 16) | buf_word`
  - Response word (`~11`): `status = resp >> 56` (`0` = OK, `1` = IO err, `3` = Permission denied), `bytes = resp & 0xFF_FFFF_FFFF`.

## Design Invariants

1. **Zero External Dependencies:** `compiler/k0c` uses Rust `std` only; Lean 4 proofs (`proofs/`) use zero Mathlib and zero `sorry`.
2. **Effect Hierarchy:** `Pure` (0) forbids memory/arena/IO; `State` (1) allows `@mem` and `arena`/`load8`/`store8`; `Agent` (2) adds `!ch`/`~ch` RPC I/O.
3. **Bounded Loops Only:** `^ count init body` and `W max_steps init body` guarantee termination and deterministic fuel accounting.
4. **Cross-Backend Parity:** Any new IR op must be lowered identically in `vm.rs`, `jit_x64_ssa.rs`, `jit_x64.rs`, `jit_arm64.rs`, `arm64_sim.rs`, and `wire.rs`.
