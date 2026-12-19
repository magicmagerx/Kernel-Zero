# Kern0 (`K0 v3.5.0`) — `K0-Dense`, `K0-UI` TrueColor & Terminal CLI Manual

**Target:** Maximum LLM token density compiling straight to x86-64 silicon via `k0c`.

**Formal verification scope:** The 17 Lean 4 theorems mechanize the formal IR semantics, rewrite rules, and register-allocation non-interference model. They are not CompCert-style verified extraction of the Rust binary. Before x86-64 code emission, `regalloc::verify_allocation` performs compile-time translation validation of the Rust allocator against the `hnoninterf` precondition.

## 1. Types, 3-Tier Effects & `K0-Dense` Shorthand
- **Effects:** `0`=`pure`, `1`=`state` (256-word L1 scratchpad), `2`=`agent` (external I/O).
- **Types:** `N`=`u64`, `→<Ty><Eff><Ty>` (or `-><Ty><Eff><Ty>`). **Lambda:** `\` (or `λ`)`<Ty><Eff><body>`.
- **Vars:** `a`=`@0`, `b`=`@1`, `c`=`@2`, `d`=`@3`, or `@i`. **Spaces are optional** after single-char ops!

## 2. Core Ops & Verified Super-Ops (`C`, `G`, `A`, `K`)
| Op | Meaning | Effect |
| :--- | :--- | :--- |
| `#n` / `a..d` / `@i` | `u64` literal / De Bruijn var `0..3` / var `i` | `0` |
| `+` `-` `*` `/` `:` `=` `&` `\|` `>` | Add / Sat-sub / Mul / Total Div (`x/0=0`) / Total Mod (`x:0=0`) / Eq (`1`/`0`) / AND / OR / Shr (`≥64→0`) | `max` |
| `? c t f` / `$ f a` / `^ n i b` | Branch `c==0` / Apply / Bounded loop `n` times (`a=acc`) | `max` |
| `[ idx` / `] idx val` | Load / Store `mem[idx & 255]` | `max(...,1)` |
| `!ch e` / `~ch` | Emit `e` on `ch` (returns `e`) / Recv `u64` from `ch` | `2` |
| `C x lo hi` | **Clamp:** `min(max(x, lo), hi)` | `max` |
| `G x th hi lo` | **ThreshGate:** `lo` if `x ≤ th` else `hi` | `max` |
| `A slot delta` | **Accum:** `mem[slot] += delta` | `max(...,1)` |
| `K n wb xb` | **DotLoop:** `∑_{i=0}^{n-1} mem[wb+i]*mem[xb+i]` | `max(...,1)` |
| `{ idx` / `} idx val` | **8 MB Arena Load/Store:** `arena[idx & 0xFFFFF]` (`1M × u64`) | `max(...,1)` |
| `M n wb xb` | **ArenaDot (AVX2):** `∑_{i=0}^{n-1} arena[wb+i]*arena[xb+i]` | `max(...,1)` |
| `W n init body` | **WhileBounded:** bounded `n`-step loop; exits immediately if `(acc >> 63) == 0` | `max` |
| `%<4..16 hex>` | Inline verified kernel from loaded `.k0lib` pack | inherited |

## 3. Canonical `K0-Dense` Idioms
- **Clamp `[0,255]`:** `\N0Ca#0#255` | **8-elem dot:** `\N1K#8#0#16`
- **Alert monitor:** `$\N2Ga#8!4A#0#1!4#0~3` | **4-agent lib pipe:** `%h0 || %h1 || %h2 || %h3`
- **Multi-agent DAG (`daemon` / `rt.load_dag`):** `<n0> ;; <n1> ;; ...` (topological `!ch`/`~ch` bus with 1-cycle branch skip)
- **Native 60 FPS Win32 UI (`libs/ui_draw.k0lib` + `libs/k0_ui_kit.k0lib`):** `~21` input word, `!20` draw commands (`CLEAR`, `RECT`, `BAR`, `NUM`) & widgets (`@ui_card`, `@ui_button`, `@ui_gauge`, `@ui_slider`, `@ui_sparkline8`) via `k0 run --ui <file.k0>`
- **Layer-2 Frameworks & `@name` Aliases:** Import packs via `use libs/k0_torch.k0lib` and call kernels directly by name (`@mlp_2layer4`, `@sgd_step4`, `@ui_button`)
- **8 MB Arena & Early-Exit Scale Kernels (`libs/k0_nn_large.k0lib` + `libs/k0_search.k0lib`):** Host commands `ARENA_SET <idx> <val>`, `ARENA_GET <idx>`, `ARENA_ZERO` (`rt.arena_set/get/zero`) + 16×16 neural training (`@arena_train_epochs16`), 65K binary search (`@arena_bsearch`), 65K hash table (`@arena_hash_put`/`get`), and 64×64 grid BFS (`@arena_bfs_grid64`).
- **Lock-Free Multi-Core Silicon Pool (`v2.1`):** `CPU_CORES` / `PAR_RUN <id> <threads> <total_calls> <arg>` (`rt.cpu_cores()`, `rt.par_run(...)`, `k0 bench-par <file.k0> --threads <N> --iters <K>`) executes `Pure`/`State` kernels across all CPU cores with isolated L1 scratchpads and arena clones (`Agent` I/O kernels rejected with `ERR par_requires_no_io`).
- **`K0-UI v2` HD Graphics & Pro Widgets (`v2.2`, `--hd` 1280×720):** 64-slot TrueColor palette (`SET_PAL`), `RRECT`, `BORDER`, `CIRCLE`, `LINE`, `GRAD_V`, and `TEXT_ARENA` (95-glyph ASCII font) via `libs/k0_gfx2d.k0lib` & `libs/k0_ui_pro.k0lib` (`@ui_click_edge` bit 62, `@ui_pro_card`, `@ui_pro_button`, `@ui_pro_toggle`, `@ui_pro_badge`, `@ui_pro_tabs`).
- **Capability-Gated Real External Calling (`v2.2`):** Opt-in `--allow-fs`, `--allow-net`, `--allow-clip` flags (`status=3` denied by default) for `libs/k0_io_ext.k0lib` (`@ext_file_write`, `@ext_file_read`, `@ext_http_get`, `@ext_clip_get`, `@ext_clip_set`, `@ext_sys_time_ms`) + `libs/k0_strings.k0lib` (`@str_write_u64`, `@json_find_num`).
- **Surface Compiler Sugar (`v2.3`–`v3.2`):**
  - `buf verts[256]` — zero-cost compile-time arena bump allocator binding `verts` to its base offset and `verts_len` to `256` (fails with `K0006` on overflow `> 1,048,576` words or duplicate name).
  - `str_def NAME "TEXT";` (auto-placed in the same bump allocator) or legacy `str_def NAME @ <idx> = "TEXT";` + `@init_strings` + `NAME_IDX` / `NAME_LEN`.
  - Shorthand & selective imports: `use k0_color`, `use k0_color::{hsv, lerp}`, `use k0_color::{color_hsv_to_rgb as hsv}` alongside `use libs/k0_color.k0lib`.
  - Curated 1-token stdlib aliases (`@hsv`, `@lerp`, `@cube`, `@xform3d`, `@proj3d`, `@draw3d`, `@grid`, `@panel`, `@slider`, `@epoch`, `@sha256`, ...) — see `specs/k0_stdlib_index.md`.
  - `let var = expr; body` lexical bindings + bit-packing macros (`pack_box`, `pack_box_c`, `pack_xy_c`, `pack_rc`, `pack_xy_arena`, `pack_text_cfg`).
  - Native `winhttp.dll` HTTPS (TLS) on `@ext_http_get` (`tool_id=12`) and JSON `@ext_http_post` (`tool_id=16`) under `--allow-net` (`status=3` denied without `--allow-net`).
  - Win32 `WM_CHAR` single-frame key queue (bits `52..59` of `~21`), `--type-text "<STR>"` in `--ui-headless`, and `@ui_pro_textbox` in `libs/k0_ui_pro.k0lib`.
- **Constant-Time Crypto, Post-Quantum Lattice & Defensive Security (`v2.4`, 32 Packs / 203 Kernels):**
  - **Pack 30 (`libs/k0_crypto.k0lib`, 6 kernels):** `@ct_eq_arena`, `@rotr32`, `@sha256_block` (FIPS 180-4), `@sha256_msg`, `@hmac_sha256_short` (RFC 2104), `@chacha20_block` (RFC 8439).
  - **Pack 31 (`libs/k0_pqc_lattice.k0lib`, 5 kernels):** `@kyber_mod_q` ($q=3329$), `@poly_add_q16`, `@poly_sub_q16`, `@poly_mul_negacyclic16` ($\mathbb{Z}_{3329}[X]/(X^{16}+1)$), `@lwe_enc_dec_bit`.
  - **Pack 32 (`libs/k0_sec_defense.k0lib`, 6 kernels):** `@sec_path_safe`, `@sec_entropy_score`, `@sec_header_audit`, `@sec_sqli_scan`, `@sec_burst_guard`, `@sec_verify_mac_ct`.
- **Blue-Team Forensics, Secret Auditing & FIM (`v2.5`, 34 Packs / 215 Kernels):**
  - **Pack 33 (`libs/k0_forensics.k0lib`, 6 kernels):** `@ipv4_parse_hdr`, `@tcp_parse_flags`, `@pkt_anomaly_score`, `@log_http_status`, `@flow_hash64`, `@pcap_magic_check`.
  - **Pack 34 (`libs/k0_config_audit.k0lib`, 6 kernels):** `@audit_secret_prefix`, `@audit_high_entropy_run`, `@audit_file_sha256`, `@audit_fim_verify`, `@audit_url_allowlist`, `@audit_cfg_risk_score`.
  - **Flagship Blue-Team App:** `programs/sec_guard_ui.k0` (`k0 run --ui --hd programs\sec_guard_ui.k0`).
- **Audio/Wave-to-Frequency & Hierarchical 2D/3D Physics (`v2.6`, 37 Packs / 234 Kernels):**
  - **Pack 35 (`libs/k0_audio.k0lib`, 7 kernels):** `@audio_osc_wave`, `@audio_adsr_env`, `@audio_lpf_q8`, `@audio_gen_buf`, `@audio_dft16_bin`, `@audio_spec16_peak`, `@wave2d_dft4x4` + `--allow-audio` (`winmm.dll` `PlaySoundA`, `tool_id=17`).
  - **Pack 36 (`libs/k0_physics2d.k0lib`, 6 kernels):** `@phys2d_step_body`, `@phys2d_aabb_hit`, `@phys2d_dist_sq`, `@phys2d_circle_hit`, `@phys2d_elastic_1d`, `@phys2d_ray_aabb`.
  - **Pack 37 (`libs/k0_physics3d.k0lib`, 6 kernels):** `@phys3d_step_body`, `@phys3d_dot_dist_sq`, `@phys3d_sphere_hit`, `@phys3d_aabb_hit`, `@phys3d_cross_q8`, `@phys3d_project_2d`.
- **Lossless Compression, Embedded DB, Computer Vision & Exact Time (`v2.7`, 41 Packs / 257 Kernels):**
  - **Pack 38 (`libs/k0_compress.k0lib`, 5 kernels):** `@rle_compress_arena`, `@rle_decompress_arena`, `@lz_compress_arena`, `@lz_decompress_arena`, `@compress_verify_rt`.
  - **Pack 39 (`libs/k0_db.k0lib`, 6 kernels):** `@db_insert_row`, `@db_find_by_id`, `@db_filter_gt`, `@db_agg_col1`, `@db_sort_by_col1`, `@db_delete_by_id`.
  - **Pack 40 (`libs/k0_vision.k0lib`, 6 kernels):** `@cv_blur3x3`, `@cv_sobel_edge`, `@cv_threshold_bin`, `@cv_corner_score`, `@cv_blob_bbox`, `@cv_template_sad4`.
  - **Pack 41 (`libs/k0_datetime.k0lib`, 6 kernels):** `@dt_is_leap_year`, `@dt_day_of_week`, `@dt_from_epoch_s`, `@dt_tz_apply`, `@dt_deadline_rem_ms`, `@dt_format_iso8601`.
- **TrueColor, Custom 2D/3D Shapes & Next-Gen HUD (`v2.8`, 45 Packs / 281 Kernels):**
  - **`K0-UI v2.8` (`--ui --hd` 1280×720):** Backwards-compatible `resolve_color(c)` (`0..63` palette or `0x01000000 | 0x00RRGGBB` 24-bit TrueColor), native `TRI` (`op=11`), `GRAD_H` (`op=12`), and arena-dispatched `ARENA_DRAW` (`op=13`).
  - **Pack 42 (`libs/k0_color.k0lib`, 6 kernels):** `@color_pack_rgb`, `@color_hsv_to_rgb`, `@color_lerp`, `@color_spectrum_ramp`, `@color_shade`, `@color_gradient_arena`.
  - **Pack 43 (`libs/k0_shapes2d.k0lib`, 6 kernels):** `@shape2d_make_regular`, `@shape2d_make_star`, `@shape2d_transform`, `@shape2d_point_in_poly`, `@shape2d_draw_outline`, `@shape2d_draw_filled`.
  - **Pack 44 (`libs/k0_shapes3d.k0lib`, 6 kernels):** `@shape3d_make_cube`, `@shape3d_make_pyramid`, `@shape3d_make_prism`, `@shape3d_transform`, `@shape3d_project_mesh`, `@shape3d_draw_mesh`.
  - **Pack 45 (`libs/k0_hud.k0lib`, 6 kernels):** `@hud_layout_grid`, `@hud_progress_bar`, `@hud_slider`, `@hud_spectrum_bars`, `@hud_radial_gauge`, `@hud_panel_grad`.
  - **Flagship Visual Demo:** `programs/visual_studio_3d.k0` (`k0 run --ui --hd programs/visual_studio_3d.k0`).

## 4. Terminal CLI Reference (`k0` & `k0c`)

```bash
# 1. Build the compiler & standalone runtime (from repository root, zero external crates)
cargo build --release --manifest-path compiler/k0c/Cargo.toml

# 2. Rebuild all 45 stdlib .k0lib packs and regenerate specs/k0_stdlib_index.md
./compiler/k0c/target/release/k0c build-stdlib

# 3. Verify VM == x86-64 JIT goldens and x86-64 == ARM64 simulator parity (281/281)
./compiler/k0c/target/release/k0c test-golden
./compiler/k0c/target/release/k0c test-arm64

# 3a. On native ARM64 Linux only: execute ARM64 machine code and compare with the VM
./compiler/k0c/target/release/k0c test-arm64-native

# 3b. Native MCP server, structured diagnostics, auto-fix & agent onboarding
./compiler/k0c/target/release/k0 init .
./compiler/k0c/target/release/k0 mcp .
./compiler/k0c/target/release/k0 check --json programs/quant_risk.k0
./compiler/k0c/target/release/k0 check --fix programs/quant_risk.k0
./compiler/k0c/target/release/k0 explain K0002
./compiler/k0c/target/release/k0 patch programs/quant_risk.k0 --rev <hex16> --start 1 --end 1 --text "..."

# 4. Run standalone .k0 / .k0b programs on x86-64 silicon
./compiler/k0c/target/release/k0 run programs/quant_risk.k0
./compiler/k0c/target/release/k0 run --ui --hd programs/visual_studio_3d.k0
./compiler/k0c/target/release/k0 run --ui --hd --allow-audio programs/cyber_pong_3d_game.k0

# 5. Headless UI verification & PPM frame dump (CI-friendly)
./compiler/k0c/target/release/k0 run --ui --hd --ui-headless 60 --click-at 130,560 --ppm frame.ppm programs/visual_studio_3d.k0

# 6. Multi-core lock-free parallel silicon benchmark & standalone .exe emission
./compiler/k0c/target/release/k0 bench-par programs/quant_risk.k0 --threads 16 --iters 1000000
./compiler/k0c/target/release/k0 build programs/quant_risk.k0 -o quant_risk.exe
```
