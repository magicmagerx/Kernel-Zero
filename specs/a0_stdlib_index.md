# Agent-Zero (`A0 v2.8`) — StdLib Index (45 Packs, 281 Verified Kernels)

> Import any pack in `.a0` with `use libs/<pack>.a0lib` and call kernels via `@kernel_name` (or `%hash8` in `a0c daemon` / `sdk/a0.py`).  
> Rebuild all packs anytime with `.\compiler\a0c\target\release\a0c.exe build-stdlib`.

| # | Pack | Kernels | Symbols |
|---:|---|---:|---|
| 1 | `libs/math.a0lib` | 7 | `abs_diff`, `min2`, `max2`, `clamp_u8`, `clamp_u16`, `popcount8`, `hash_mix64` |
| 2 | `libs/nn_quant.a0lib` | 6 | `relu_bias`, `quant_dot4`, `quant_dot8`, `quant_dot16`, `l1_norm8`, `argmax4` |
| 3 | `libs/dsp_state.a0lib` | 6 | `ema_shift2`, `ema_shift3`, `ring_push8`, `moving_avg4`, `hysteresis_gate`, `rate_limiter` |
| 4 | `libs/ai_control.a0lib` | 6 | `conf_gate`, `budget_guard`, `retry_backoff`, `reward_ema`, `priority_score`, `kv_slot_hash` |
| 5 | `libs/ai_protocol.a0lib` | 5 | `unpack_prio`, `unpack_agent_id`, `unpack_op`, `unpack_payload`, `pack_prio_payload` |
| 6 | `libs/agents.a0lib` | 6 | `calibrator`, `running_sum`, `delta_filter`, `alert_monitor`, `ema_filter_agent`, `framed_router` |
| 7 | `libs/ffi_bridge.a0lib` | 6 | `pack_rpc_req`, `unpack_rpc_status`, `unpack_rpc_val`, `rpc_call_sync`, `rpc_call_guarded`, `rpc_retry3` |
| 8 | `libs/transformer.a0lib` | 7 | `qk_score16`, `exp_approx_q8`, `rmsnorm_energy8`, `gelu_q8`, `residual_add8`, `attn_context4`, `token_embed_mix` |
| 9 | `libs/translator.a0lib` | 6 | `q16_to_q8`, `q8_to_q16`, `delta_encode`, `delta_decode`, `nibble_to_hex`, `frame_remap_prio` |
| 10 | `libs/math_adv.a0lib` | 7 | `isqrt32`, `ilog2`, `ipow`, `lerp_q8`, `l2_dist_sq8`, `fib_iter`, `checksum_mix` |
| 11 | `libs/data_ops.a0lib` | 7 | `vec_max8`, `vec_min8`, `vec_sum16`, `l1_dist8`, `argmax8`, `bloom_set`, `bloom_check` |
| 12 | `libs/rl_bandit.a0lib` | 6 | `q_update_q8`, `ucb_bonus`, `ucb_select4`, `epsilon_gate`, `td_target_q8`, `temp_scale_q8` |
| 13 | `libs/graph_search.a0lib` | 6 | `bitset_add`, `bitset_has`, `astar_f_score`, `bfs_step8`, `dag_ready_mask8`, `min_idx4` |
| 14 | `libs/crypto_sched.a0lib` | 7 | `xor64`, `fnv1a_step64`, `mac_tag32`, `rle_pack`, `rle_unpack_len`, `rr_next`, `edf_pick4` |
| 15 | `libs/sys_io.a0lib` | 6 | `host_ping`, `clock_us`, `kv_get`, `kv_put`, `log_metric`, `oracle_score` |
| 16 | `libs/stats_prob.a0lib` | 6 | `prng_step64`, `rand_range`, `minmax_track`, `hist_bin8`, `ema_mad_q8`, `zscore_alert` |
| 17 | `libs/fsm_rules.a0lib` | 6 | `circuit_breaker`, `debounce_k3`, `cooldown_gate`, `acl_check`, `fsm_step4`, `quorum_vote3` |
| 18 | `libs/matrix_linalg.a0lib` | 6 | `dot3`, `norm2_sq3`, `matvec4`, `fir4`, `kalman1d_q8`, `cos_num4` |
| 19 | `libs/cache_mem.a0lib` | 7 | `stack_push`, `stack_pop`, `queue_enq`, `queue_deq`, `kv8_put`, `kv8_get`, `median3` |
| 20 | `libs/parsing_bytes.a0lib` | 7 | `byte_get`, `pack_u16_pair`, `bswap32`, `bswap64`, `is_ascii_digit`, `is_ascii_alpha`, `ascii_to_lower` |
| 21 | `libs/ui_draw.a0lib` | 8 | `ui_clear`, `ui_rect`, `ui_bar`, `ui_num`, `ui_mx`, `ui_my`, `ui_btn`, `ui_tick` |
| 22 | `libs/a0_torch.a0lib` | 6 | `linear_relu4`, `linear_gelu4`, `mlp_2layer4`, `transformer_attn4`, `mse_loss4`, `sgd_step4` |
| 23 | `libs/a0_ui_kit.a0lib` | 7 | `ui_hit_rect`, `ui_clicked`, `ui_card`, `ui_button`, `ui_gauge`, `ui_slider`, `ui_sparkline8` |
| 24 | `libs/a0_nn_large.a0lib` | 6 | `arena_dot64`, `arena_dense16`, `arena_relu16`, `arena_mse16`, `arena_sgd16`, `arena_train_epochs16` |
| 25 | `libs/a0_search.a0lib` | 6 | `arena_bsearch`, `arena_hash_put`, `arena_hash_get`, `arena_bfs_grid64`, `game_top_move`, `tt_eval_step` |
| 26 | `libs/a0_gfx2d.a0lib` | 7 | `gfx_set_pal`, `gfx_rrect`, `gfx_border`, `gfx_circle`, `gfx_line`, `gfx_grad_v`, `gfx_text` |
| 27 | `libs/a0_ui_pro.a0lib` | 7 | `ui_click_edge`, `ui_pro_card`, `ui_pro_button`, `ui_pro_toggle`, `ui_pro_badge`, `ui_pro_tabs`, `ui_pro_textbox` |
| 28 | `libs/a0_strings.a0lib` | 6 | `str_byte_at`, `str_set_byte`, `str_len_arena`, `str_write_u64`, `str_find_byte`, `json_find_num` |
| 29 | `libs/a0_io_ext.a0lib` | 7 | `ext_file_write`, `ext_file_read`, `ext_http_get`, `ext_clip_get`, `ext_clip_set`, `ext_sys_time_ms`, `ext_http_post` |
| 30 | `libs/a0_crypto.a0lib` | 6 | `ct_eq_arena`, `rotr32`, `sha256_block`, `sha256_msg`, `hmac_sha256_short`, `chacha20_block` |
| 31 | `libs/a0_pqc_lattice.a0lib` | 5 | `kyber_mod_q`, `poly_add_q16`, `poly_sub_q16`, `poly_mul_negacyclic16`, `lwe_enc_dec_bit` |
| 32 | `libs/a0_sec_defense.a0lib` | 6 | `sec_path_safe`, `sec_entropy_score`, `sec_header_audit`, `sec_sqli_scan`, `sec_burst_guard`, `sec_verify_mac_ct` |
| 33 | `libs/a0_forensics.a0lib` | 6 | `ipv4_parse_hdr`, `tcp_parse_flags`, `pkt_anomaly_score`, `log_http_status`, `flow_hash64`, `pcap_magic_check` |
| 34 | `libs/a0_config_audit.a0lib` | 6 | `audit_secret_prefix`, `audit_high_entropy_run`, `audit_file_sha256`, `audit_fim_verify`, `audit_url_allowlist`, `audit_cfg_risk_score` |
| 35 | `libs/a0_audio.a0lib` | 7 | `audio_osc_wave`, `audio_adsr_env`, `audio_lpf_q8`, `audio_gen_buf`, `audio_dft16_bin`, `audio_spec16_peak`, `wave2d_dft4x4` |
| 36 | `libs/a0_physics2d.a0lib` | 6 | `phys2d_step_body`, `phys2d_aabb_hit`, `phys2d_dist_sq`, `phys2d_circle_hit`, `phys2d_elastic_1d`, `phys2d_ray_aabb` |
| 37 | `libs/a0_physics3d.a0lib` | 6 | `phys3d_step_body`, `phys3d_dot_dist_sq`, `phys3d_sphere_hit`, `phys3d_aabb_hit`, `phys3d_cross_q8`, `phys3d_project_2d` |
| 38 | `libs/a0_compress.a0lib` | 5 | `rle_compress_arena`, `rle_decompress_arena`, `lz_compress_arena`, `lz_decompress_arena`, `compress_verify_rt` |
| 39 | `libs/a0_db.a0lib` | 6 | `db_insert_row`, `db_find_by_id`, `db_filter_gt`, `db_agg_col1`, `db_sort_by_col1`, `db_delete_by_id` |
| 40 | `libs/a0_vision.a0lib` | 6 | `cv_blur3x3`, `cv_sobel_edge`, `cv_threshold_bin`, `cv_corner_score`, `cv_blob_bbox`, `cv_template_sad4` |
| 41 | `libs/a0_datetime.a0lib` | 6 | `dt_is_leap_year`, `dt_day_of_week`, `dt_from_epoch_s`, `dt_tz_apply`, `dt_deadline_rem_ms`, `dt_format_iso8601` |
| 42 | `libs/a0_color.a0lib` | 6 | `color_pack_rgb`, `color_hsv_to_rgb`, `color_lerp`, `color_spectrum_ramp`, `color_shade`, `color_gradient_arena` |
| 43 | `libs/a0_shapes2d.a0lib` | 6 | `shape2d_make_regular`, `shape2d_make_star`, `shape2d_transform`, `shape2d_point_in_poly`, `shape2d_draw_outline`, `shape2d_draw_filled` |
| 44 | `libs/a0_shapes3d.a0lib` | 6 | `shape3d_make_cube`, `shape3d_make_pyramid`, `shape3d_make_prism`, `shape3d_transform`, `shape3d_project_mesh`, `shape3d_draw_mesh` |
| 45 | `libs/a0_hud.a0lib` | 6 | `hud_layout_grid`, `hud_progress_bar`, `hud_slider`, `hud_spectrum_bars`, `hud_radial_gauge`, `hud_panel_grad` |
