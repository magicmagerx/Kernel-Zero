use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use crate::ast::{Eff, Ty};
use crate::libpack::LibPack;
use crate::parser::parse_expr_with_lib;
use crate::typecheck::typecheck;
use crate::wire::{decode_a0b, encode_a0b};

struct KernelDef {
    name: &'static str,
    expected_eff: Eff,
    src: &'static str,
    semantics: &'static str,
}

struct PackDef {
    filename: &'static str,
    title: &'static str,
    description: &'static str,
    kernels: &'static [KernelDef],
}

const MATH_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "abs_diff",
        expected_eff: Eff::Pure,
        src: r"\N0\N0+-ba-ab",
        semantics: "Branchless |a - b| via (a - b) + (b - a)",
    },
    KernelDef {
        name: "min2",
        expected_eff: Eff::Pure,
        src: r"\N0\N0-b-ba",
        semantics: "Branchless min(a, b) via a - (a - b)",
    },
    KernelDef {
        name: "max2",
        expected_eff: Eff::Pure,
        src: r"\N0\N0+a-ba",
        semantics: "Branchless max(a, b) via b + (a - b)",
    },
    KernelDef {
        name: "clamp_u8",
        expected_eff: Eff::Pure,
        src: r"\N0Ca#0#255",
        semantics: "Clamp x to [0, 255]",
    },
    KernelDef {
        name: "clamp_u16",
        expected_eff: Eff::Pure,
        src: r"\N0Ca#0#65535",
        semantics: "Clamp x to [0, 65535]",
    },
    KernelDef {
        name: "popcount8",
        expected_eff: Eff::Pure,
        src: r"\N0+++++++&a#1&>a#1#1&>a#2#1&>a#3#1&>a#4#1&>a#5#1&>a#6#1&>a#7#1",
        semantics: "8-bit Hamming weight sum_{k=0..7} ((x >> k) & 1)",
    },
    KernelDef {
        name: "hash_mix64",
        expected_eff: Eff::Pure,
        src: r"\N0$\N0$\N0+a>a#31*+a>a#27#10723151780598845931*+a>a#30#13787848793156543929",
        semantics: "64-bit SplitMix-style avalanche mix (* and >>)",
    },
];

const NN_QUANT_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "relu_bias",
        expected_eff: Eff::Pure,
        src: r"\N0\N0-ba",
        semantics: "Saturating max(0, x - bias)",
    },
    KernelDef {
        name: "quant_dot4",
        expected_eff: Eff::State,
        src: r"\N1K#4#0#16",
        semantics: "4-dim dot product mem[0..4] . mem[16..20]",
    },
    KernelDef {
        name: "quant_dot8",
        expected_eff: Eff::State,
        src: r"\N1K#8#0#16",
        semantics: "8-dim dot product mem[0..8] . mem[16..24]",
    },
    KernelDef {
        name: "quant_dot16",
        expected_eff: Eff::State,
        src: r"\N1K#16#0#16",
        semantics: "16-dim dot product mem[0..16] . mem[16..32]",
    },
    KernelDef {
        name: "l1_norm8",
        expected_eff: Eff::State,
        src: r"\N1+++++++[#0[#1[#2[#3[#4[#5[#6[#7",
        semantics: "Sum of mem[0..8] (quantized L1 scale)",
    },
    KernelDef {
        name: "argmax4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1?-[#3[aa#3?-[#2[aa#2?-[#1[#0#0#1",
        semantics: "Index 0..3 of largest value in mem[0..4]",
    },
];

const DSP_STATE_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "ema_shift2",
        expected_eff: Eff::State,
        src: r"\N1]#0>+*[#0#3a#2",
        semantics: "mem[0] = (3 * mem[0] + x) >> 2, returns EMA",
    },
    KernelDef {
        name: "ema_shift3",
        expected_eff: Eff::State,
        src: r"\N1]#0>+*[#0#7a#3",
        semantics: "mem[0] = (7 * mem[0] + x) >> 3, returns EMA",
    },
    KernelDef {
        name: "ring_push8",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1b]#8+[#8#1]&[#8#7a",
        semantics: "mem[mem[8] & 7] = x; mem[8] += 1; returns x",
    },
    KernelDef {
        name: "moving_avg4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1>+++[#0[#1[#2[#3#2]#4+[#4#1]&[#4#3a",
        semantics: "Push x into mem[0..4] (ptr mem[4]), return sum >> 2",
    },
    KernelDef {
        name: "hysteresis_gate",
        expected_eff: Eff::State,
        src: r"\N1?-a#80?-a#40]#0#0[#0]#0#1",
        semantics: "Schmitt trigger in mem[0]: ON if x>80, OFF if x<=40, else hold",
    },
    KernelDef {
        name: "rate_limiter",
        expected_eff: Eff::State,
        src: r"\N1?[#0#0$\N1#1]#0-[#0#1",
        semantics: "Token bucket in mem[0]: 0 if empty, else dec and 1",
    },
];

const AI_CONTROL_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "conf_gate",
        expected_eff: Eff::Pure,
        src: r"\N0Ga#75#1#0",
        semantics: "Confidence gate: 1 (commit) if conf > 75, else 0",
    },
    KernelDef {
        name: "budget_guard",
        expected_eff: Eff::State,
        src: r"\N1?-a[#0$\N1#1]#0-[#0a#0",
        semantics: "If mem[0] < cost return 0, else mem[0] -= cost and return 1",
    },
    KernelDef {
        name: "retry_backoff",
        expected_eff: Eff::Pure,
        src: r"\N0C*a#2#1#1024",
        semantics: "Exponential backoff clamp(x * 2, 1, 1024)",
    },
    KernelDef {
        name: "reward_ema",
        expected_eff: Eff::State,
        src: r"\N1]#0>+a*[#0#7#3",
        semantics: "Bandit reward EMA mem[0] = (r + 7 * mem[0]) >> 3",
    },
    KernelDef {
        name: "priority_score",
        expected_eff: Eff::Pure,
        src: r"\N0\N0+*b#3>a#1",
        semantics: "Priority score (a * 3) + (b >> 1)",
    },
    KernelDef {
        name: "kv_slot_hash",
        expected_eff: Eff::Pure,
        src: r"\N0&*a#2654435761#255",
        semantics: "Map 64-bit key to L1 slot 0..255: (k * 2654435761) & 255",
    },
];

const AI_PROTOCOL_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "unpack_payload40",
        expected_eff: Eff::Pure,
        src: r"\N0&a#1099511627775",
        semantics: "Extract bits 39..0 (x & 0xFFFFFFFFFF)",
    },
    KernelDef {
        name: "unpack_prio8",
        expected_eff: Eff::Pure,
        src: r"\N0&>a#40#255",
        semantics: "Extract bits 47..40 ((x >> 40) & 255)",
    },
    KernelDef {
        name: "unpack_sender8",
        expected_eff: Eff::Pure,
        src: r"\N0&>a#48#255",
        semantics: "Extract bits 55..48 ((x >> 48) & 255)",
    },
    KernelDef {
        name: "unpack_type8",
        expected_eff: Eff::Pure,
        src: r"\N0&>a#56#255",
        semantics: "Extract bits 63..56 ((x >> 56) & 255)",
    },
    KernelDef {
        name: "pack_prio_payload",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|*&b#255#1099511627776&a#1099511627775",
        semantics: "Pack ((prio & 255) << 40) | (payload & 0xFFFFFFFFFF)",
    },
];

const AGENTS_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "calibrator",
        expected_eff: Eff::Agent,
        src: r"$\N2!1+a#5~0",
        semantics: "~0 -> +5 -> !1",
    },
    KernelDef {
        name: "running_sum",
        expected_eff: Eff::Agent,
        src: r"$\N2!2A#0a~1",
        semantics: "~1 -> mem[0] += val -> !2",
    },
    KernelDef {
        name: "delta_filter",
        expected_eff: Eff::Agent,
        src: r"$\N2!3$\N1$\N1b]#0b-a[#0~2",
        semantics: "~2 -> val - prev (store prev in mem[0]) -> !3",
    },
    KernelDef {
        name: "alert_monitor",
        expected_eff: Eff::Agent,
        src: r"$\N2Ga#8!4A#0#1!4#0~3",
        semantics: "~3 -> if val > 8 then mem[0]+=1; !4 mem[0] else !4 0",
    },
    KernelDef {
        name: "ema_filter_agent",
        expected_eff: Eff::Agent,
        src: r"$\N2!1]#0>+*[#0#3a#2~0",
        semantics: "~0 -> mem[0]=(3*mem[0]+x)>>2 -> !1",
    },
    KernelDef {
        name: "framed_router",
        expected_eff: Eff::Agent,
        src: r"$\N2?-&>a#40#255#5!1a!2a~0",
        semantics: "~0 -> prio=(frame>>40)&255; !2 frame if prio>5 else !1 frame",
    },
];

const FFI_BRIDGE_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "pack_rpc_req",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|*&b#65535#281474976710656&a#1099511627775",
        semantics: "Pack ((tool_id & 65535) << 48) | (arg & 0xFFFFFFFFFF)",
    },
    KernelDef {
        name: "unpack_rpc_status",
        expected_eff: Eff::Pure,
        src: r"\N0&#255>a#56",
        semantics: "Extract 8-bit RPC status (resp >> 56) & 255",
    },
    KernelDef {
        name: "unpack_rpc_res40",
        expected_eff: Eff::Pure,
        src: r"\N0&#1099511627775a",
        semantics: "Extract 40-bit RPC result (resp & 0xFFFFFFFFFF)",
    },
    KernelDef {
        name: "rpc_call_sync",
        expected_eff: Eff::Agent,
        src: r"$\N2$\N2!12&a#1099511627775~11!10~0",
        semantics: "~0 -> !10 req -> ~11 resp -> !12 res40",
    },
    KernelDef {
        name: "rpc_call_guarded",
        expected_eff: Eff::Agent,
        src: r"?[#0!12#0$\N2$\N2$\N2$\N2!12&a#1099511627775~11!10b]#0-[#0#1~0",
        semantics: "If mem[0]==0 emit !12 0 else dec mem[0], !10 ~0, ~11, !12 res40",
    },
    KernelDef {
        name: "rpc_call_retry3",
        expected_eff: Eff::Agent,
        src: r"$\N2$\N2^#3#0?[#0a$\N2$\N2$\N2&b#1099511627775]#0&>a#56#255~11!10c]#0#1~0",
        semantics: "Bounded 3-retry RPC (!10/~11) until status==0; mem[0]=status",
    },
];

const TRANSFORMER_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "qk_score16",
        expected_eff: Eff::State,
        src: r"\N1>K#16#0#16#2",
        semantics: "Scaled attention (K #16 #0 #16) >> 2 (AVX2 SIMD)",
    },
    KernelDef {
        name: "exp_approx_q8",
        expected_eff: Eff::Pure,
        src: r"\N0C++#256a>*aa#9#256#65535",
        semantics: "Q8 exp(x) approx clamp(256 + x + ((x*x)>>9), 256, 65535)",
    },
    KernelDef {
        name: "rmsnorm_energy8",
        expected_eff: Eff::State,
        src: r"\N1>+++++++*[#0[#0*[#1[#1*[#2[#2*[#3[#3*[#4[#4*[#5[#5*[#6[#6*[#7[#7#3",
        semantics: "Mean-square energy (sum_{i=0..7} mem[i]^2) >> 3",
    },
    KernelDef {
        name: "gelu_q8",
        expected_eff: Eff::Pure,
        src: r"\N0>*aCa#0#256#8",
        semantics: "Q8 gated activation (x * clamp(x, 0, 256)) >> 8",
    },
    KernelDef {
        name: "residual_add8",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1]#0+[#0[#16]#1+[#1[#17]#2+[#2[#18]#3+[#3[#19]#4+[#4[#20]#5+[#5[#21]#6+[#6[#22]#7+[#7[#23",
        semantics: "In-place mem[0..8] += mem[16..24], returns mem[0]",
    },
    KernelDef {
        name: "token_embed_idx",
        expected_eff: Eff::Pure,
        src: r"\N0\N0+*&b#31#8&a#7",
        semantics: "Scratchpad offset ((tok & 31) * 8) + (dim & 7)",
    },
    KernelDef {
        name: "attn_context4",
        expected_eff: Eff::State,
        src: r"\N1>K#4#0#16#8",
        semantics: "Weighted 4-token attention sum (K #4 #0 #16) >> 8",
    },
];

const TRANSLATOR_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "q16_to_q8",
        expected_eff: Eff::Pure,
        src: r"\N0C>a#8#0#255",
        semantics: "Down-quantize Q16 -> Q8: clamp(x >> 8, 0, 255)",
    },
    KernelDef {
        name: "q8_to_q16",
        expected_eff: Eff::Pure,
        src: r"\N0*&a#255#256",
        semantics: "Up-quantize Q8 -> Q16: (x & 255) * 256",
    },
    KernelDef {
        name: "delta_encode",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1b]#0b-a[#0",
        semantics: "Saturating forward delta x - mem[0]; mem[0] = x",
    },
    KernelDef {
        name: "delta_decode",
        expected_eff: Eff::State,
        src: r"\N1]#0+[#0a",
        semantics: "Stream reconstruct mem[0] += delta",
    },
    KernelDef {
        name: "nibble_to_hex",
        expected_eff: Eff::Pure,
        src: r"\N0$\N0?-a#9+a#48+a#87&a#15",
        semantics: "Translate 0..15 -> ASCII '0'..'9' / 'a'..'f'",
    },
    KernelDef {
        name: "frame_remap_prio",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|&b#18446463698244468735*&a#255#1099511627776",
        semantics: "Replace bits 47..40 of 64-bit frame with new_prio",
    },
];

const MATH_ADV_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "isqrt32",
        expected_eff: Eff::Pure,
        src: r"\N0&^#16#2147483648$\N0+?-*aaca&b#65535*>b#17#65536+&a#65535>a#16#65535",
        semantics: "Exact floor(sqrt(n)) for n < 2^32 via 16-step binary search",
    },
    KernelDef {
        name: "ilog2",
        expected_eff: Eff::Pure,
        src: r"\N0&^#6#8192$\N0+?>ca&b#255a*>b#9#256+&a#255>a#8#255",
        semantics: "Exact floor(log2(n)) (0 for n<=1) via 6-step binary search",
    },
    KernelDef {
        name: "ipow",
        expected_eff: Eff::Pure,
        src: r"\N0\N0^a#1*ac",
        semantics: "Integer power base^exp via bounded loop",
    },
    KernelDef {
        name: "lerp_q8",
        expected_eff: Eff::Pure,
        src: r"\N0\N0\N0>+*c-#256a*ba#8",
        semantics: "Fixed-point lerp (a*(256-t) + b*t) >> 8",
    },
    KernelDef {
        name: "l2_dist_sq8",
        expected_eff: Eff::State,
        src: r"\N1+++++++$\N1*aa+-[#0[#16-[#16[#0$\N1*aa+-[#1[#17-[#17[#1$\N1*aa+-[#2[#18-[#18[#2$\N1*aa+-[#3[#19-[#19[#3$\N1*aa+-[#4[#20-[#20[#4$\N1*aa+-[#5[#21-[#21[#5$\N1*aa+-[#6[#22-[#22[#6$\N1*aa+-[#7[#23-[#23[#7",
        semantics: "Squared L2 distance sum_{i=0..7} |mem[i] - mem[16+i]|^2",
    },
    KernelDef {
        name: "fib_iter",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1^c#0$\N1$\N1$\N1[#0]#1b]#0[#1+[#0[#1]#1#1]#0#0",
        semantics: "Iterative Fibonacci F(n) using mem[0..1]",
    },
    KernelDef {
        name: "checksum_mix",
        expected_eff: Eff::Pure,
        src: r"\N0\N0&+*b#131a#4294967295",
        semantics: "Rolling checksum ((acc * 131) + byte) & 0xFFFFFFFF",
    },
];

const DATA_OPS_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "vec_max8",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1+[#7-a[#7+[#6-a[#6+[#5-a[#5+[#4-a[#4+[#3-a[#3+[#2-a[#2+[#1-a[#1[#0",
        semantics: "Maximum value across mem[0..8]",
    },
    KernelDef {
        name: "vec_min8",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1-a-a[#7-a-a[#6-a-a[#5-a-a[#4-a-a[#3-a-a[#2-a-a[#1[#0",
        semantics: "Minimum value across mem[0..8]",
    },
    KernelDef {
        name: "vec_sum16",
        expected_eff: Eff::State,
        src: r"\N1+++++++++++++++[#0[#1[#2[#3[#4[#5[#6[#7[#8[#9[#10[#11[#12[#13[#14[#15",
        semantics: "Sum of mem[0..16]",
    },
    KernelDef {
        name: "l1_dist8",
        expected_eff: Eff::State,
        src: r"\N1++++++++-[#0[#16-[#16[#0+-[#1[#17-[#17[#1+-[#2[#18-[#18[#2+-[#3[#19-[#19[#3+-[#4[#20-[#20[#4+-[#5[#21-[#21[#5+-[#6[#22-[#22[#6+-[#7[#23-[#23[#7",
        semantics: "Manhattan L1 distance sum_{i=0..7} |mem[i] - mem[16+i]|",
    },
    KernelDef {
        name: "argmax8",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1?-[#7[aa#7?-[#6[aa#6?-[#5[aa#5?-[#4[aa#4?-[#3[aa#3?-[#2[aa#2?-[#1[#0#0#1",
        semantics: "Index 0..7 of largest element in mem[0..8]",
    },
    KernelDef {
        name: "bloom_set",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1#1]>b#6|[>b#6a^&a#63#1*a#2&*a#2654435761#255",
        semantics: "Set bit (key*2654435761)&255 in 256-bit L1 Bloom filter mem[0..4]",
    },
    KernelDef {
        name: "bloom_check",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1?&[>b#6a#0#1^&a#63#1*a#2&*a#2654435761#255",
        semantics: "Check bit (key*2654435761)&255 in 256-bit L1 Bloom filter mem[0..4]",
    },
];

const RL_BANDIT_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "q_update_q8",
        expected_eff: Eff::State,
        src: r"\N1$\N1]a>+*[a#7&b#4294967295#3&>a#32#255",
        semantics: "Q-value EMA update at slot=(arg>>32)&255 with target=arg&0xFFFFFFFF",
    },
    KernelDef {
        name: "ucb_bonus",
        expected_eff: Eff::Pure,
        src: r"\N0C-#256*a#8#0#256",
        semantics: "Integer UCB exploration bonus clamp(256 - count*8, 0, 256)",
    },
    KernelDef {
        name: "ucb_select4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1?-+[#3-#256*[#7#8+[a-#256*[+a#4#8a#3?-+[#2-#256*[#6#8+[a-#256*[+a#4#8a#2?-+[#1-#256*[#5#8+[#0-#256*[#4#8#0#1",
        semantics: "Pick arm 0..3 maximizing mem[i] + ucb_bonus(mem[4+i])",
    },
    KernelDef {
        name: "epsilon_gate",
        expected_eff: Eff::Pure,
        src: r"\N0\N0?-+&>*b#2654435761#24#255#1a#1#0",
        semantics: "PRNG explore gate: 1 if ((seed*2654435761)>>24)&255 < eps else 0",
    },
    KernelDef {
        name: "td_target_q8",
        expected_eff: Eff::Pure,
        src: r"\N0\N0+b>*a#230#8",
        semantics: "Discounted TD target reward + ((max_next_q * 230) >> 8)",
    },
    KernelDef {
        name: "temp_scale_q8",
        expected_eff: Eff::Pure,
        src: r"\N0\N0C>*ba#8#0#1024",
        semantics: "Temperature-scaled Q8 logit clamp((logit * inv_temp) >> 8, 0, 1024)",
    },
];

const GRAPH_SEARCH_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "bitset_add",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|b^&a#63#1*a#2",
        semantics: "Add node n (0..63) to 64-node bitmask: mask | (1 << (n & 63))",
    },
    KernelDef {
        name: "bitset_has",
        expected_eff: Eff::Pure,
        src: r"\N0\N0&>b&a#63#1",
        semantics: "Membership test (mask >> (n & 63)) & 1",
    },
    KernelDef {
        name: "astar_f_score",
        expected_eff: Eff::Pure,
        src: r"\N0\N0C+ba#0#65535",
        semantics: "A* priority score clamp(g + h, 0, 65535)",
    },
    KernelDef {
        name: "bfs_step8",
        expected_eff: Eff::State,
        src: r"\N1|||||||?&a#1#0[#0?&a#2#0[#1?&a#4#0[#2?&a#8#0[#3?&a#16#0[#4?&a#32#0[#5?&a#64#0[#6?&a#128#0[#7",
        semantics: "1-step frontier expansion OR of mem[i] for bits i in frontier",
    },
    KernelDef {
        name: "dag_ready_mask8",
        expected_eff: Eff::State,
        src: r"\N1|||||||?&a#1?=[#0&[#0a#0#1#0?&a#2?=[#1&[#1a#0#2#0?&a#4?=[#2&[#2a#0#4#0?&a#8?=[#3&[#3a#0#8#0?&a#16?=[#4&[#4a#0#16#0?&a#32?=[#5&[#5a#0#32#0?&a#64?=[#6&[#6a#0#64#0?&a#128?=[#7&[#7a#0#128#0",
        semantics: "8-bit mask of uncompleted tasks i with (mem[i] & completed) == mem[i]",
    },
    KernelDef {
        name: "min_idx4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1?-[a[#3a#3?-[a[#2a#2?-[#0[#1#0#1",
        semantics: "Index 0..3 of minimum value in mem[0..4]",
    },
];

const CRYPTO_SCHED_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "xor64",
        expected_eff: Eff::Pure,
        src: r"\N0\N0-|ba&ba",
        semantics: "Exact 64-bit bitwise XOR via (a | b) - (a & b)",
    },
    KernelDef {
        name: "fnv1a_step64",
        expected_eff: Eff::Pure,
        src: r"\N0\N0*-|ba&ba#1099511628211",
        semantics: "Single-step FNV-1a 64-bit hash xor64(h, byte) * 1099511628211",
    },
    KernelDef {
        name: "mac_tag32",
        expected_eff: Eff::Pure,
        src: r"\N0\N0&>*-|ba&ba#2654435761#16#4294967295",
        semantics: "Keyed 32-bit MAC tag ((xor64(msg,key)*2654435761)>>16)&0xFFFFFFFF",
    },
    KernelDef {
        name: "rle_pack",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|*&b#65535#281474976710656&a#281474976710655",
        semantics: "Pack ((run_len & 65535) << 48) | (val & 0xFFFFFFFFFFFF)",
    },
    KernelDef {
        name: "rle_unpack_len",
        expected_eff: Eff::Pure,
        src: r"\N0&>a#48#65535",
        semantics: "Extract 16-bit RLE run length (w >> 48) & 65535",
    },
    KernelDef {
        name: "rr_next",
        expected_eff: Eff::State,
        src: r"\N1?a#0$\N1$\N1b]#0?-b+a#1#0+a#1[#0",
        semantics: "Round-robin scheduler cycling mem[0] through 0..n-1",
    },
    KernelDef {
        name: "edf_pick4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1?-[a[#3a#3?-[a[#2a#2?-+#0[#0[#1#0#1",
        semantics: "Earliest-Deadline-First index 0..3 of min deadline in mem[0..4]",
    },
];

const SYS_IO_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "host_ping",
        expected_eff: Eff::Agent,
        src: r"$\N2$\N2!12?&>a#56#255#1#0~11!10#0",
        semantics: "!10 tool_id=0 -> ~11 -> !12 (1 if status==0 else 0)",
    },
    KernelDef {
        name: "host_clock_us",
        expected_eff: Eff::Agent,
        src: r"$\N2$\N2!12&a#1099511627775~11!10#281474976710656",
        semantics: "!10 tool_id=1 (clock) -> ~11 -> !12 timestamp40",
    },
    KernelDef {
        name: "host_kv_get",
        expected_eff: Eff::Agent,
        src: r"$\N2$\N2!12&a#1099511627775~11!10|#562949953421312&~0#1099511627775",
        semantics: "~0 key -> !10 tool_id=2,op=0 -> ~11 -> !12 val40",
    },
    KernelDef {
        name: "host_kv_put",
        expected_eff: Eff::Agent,
        src: r"$\N2$\N2!12&>a#56#255~11!10|#564049465049088&~0#1099511627775",
        semantics: "~0 (key16|val24) -> !10 tool_id=2,op=1 -> ~11 -> !12 status",
    },
    KernelDef {
        name: "host_log_metric",
        expected_eff: Eff::Agent,
        src: r"$\N2$\N2!12&a#1099511627775~11!10|#844424930131968&~0#1099511627775",
        semantics: "~0 metric -> !10 tool_id=3 (logger) -> ~11 -> !12 logged_val",
    },
    KernelDef {
        name: "host_oracle_score",
        expected_eff: Eff::Agent,
        src: r"$\N2$\N2!12&a#1099511627775~11!10|#1125899906842624&~0#1099511627775",
        semantics: "~0 feature_id -> !10 tool_id=4 (oracle) -> ~11 -> !12 score",
    },
];

const STATS_PROB_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "prng_step64",
        expected_eff: Eff::Pure,
        src: r"\N0$\N0-|a>a#17&a>a#17+*a#6364136223846793005#1442695040888963407",
        semantics: "64-bit LCG + xor64(x, x >> 17) PRNG step",
    },
    KernelDef {
        name: "rand_range",
        expected_eff: Eff::Pure,
        src: r"\N0\N0>*&>*b#2654435761#16#65535a#16",
        semantics: "Bounded uniform random in [0, bound) for bound <= 65535",
    },
    KernelDef {
        name: "minmax_track",
        expected_eff: Eff::State,
        src: r"\N1?[#2$\N1$\N1$\N1#0]#2#1]#1b]#0a$\N1$\N1$\N1-[#1[#0]#2+[#2#1]#1+b-[#1b]#0-[#0-[#0a",
        semantics: "Track min(mem[0]), max(mem[1]), count(mem[2]); return max - min",
    },
    KernelDef {
        name: "hist_bin8",
        expected_eff: Eff::State,
        src: r"\N1$\N1]a+[a#1&>a#5#7",
        semantics: "Increment 8-bin histogram mem[(x >> 5) & 7] += 1",
    },
    KernelDef {
        name: "ema_mad_q8",
        expected_eff: Eff::State,
        src: r"\N1$\N1]#1>+*[#1#3+-[#0b-b[#0#2]#0>+*[#0#3a#2",
        semantics: "Update EMA mean mem[0] and EMA MAD mem[1], return MAD",
    },
    KernelDef {
        name: "zscore_alert",
        expected_eff: Eff::State,
        src: r"\N1?- +-[#0a-a[#0 *[#1#3 #0 #1",
        semantics: "1 if |x - mem[0]| > mem[1] * 3 else 0",
    },
];

const FSM_RULES_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "circuit_breaker",
        expected_eff: Eff::State,
        src: r"\N1?a?=[#0#1$\N1$\N1#0]#1#0]#0#0#1?-a#1?[#0$\N1?-#3a]#0#1#0]#1+[#1#1]#0#1?=[#0#1[#0]#0#2",
        semantics: "3-state circuit breaker (CLOSED=0, OPEN=1, HALF_OPEN=2)",
    },
    KernelDef {
        name: "debounce_k3",
        expected_eff: Eff::State,
        src: r"\N1$\N1?=[#0a$\N1?-#3a$\N1$\N1[#0]#1#0]#0b$\N1[#0]#1a+[#1#1$\N1[#0]#1#0&a#1",
        semantics: "Anti-glitch 3-sample debounce filter on bit 0",
    },
    KernelDef {
        name: "cooldown_gate",
        expected_eff: Eff::State,
        src: r"\N1?[#0$\N1#1]#0a$\N1#0]#0-[#0#1",
        semantics: "Cooldown timer: fire (1) & arm mem[0]=arg if 0, else dec & 0",
    },
    KernelDef {
        name: "acl_check",
        expected_eff: Eff::Pure,
        src: r"\N0\N0=&baa",
        semantics: "64-bit capability check: 1 iff (user_caps & req_caps) == req_caps",
    },
    KernelDef {
        name: "fsm_step4",
        expected_eff: Eff::State,
        src: r"\N1]#0[++#16*&[#0#3#2&a#1",
        semantics: "Table-driven 4-state FSM via mem[16 + (mem[0]&3)*2 + (arg&1)]",
    },
    KernelDef {
        name: "quorum_vote3",
        expected_eff: Eff::Pure,
        src: r"\N0\N0\N0?-#2++cba#1#0",
        semantics: "3-agent majority vote: 1 iff v0 + v1 + v2 >= 2 else 0",
    },
];

const MATRIX_LINALG_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "dot3",
        expected_eff: Eff::State,
        src: r"\N1++*[#0[#16*[#1[#17*[#2[#18",
        semantics: "3D dot product mem[0..3] . mem[16..19]",
    },
    KernelDef {
        name: "norm2_sq3",
        expected_eff: Eff::State,
        src: r"\N1++*[#0[#0*[#1[#1*[#2[#2",
        semantics: "3D squared magnitude mem[0]^2 + mem[1]^2 + mem[2]^2",
    },
    KernelDef {
        name: "matvec4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1]#32K#4#0#16]#33K#4#4#16]#34K#4#8#16]#35K#4#12#16",
        semantics: "4x4 matrix (mem[0..16]) * vec (mem[16..20]) -> mem[32..36] (AVX2 K #4)",
    },
    KernelDef {
        name: "fir4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1>K#4#0#16#8]#16d]#17[#16]#18[#17]#19[#18",
        semantics: "4-tap Q8 FIR filter shifting x into mem[16..20]",
    },
    KernelDef {
        name: "kalman1d_q8",
        expected_eff: Eff::State,
        src: r"\N1]#0>+*[#0-#256[#1*a[#1#8",
        semantics: "1D Q8 Kalman update x_hat = (x_hat*(256-K) + z*K) >> 8",
    },
    KernelDef {
        name: "cos_num4",
        expected_eff: Eff::State,
        src: r"\N1+#0K#4#0#16",
        semantics: "4D quantized dot/cosine numerator K #4 #0 #16 (AVX2 SIMD)",
    },
];

const CACHE_MEM_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "stack_push",
        expected_eff: Eff::State,
        src: r"\N1?- +[#0#1 #64 $\N1$\N1[#0]#0+[#0#1]+[#0#1a [#0",
        semantics: "L1 stack push (mem[0]=sp, mem[1..65]), returns sp",
    },
    KernelDef {
        name: "stack_pop",
        expected_eff: Eff::State,
        src: r"\N1?[#0#0$\N1[+a#1]#0-[#0#1",
        semantics: "L1 stack pop, returns popped value or 0 if empty",
    },
    KernelDef {
        name: "queue_enq",
        expected_eff: Eff::State,
        src: r"\N1?- +[#2#1 #16 $\N1$\N1$\N1[#2]#2+[#2#1]#1+[#1#1]+#16&[#1#15a [#2",
        semantics: "16-slot L1 FIFO enqueue (head=mem[0], tail=mem[1], cnt=mem[2])",
    },
    KernelDef {
        name: "queue_deq",
        expected_eff: Eff::State,
        src: r"\N1?[#2#0$\N1$\N1$\N1c]#2-[#2#1]#0+[#0#1[+#16&[#0#15",
        semantics: "16-slot L1 FIFO dequeue, returns dequeued value or 0",
    },
    KernelDef {
        name: "kv8_put",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1]+#8&b#7&c#4294967295]&a#7a>a#32",
        semantics: "8-slot L1 KV put (k=arg>>32, v=arg&0xFFFFFFFF)",
    },
    KernelDef {
        name: "kv8_get",
        expected_eff: Eff::State,
        src: r"\N1?=[&a#7a#0[+#8&a#7",
        semantics: "8-slot L1 KV get, returns value if mem[k&7]==k else 0",
    },
    KernelDef {
        name: "median3",
        expected_eff: Eff::Pure,
        src: r"\N0\N0\N0$\N0$\N0$\N0+a-ca-a-ac+c-dc-c-cb",
        semantics: "Branchless 3-value median max(min(a,b), min(max(a,b), c))",
    },
];

const PARSING_BYTES_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "byte_get",
        expected_eff: Eff::Pure,
        src: r"\N0\N0&>b*&a#7#8#255",
        semantics: "Extract byte idx & 7: (word >> ((idx & 7) * 8)) & 255",
    },
    KernelDef {
        name: "pack_u16_pair",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|*&b#65535#65536&a#65535",
        semantics: "Pack ((hi & 65535) << 16) | (lo & 65535)",
    },
    KernelDef {
        name: "bswap32",
        expected_eff: Eff::Pure,
        src: r"\N0|||*&a#255#16777216*&>a#8#255#65536*&>a#16#255#256&>a#24#255",
        semantics: "32-bit endian byte swap",
    },
    KernelDef {
        name: "bswap64",
        expected_eff: Eff::Pure,
        src: r"\N0|||||||*&a#255#72057594037927936*&>a#8#255#281474976710656*&>a#16#255#1099511627776*&>a#24#255#4294967296*&>a#32#255#16777216*&>a#40#255#65536*&>a#48#255#256&>a#56#255",
        semantics: "64-bit endian byte swap",
    },
    KernelDef {
        name: "is_ascii_digit",
        expected_eff: Eff::Pure,
        src: r"\N0?+-#48a-a#57#1#0",
        semantics: "1 iff 48 <= c <= 57 ('0'..'9') else 0",
    },
    KernelDef {
        name: "is_ascii_alpha",
        expected_eff: Eff::Pure,
        src: r"\N0?+-#65a-a#90#1?+-#97a-a#122#1#0",
        semantics: "1 iff (65<=c<=90) or (97<=c<=122) else 0",
    },
    KernelDef {
        name: "ascii_to_lower",
        expected_eff: Eff::Pure,
        src: r"\N0?+-#65a-a#90+a#32a",
        semantics: "Convert 'A'..'Z' (65..90) -> +32, else unchanged",
    },
];

const UI_DRAW_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "ui_clear",
        expected_eff: Eff::Pure,
        src: r"\N0*&a#255#4503599627370496",
        semantics: "Encode CLEAR(color_idx) draw command (op=0)",
    },
    KernelDef {
        name: "ui_rect",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|#1152921504606846976|*&a#4294967295#268435456&b#268435455",
        semantics: "Encode RECT(xy_packed, whc_packed) draw command (op=1)",
    },
    KernelDef {
        name: "ui_bar",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|#2305843009213693952|*&a#4294967295#268435456&b#268435455",
        semantics: "Encode BAR(xy_packed, wpct_c_packed) draw command (op=2)",
    },
    KernelDef {
        name: "ui_num",
        expected_eff: Eff::Pure,
        src: r"\N0\N0|#3458764513820540928|*&b#4294967295#268435456&a#268435455",
        semantics: "Encode NUM(xyc_packed, val28) draw command (op=3)",
    },
    KernelDef {
        name: "ui_mx",
        expected_eff: Eff::Pure,
        src: r"\N0&>a#28#4095",
        semantics: "Extract mouse X (in >> 28) & 4095",
    },
    KernelDef {
        name: "ui_my",
        expected_eff: Eff::Pure,
        src: r"\N0&>a#40#4095",
        semantics: "Extract mouse Y (in >> 40) & 4095",
    },
    KernelDef {
        name: "ui_btn",
        expected_eff: Eff::Pure,
        src: r"\N0&>a#60#15",
        semantics: "Extract button mask (in >> 60) & 15",
    },
    KernelDef {
        name: "ui_tick",
        expected_eff: Eff::Pure,
        src: r"\N0&a#268435455",
        semantics: "Extract frame tick in & 0x0FFFFFFF",
    },
];

const A0_TORCH_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "linear_relu4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1]#32$$@{relu_bias}>[#32#8[#20]#33$$@{relu_bias}>[#33#8[#21]#34$$@{relu_bias}>[#34#8[#22]#35$$@{relu_bias}>[#35#8[#23$@{matvec4}#0",
        semantics: "4x4 matvec4 >> 8 + relu_bias(mem[20..24]) -> mem[32..36]",
    },
    KernelDef {
        name: "linear_gelu4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1]#32$@{gelu_q8}>[#32#8]#33$@{gelu_q8}>[#33#8]#34$@{gelu_q8}>[#34#8]#35$@{gelu_q8}>[#35#8$@{matvec4}#0",
        semantics: "4x4 matvec4 >> 8 + gelu_q8 -> mem[32..36]",
    },
    KernelDef {
        name: "mlp_2layer4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1$\N1-$\N1$\N1?-[#75[aa#75?-[#74[aa#74?-[#73[#72#72#73#72]#72$$@{relu_bias}>K#4#48#32#8[#64]#73$$@{relu_bias}>K#4#52#32#8[#65]#74$$@{relu_bias}>K#4#56#32#8[#66]#75$$@{relu_bias}>K#4#60#32#8[#67$@{linear_relu4}#0",
        semantics: "2-layer 4->4->4 MLP (preserves W1 in mem[0..16]), returns argmax 0..3",
    },
    KernelDef {
        name: "transformer_attn4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1]#32+>K#4#8#16#8[#24]#8$@{exp_approx_q8}[#0]#9$@{exp_approx_q8}[#1]#10$@{exp_approx_q8}[#2]#11$@{exp_approx_q8}[#3",
        semantics: "Fused 4-token attention: exp_approx_q8(mem[0..4]) . mem[16..20] >> 8 + mem[24]",
    },
    KernelDef {
        name: "mse_loss4",
        expected_eff: Eff::State,
        src: r"\N1>+++$\N1*aa$$@{abs_diff}[#0[#16$\N1*aa$$@{abs_diff}[#1[#17$\N1*aa$$@{abs_diff}[#2[#18$\N1*aa$$@{abs_diff}[#3[#19#2",
        semantics: "Quantized MSE loss (sum_{i=0..3} |mem[i]-mem[16+i]|^2) >> 2",
    },
    KernelDef {
        name: "sgd_step4",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1$@{mse_loss4}#0?-[#19[#3]#3-[#3>-[#3[#19d]#3+[#3>-[#19[#3d?-[#18[#2]#2-[#2>-[#2[#18c]#2+[#2>-[#18[#2c?-[#17[#1]#1-[#1>-[#1[#17b]#1+[#1>-[#17[#1b?-[#16[#0]#0-[#0>-[#0[#16a]#0+[#0>-[#16[#0a",
        semantics: "On-device SGD step on mem[0..4] toward mem[16..20] >> lr_shift, returns MSE",
    },
];

const A0_UI_KIT_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "ui_hit_rect",
        expected_eff: Eff::Pure,
        src: r"\N0\N0$\N0$\N0$\N0$\N0$\N0$\N0?+++-@3@5-+@5#1+@3@1-@2@4-+@4#1+@2@0#1#0&>@5#36#4095&>@4#24#4095&>@3#12#4095&@2#4095$@{ui_my}@2$@{ui_mx} b",
        semantics: "Returns 1 iff (mx,my) inside box48 (x<=mx<x+w && y<=my<y+h)",
    },
    KernelDef {
        name: "ui_clicked",
        expected_eff: Eff::Pure,
        src: r"\N0\N0?&$@{ui_btn} b#1#0$$@{ui_hit_rect} b a",
        semantics: "Returns 1 iff left mouse button down AND cursor inside box48",
    },
    KernelDef {
        name: "ui_card",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2$\N2#1!20$$@{ui_rect} b|&>d#24#4095|#98304*&>c#8#255#16777216!20$$@{ui_rect} a||&>c#24#4095*&>c#36#4095#4096*&b#255#16777216|&b#4095*&>b#12#4095#65536",
        semantics: "Emit !20 card body (bg_c) + 24px header strip (hdr_c) from (box48, colors)",
    },
    KernelDef {
        name: "ui_button",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2$\N2b!20$$@{ui_rect}|&c#4095*&>c#12#4095#65536||&>c#24#4095*&>c#36#4095#4096*?b&>c#48#255&>c#56#255#16777216?a#0&$@{ui_btn} c#1$$@{ui_hit_rect} b a",
        semantics: "Interactive button (in_word, box_c): hover highlight, emit !20 rect, return clicked",
    },
    KernelDef {
        name: "ui_gauge",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2&c#255!20$$@{ui_num}|||&>c#44#255#16777216*++&c#4095&>c#24#4095#12#4096&>c#12#4095>b#16!20$$@{ui_bar}|&b#4095*&>b#12#4095#65536||&>b#24#4095*&a#4096*&>b#36#255#16777216&a#255",
        semantics: "Telemetry gauge (xy_wc, val_pct): emit !20 bar + !20 numeric value",
    },
    KernelDef {
        name: "ui_slider",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2$\N2[&>d#36#255!20$$@{ui_bar}|&c#4095*&>c#12#4095#65536||&>c#24#4095*[&>c#36#255#4096*&>c#44#255#16777216?a#0]&>b#36#255C>*-$@{ui_mx} c&b#4095#100#8#0#100$$@{ui_clicked} b|&a#68719476735#1374389534720",
        semantics: "Interactive slider (in_word, cfg): updates mem[slot] 0..100 on click, emits !20 bar",
    },
    KernelDef {
        name: "ui_sparkline8",
        expected_eff: Eff::Agent,
        src: concat!(
            r"\N2\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2#8",
            r"!20$$@{ui_rect}|+&@8#4095#154*+&>@8#12#4095-#96C[&+@7#7#255#4#96#65536||#18*C[&+@7#7#255#4#96#4096*&>@8#24#255#16777216",
            r"!20$$@{ui_rect}|+&@7#4095#132*+&>@7#12#4095-#96C[&+@6#6#255#4#96#65536||#18*C[&+@6#6#255#4#96#4096*&>@7#24#255#16777216",
            r"!20$$@{ui_rect}|+&@6#4095#110*+&>@6#12#4095-#96C[&+@5#5#255#4#96#65536||#18*C[&+@5#5#255#4#96#4096*&>@6#24#255#16777216",
            r"!20$$@{ui_rect}|+&@5#4095#88*+&>@5#12#4095-#96C[&+@4#4#255#4#96#65536||#18*C[&+@4#4#255#4#96#4096*&>@5#24#255#16777216",
            r"!20$$@{ui_rect}|+&@4#4095#66*+&>@4#12#4095-#96C[&+d#3#255#4#96#65536||#18*C[&+d#3#255#4#96#4096*&>@4#24#255#16777216",
            r"!20$$@{ui_rect}|+&d#4095#44*+&>d#12#4095-#96C[&+c#2#255#4#96#65536||#18*C[&+c#2#255#4#96#4096*&>d#24#255#16777216",
            r"!20$$@{ui_rect}|+&c#4095#22*+&>c#12#4095-#96C[&+b#1#255#4#96#65536||#18*C[&+b#1#255#4#96#4096*&>c#24#255#16777216",
            r"!20$$@{ui_rect}|&b#4095*+&>b#12#4095-#96C[&a#255#4#96#65536||#18*C[&a#255#4#96#4096*&>b#24#255#16777216"
        ),
        semantics: "8-bar bottom-aligned sparkline from mem[base_slot..base_slot+8]",
    },
];

const A0_NN_LARGE_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "arena_dot64",
        expected_eff: Eff::State,
        src: r"\N1M#64&a#1048575>a#20",
        semantics: "arg = base_a | (base_b << 20); returns 64-dim AVX2 arena dot product",
    },
    KernelDef {
        name: "arena_dense_relu16",
        expected_eff: Eff::State,
        src: r"\N1$\N1{#288^#16#0$\N0+b#1}+#288a->M#16*a#16#256#8{+#272a",
        semantics: "16x16 dense+ReLU in arena (W@0, x@256, b@272 -> out@288); returns arena[288]",
    },
    KernelDef {
        name: "arena_mse_loss16",
        expected_eff: Eff::State,
        src: r"\N1$\N1>[#250#4$\N1^#16#0$\N0+b#1$\N1]#250+[#250*aa+-{+#288a{+#304a-{+#304a{+#288a]#250#0",
        semantics: "MSE over pred@288..304 and target@304..320 >> 4",
    },
    KernelDef {
        name: "arena_backprop16",
        expected_eff: Eff::State,
        src: r"\N1$\N1[#251$\N1^#16#0$\N0+b#1?-{+#288a{+#304a$\N1$\N1$\N1+c#1^#16#0$\N0+b#1}+*d#16a+{+*d#16a>*c{+#256a@5]#251+[#251a-{+#304a{+#288a$\N1$\N1$\N1+c#1^#16#0$\N0+b#1}+*d#16a-{+*d#16a>*c{+#256a@5]#251+[#251a-{+#288a{+#304a]#251#0",
        semantics: "arg=lr_shift; 16x16 dense backprop weight update; returns total L1 error",
    },
    KernelDef {
        name: "arena_train_step16",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N0b$@{arena_backprop16} c$@{arena_mse_loss16} #0$@{arena_dense_relu16} #0",
        semantics: "arg=lr_shift; forward -> MSE -> backprop; returns pre-update MSE loss",
    },
    KernelDef {
        name: "arena_train_epochs16",
        expected_eff: Eff::State,
        src: r"\N1$\N1&W&b#65535#9223372036854775808$\N1$\N0?a#0|a#9223372036854775808$@{arena_train_step16} &>d#16#31]#0+[#0#1#9223372036854775807]#0#0",
        semantics: "arg=n_epochs|(lr_shift<<16); W early-exit training; mem[0]=epochs_run",
    },
];

const A0_SEARCH_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "arena_bsearch",
        expected_eff: Eff::State,
        src: r"\N1$\N1[#3$\N1$\N1$\N1W#32#9223372036854775808?-[#2[#1#0$\N1?={a@5?-{a@5$\N0#9223372036854775808]#1+a#1$\N0#9223372036854775808]#2a$\N0#0]#3+a#1>+[#1[#2#1]#1#0]#2[#0]#3#0",
        semantics: "O(log N) binary search in arena[0..mem[0]] for arg=target; returns idx+1 or 0",
    },
    KernelDef {
        name: "arena_hash_put",
        expected_eff: Eff::State,
        src: r"\N1&W#64|&>*a#2654435761#16#65535#9223372036854775808$\N1?{+#65536*a#2$\N1$\N1c}+#65537*b#2[#0}+#65536*a#2c?={+#65536*a#2c|&+a#1#65535#9223372036854775808$\N1$\N1c}+#65537*b#2[#0}+#65536*a#2c&a#65535#65535",
        semantics: "65536-slot open-addressing put(arg=key, mem[0]=val) in arena[65536..196608]",
    },
    KernelDef {
        name: "arena_hash_get",
        expected_eff: Eff::State,
        src: r"\N1$\N1[#252$\N1W#64|&>*b#2654435761#16#65535#9223372036854775808$\N1?{+#65536*a#2#0?={+#65536*a#2d|&+a#1#65535#9223372036854775808$\N1#0]#252{+#65537*a#2&a#65535]#252#0",
        semantics: "65536-slot open-addressing get(arg=key); returns val or 0",
    },
    KernelDef {
        name: "arena_bfs_grid64",
        expected_eff: Eff::State,
        src: r"\N1?-#1=&a#4095&>a#16#4095]#0#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1[#3W#4096#9223372036854775808?-[#2[#1#0$\N1$\N1$\N1$\N1?-#1=d&>@12#16#4095$\N1#0]#3-a#1$\N1$\N1$\N1$\N1#9223372036854775808?>@6#6#0?{+#4096-@6#64?{-@6#64$\N1$\N1$\N1#0]#2+[#2#1}+#8192[#2-@7#64}+#4096-@6#64+d#1#0#0?-#63>@5#6#0?{+#4096+@5#64?{+@5#64$\N1$\N1$\N1#0]#2+[#2#1}+#8192[#2+@6#64}+#4096+@5#64+c#1#0#0?&@4#63#0?{+#4096-@4#1?{-@4#1$\N1$\N1$\N1#0]#2+[#2#1}+#8192[#2-@5#1}+#4096-@4#1+b#1#0#0?-#63&d#63#0?{+#4096+d#1?{+d#1$\N1$\N1$\N1#0]#2+[#2#1}+#8192[#2+@4#1}+#4096+d#1+a#1#0#0{+#4096c]#0+[#0#1]#1+[#1#1{+#8192[#1}+#8192#0&@6#4095}+#4096&@5#4095#1^#4096#0$\N0+b#1}+#4096a#0]#3#0]#2#1]#1#0]#0#0",
        semantics: "64x64 grid BFS (arg=start|(goal<<16)); returns dist or 0; mem[0]=nodes_expanded",
    },
    KernelDef {
        name: "arena_top_move",
        expected_eff: Eff::State,
        src: r"\N1$\N1[#2$\N1$\N1Wc#9223372036854775808$\N1$\N1?-[#0b#0|+&c#1048575#1#9223372036854775808?-[#1a$\N1]#2&c#1048575]#1a#0{&a#1048575]#2#0]#1#0",
        semantics: "Scan N=arg moves in arena[0..N] with beta=mem[0] cutoff; returns best_idx, mem[1]=best_score",
    },
    KernelDef {
        name: "arena_tt_eval",
        expected_eff: Eff::State,
        src: r"\N1$\N1?a$\N1$\N1$\N1b$@{arena_hash_put} d]#0a+M#64#0#64#1a$@{arena_hash_get} a",
        semantics: "TT-backed move eval: probe arena_hash_get(arg); on miss dot64+1 and cache",
    },
];

const A0_GFX2D_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "gfx_set_pal",
        expected_eff: Eff::Pure,
        src: r"\N0\N0||#4611686018427387904*&b#63#18014398509481984*&a#16777215#1073741824",
        semantics: "Encode op=4 SET_PAL(idx, rgb24)",
    },
    KernelDef {
        name: "gfx_rrect",
        expected_eff: Eff::Pure,
        src: r"\N0\N0||#5764607523034234880*&a#4095#281474976710656&b#281474976710655",
        semantics: "Encode op=5 RRECT(box48, r|(c<<6))",
    },
    KernelDef {
        name: "gfx_border",
        expected_eff: Eff::Pure,
        src: r"\N0\N0||#6917529027641081856*&a#4095#281474976710656&b#281474976710655",
        semantics: "Encode op=6 BORDER(box48, r|(c<<6))",
    },
    KernelDef {
        name: "gfx_circle",
        expected_eff: Eff::Pure,
        src: r"\N0\N0||#8070450532247928832*&a#63#18014398509481984&b#68719476735",
        semantics: "Encode op=7 CIRCLE(cx|(cy<<12)|(r<<24), c)",
    },
    KernelDef {
        name: "gfx_line",
        expected_eff: Eff::Pure,
        src: r"\N0\N0||#9223372036854775808*&a#63#18014398509481984&b#281474976710655",
        semantics: "Encode op=8 LINE(x0|(y0<<12)|(x1<<24)|(y1<<36), c)",
    },
    KernelDef {
        name: "gfx_grad_v",
        expected_eff: Eff::Pure,
        src: r"\N0\N0||#10376293541461622784*&a#4095#281474976710656&b#281474976710655",
        semantics: "Encode op=9 GRAD_V(box48, c_bot|(c_top<<6))",
    },
    KernelDef {
        name: "gfx_text",
        expected_eff: Eff::Pure,
        src: r"\N0\N0||#11529215046068469760*&a#16383#70368744177664&b#70368744177663",
        semantics: "Encode op=10 TEXT_ARENA(x|(y<<12)|(arena_idx<<24), len|(scale<<6)|(c<<8))",
    },
];

const A0_UI_PRO_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "ui_click_edge",
        expected_eff: Eff::Pure,
        src: r"\N0\N0*&>b#62#1$$@{ui_hit_rect} b a",
        semantics: "Returns 1 iff bit 62 (left_click_edge) is 1 and cursor is inside box48",
    },
    KernelDef {
        name: "ui_pro_card",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2$\N2$\N2#1!20$$@{gfx_text} |+&@4#4095#16|*+&>@4#12#4095#14#4096*&d#1048575#16777216|&>d#20#63#7168!20$$@{gfx_border} d#1226!20$$@{gfx_rrect} c#1098!20$$@{gfx_rrect} +b#16387#1290",
        semantics: "Rounded card with drop shadow, border, and arena title (box48, arena_idx|(len<<20))",
    },
    KernelDef {
        name: "ui_pro_button",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2$\N2$\N2a$$@{ui_click_edge} @4d!20$$@{gfx_text} |+&c#4095#18|*+&>c#12#4095>-&>c#36#4095#14#1#4096*&[#240#1048575#16777216|&>[#240#20#63#7232!20$$@{gfx_border} b#1224!20$$@{gfx_rrect} a|#8*?$$@{ui_hit_rect} ba&>[#240#26#63&>[#240#32#63#64",
        semantics: "Rounded hover button with centered 2x arena label (mem[240]=arena|(len<<20)|(c_idle<<26)|(c_hover<<32))",
    },
    KernelDef {
        name: "ui_pro_toggle",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2$\N2[&>d#24#255!20$$@{gfx_circle} |?[&>c#24#255+&c#4095#13+&c#4095#39|*+&>c#12#4095#13#4096#150994944#28!20$$@{gfx_rrect} |&b#16777215#1787578810368|#13*?[&>b#24#255#19#24#64?$$@{ui_click_edge} b|&a#16777215#1787578810368#0]&>a#24#255-#1[&>a#24#255",
        semantics: "52x26 pill toggle (in_word, x|(y<<12)|(slot<<24)); flips mem[slot] on click edge",
    },
    KernelDef {
        name: "ui_pro_badge",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2#1!20$$@{gfx_text} |+&c#4095#10|*+&>c#12#4095#8#4096*&b#1048575#16777216|&>b#20#63#7168!20$$@{gfx_rrect} |&b#68719476735#1649267441664|#12*&>b#36#63#64",
        semantics: "Rounded status pill badge (x|(y<<12)|(w<<24)|(c<<36), arena|(len<<20))",
    },
    KernelDef {
        name: "ui_pro_tabs",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2[&>a#24#255^#3#0$\N2+b#1$\N2$\N2$\N2!20$$@{gfx_text} |+*d#128+&@4#4095#14|*+&>@4#12#4095#10#4096*+&>@4#32#1048575*d#2#16777216#7174!20$$@{gfx_border} |+*c#128&d#16777215#2338475474944#1224!20$$@{gfx_rrect} |+*b#128&c#16777215#2338475474944|#8*?=[&>c#24#255b#18#21#64?$$@{ui_click_edge} c|+*a#128&b#16777215#2338475474944#0]&>b#24#255a",
        semantics: "3-tab bar (in_word, x|(y<<12)|(slot<<24)|(str_base<<32)); updates mem[slot]",
    },
    KernelDef {
        name: "ui_pro_textbox",
        expected_eff: Eff::Agent,
        src: r"\N2\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?[&>@7#28#255#0?=@6#13#0#1?[&>@6#28#255#0?&@8#32!20$$@{ui_rect}|||++&@7#4095#12*[&>@6#20#255#8*+&>@7#12#4095>-&>@7#36#4095#18#1#4096#33554432#1236950581248#28#0!20$$@{gfx_text}|+&@6#4095#12|*+&>@6#12#4095>-&>@6#36#4095#14#1#4096*&@5#1048575#16777216|&[&>@5#20#255#63#7232!20$$@{gfx_border}@5|#8*?[&>@4#28#255#19#21#64!20$$@{gfx_rrect}@4#1032?[&>@2#28#255#0?=@1#8?-@1#31#0?-#127@1#0?-&>@2#36#255[&>@2#20#255#0$\N1$\N1]&>@4#20#255+b#1$\N1$\N1$\N1}+&b#1048575&>b#23#8191|&{+&b#1048575&>b#23#8191-#18446744073709551615*#255a*&>b#36#255a^&>a#20#7#1*a#256|&d#1048575*+a#1#1048576$\N1$\N1}+&b#1048575&>b#23#8191|&{+&b#1048575&>b#23#8191-#18446744073709551615*#255a*&>b#36#255a^&>a#20#7#1*a#256||&d#1048575*a#1048576*c#68719476736[&>@2#20#255?[&>@2#20#255#0$\N1$\N1]&>@4#20#255b$\N1$\N1}+&b#1048575&>b#23#8191|&{+&b#1048575&>b#23#8191-#18446744073709551615*#255a*&>b#36#255a^&>a#20#7#1*a#256|&d#1048575*a#1048576-[&>@2#20#255#1?&>d#62#1#0]&>b#28#255$$@{ui_hit_rect} d c&>c#52#255[#241",
        semantics: "Editable textbox (in_word, box48; mem[241]=str|(len_slot<<20)|(focus_slot<<28)|(max_len<<36)); returns 1 on Enter",
    },
];

const A0_STRINGS_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "str_byte_at",
        expected_eff: Eff::State,
        src: r"\N1&>{+&a#1048575&>a#23#8191*&>a#20#7#8#255",
        semantics: "arg=base|(off<<20); read ASCII byte from packed LE arena words",
    },
    KernelDef {
        name: "str_set_byte",
        expected_eff: Eff::State,
        src: r"\N1$\N1}+&b#1048575&>b#23#8191|&{+&b#1048575&>b#23#8191-#18446744073709551615*#255a*&>b#36#255a^&>a#20#7#1*a#256",
        semantics: "arg=base|(off<<20)|(val<<36); write ASCII byte into packed LE arena words",
    },
    KernelDef {
        name: "str_len_arena",
        expected_eff: Eff::State,
        src: r"\N1&W#256#9223372036854775808$\N1?a&b#255|+&b#255#1#9223372036854775808$@{str_byte_at} |&b#1048575*&a#255#1048576#255",
        semantics: "arg=base; null-terminated byte length via W #256",
    },
    KernelDef {
        name: "str_write_u64",
        expected_eff: Eff::State,
        src: r"\N1?&a#4294967295$\N1#1$\N1$@{str_set_byte} |>b#32#1048576$@{str_set_byte} |>a#32#3298534883328$\N1[#200$\N1$@{str_set_byte} |>b#32*[#200#1048576$\N1^[#200#0$\N1+b#1$@{str_set_byte} ||>c#32*a#1048576*[+#201--[#200#1a#68719476736$\N1W#12|&b#4294967295#9223372036854775808$\N1$\N1$\N1$\N1?d#0|d#9223372036854775808]#200+[#200#1]+#201[#200+a#48-&b#4294967295*a#10>*&a#4294967295#3435973837#35]#200#0",
        semantics: "arg=val_low32|(base<<32); writes null-terminated decimal ASCII to arena, returns len",
    },
    KernelDef {
        name: "str_find_byte",
        expected_eff: Eff::State,
        src: r"\N1$\N1?>a#63&a#65535#0W&>a#28#65535#9223372036854775808$\N1?=a&>c#20#255|+&b#65535#1#9223372036854775808+&b#65535#1$@{str_byte_at} |&b#1048575*&a#65535#1048576",
        semantics: "arg=base|(byte<<20)|(max_len<<28); returns offset+1 or 0",
    },
    KernelDef {
        name: "json_find_num",
        expected_eff: Eff::State,
        src: r"\N1$\N1$\N1$\N1$\N1[#211W&>d#20#4095#9223372036854775808$\N1?-[#210#0?=#34a|+&b#4095#1#9223372036854775808$\N1|+&c#4095#1#9223372036854775808]#210#1?-[#210#1?-#1=a&>@5#32#255$\N1|+&c#4095#1#9223372036854775808]#210#2$\N1|+&c#4095#1#9223372036854775808]#210#0?-[#210#2?=#34a$\N1|+&c#4095#1#9223372036854775808]#210#0$\N1|+&c#4095#1#9223372036854775808]#210#3?-[#210#3?=#58a?=#32a$\N1|+&c#4095#1#9223372036854775808]#210#0|+&b#4095#1#9223372036854775808$\N1|+&c#4095#1#9223372036854775808]#210#4?-#48a?-a#57$\N1$\N1|+&d#4095#1#9223372036854775808]#212#1]#211+*[#211#10-a#48?[#212?=#32a$\N1|+&c#4095#1#9223372036854775808]#210#0|+&b#4095#1#9223372036854775808#0?[#212?=#32a$\N1|+&c#4095#1#9223372036854775808]#210#0|+&b#4095#1#9223372036854775808#0$@{str_byte_at} |&@4#1048575*&a#4095#1048576]#212#0]#211#0]#210#0",
        semantics: "arg=base|(max_len<<20)|(key_char<<32); parses unsigned int after \"<key>\":",
    },
];

const A0_IO_EXT_KERNELS: &[KernelDef] = &[
    KernelDef {
        name: "ext_file_write",
        expected_eff: Eff::Agent,
        src: r"\N2$\N2~11!10|#2814749767106560&a#281474976710655",
        semantics: "arg=path_idx|(buf_idx<<16)|(len<<32) -> !10 tool=10, ~11 resp",
    },
    KernelDef {
        name: "ext_file_read",
        expected_eff: Eff::Agent,
        src: r"\N2$\N2~11!10|#3096224743817216&a#281474976710655",
        semantics: "arg=path_idx|(buf_idx<<16)|(max_len<<32) -> !10 tool=11, ~11 resp",
    },
    KernelDef {
        name: "ext_http_get",
        expected_eff: Eff::Agent,
        src: r"\N2$\N2~11!10|#3377699720527872&a#281474976710655",
        semantics: "arg=url_idx|(buf_idx<<16)|(max_len<<32) -> !10 tool=12, ~11 resp",
    },
    KernelDef {
        name: "ext_clip_get",
        expected_eff: Eff::Agent,
        src: r"\N2$\N2~11!10|#3659174697238528&a#281474976710655",
        semantics: "arg=buf_idx|(max_len<<16) -> !10 tool=13, ~11 resp",
    },
    KernelDef {
        name: "ext_clip_set",
        expected_eff: Eff::Agent,
        src: r"\N2$\N2~11!10|#3940649673949184&a#281474976710655",
        semantics: "arg=buf_idx|(len<<16) -> !10 tool=14, ~11 resp",
    },
    KernelDef {
        name: "ext_sys_time_ms",
        expected_eff: Eff::Agent,
        src: r"\N2$\N2&~11#1099511627775!10#4222124650659840",
        semantics: "!10 tool=15 -> returns 40-bit Unix epoch ms",
    },
    KernelDef {
        name: "ext_http_post",
        expected_eff: Eff::Agent,
        src: r"\N2$\N2~11!10|#4503599627370496&a#281474976710655",
        semantics: "arg=url_idx|(req_buf_idx<<16)|(resp_buf_idx<<32) -> !10 tool=16, ~11 resp",
    },
];






const A0_CRYPTO_KERNELS: &[KernelDef] = &[
    KernelDef { name: "ct_eq_arena", expected_eff: Eff::State, src: r"\N1$\N1=^&>b#40#65535#0$\N1$\N1$\N1$\N1|@4-|cb&cb]#230+c#1{+&>@4#20#1048575b{+&d#1048575a[#230#0]#230#0", semantics: "Constant-time buffer equality (a_idx|(b_idx<<20)|(n_words<<40)) -> 1 iff equal" },
    KernelDef { name: "rotr32", expected_eff: Eff::Pure, src: r"\N0\N0&>|&b#4294967295*&b#4294967295#4294967296&a#31#4294967295", semantics: "Exact 32-bit right rotate (x, r)" },
    KernelDef { name: "sha256_block", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1{@8^#8#0$\N1$\N1$\N1#0]#230+b#1}+@9a&+{+@9a[+#231a#4294967295[#230]#230#0^#64#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@12#1]#231&+@8@7#4294967295]#232@9]#233[#232]#234[#233]#235&+[#234@4#4294967295]#236@4]#237[#236]#238[#237&+-|-|$$@{rotr32} c #2$$@{rotr32} c #13&$$@{rotr32} c #2$$@{rotr32} c #13$$@{rotr32} c #22&-|$$@{rotr32} c #2$$@{rotr32} c #13&$$@{rotr32} c #2$$@{rotr32} c #13$$@{rotr32} c #22-|-|&c[#232&c[#233&&c[#232&c[#233&[#232[#233&-|&c[#232&c[#233&&c[#232&c[#233&[#232[#233#4294967295&++[#238-|-|$$@{rotr32} a #6$$@{rotr32} a #11&$$@{rotr32} a #6$$@{rotr32} a #11$$@{rotr32} a #25&-|$$@{rotr32} a #6$$@{rotr32} a #11&$$@{rotr32} a #6$$@{rotr32} a #11$$@{rotr32} a #25+-|&a[#236&-#4294967295&a#4294967295[#237&&a[#236&-#4294967295&a#4294967295[#237+{++@9#88c{++@9#8c#4294967295[#235[#231[#230]#230#0^#8#0$\N1$\N1$\N1#0]#230+b#1]+#231a{+@5a[#230]#230#0^#48#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@5#1}++@7#8@4&++{-+@7@4#8b+{++@7@4#1a#4294967295-|-|$$@{rotr32} b #17$$@{rotr32} b #19&$$@{rotr32} b #17$$@{rotr32} b #19>b#10&-|$$@{rotr32} b #17$$@{rotr32} b #19&$$@{rotr32} b #17$$@{rotr32} b #19>b#10-|-|$$@{rotr32} b #7$$@{rotr32} b #18&$$@{rotr32} b #7$$@{rotr32} b #18>b#3&-|$$@{rotr32} b #7$$@{rotr32} b #18&$$@{rotr32} b #7$$@{rotr32} b #18>b#3{++@4b#6{-+da#7[#230]#230#16", semantics: "FIPS 180-4 SHA-256 64-round compression at arena[base..]" },
    KernelDef { name: "sha256_msg", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1{@81^#8#0$\N1$\N1$\N1#0]#245+b#1}+@82a{+#900000a[#245]#245#0$@{sha256_block} #900000}#900023*@78#8$\N1$\N1$\N1}c|{ca^a#128*a#2*-#3&@78#3#8+#900008>@77#2^@76#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#245+@5#1}c|{ca^ac*a#2*-#3&c#3#8+#900008>b#2&>{+@79>a#3*&a#7#8#255[#245]#245#0^#16#0$\N1$\N1#0]#245+[#245#1}+#900008[#245#0]#245#0}#900151#3329325298}#900150#3204031479}#900149#2756734187}#900148#2428436474}#900147#2361852424}#900146#2227730452}#900145#2024104815}#900144#1955562222}#900143#1747873779}#900142#1537002063}#900141#1322822218}#900140#958139571}#900139#883997877}#900138#659060556}#900137#506948616}#900136#430227734}#900135#275423344}#900134#4094571909}#900133#3600352804}#900132#3516065817}#900131#3345764771}#900130#3259730800}#900129#2820302411}#900128#2730485921}#900127#2456956037}#900126#2177026350}#900125#1986661051}#900124#1695183700}#900123#1396182291}#900122#1294757372}#900121#773529912}#900120#666307205}#900119#338241895}#900118#113926993}#900117#3584528711}#900116#3336571891}#900115#3210313671}#900114#2952996808}#900113#2821834349}#900112#2554220882}#900111#1996064986}#900110#1555081692}#900109#1249150122}#900108#770255983}#900107#604807628}#900106#264347078}#900105#4022224774}#900104#3835390401}#900103#3248222580}#900102#2614888103}#900101#2162078206}#900100#1925078388}#900099#1426881987}#900098#607225278}#900097#310598401}#900096#3624381080}#900095#2870763221}#900094#2453635748}#900093#1508970993}#900092#961987163}#900091#3921009573}#900090#3049323471}#900089#1899447441}#900088#1116352408}#900007#1541459225}#900006#528734635}#900005#2600822924}#900004#1359893119}#900003#2773480762}#900002#1013904242}#900001#3144134277}#900000#1779033703&>c#32#1048575&>b#20#63&a#1048575", semantics: "FIPS 180-4 SHA-256 for 0..55B msg (msg_idx|(msg_len<<20)|(out_idx<<32))" },
    KernelDef { name: "hmac_sha256_short", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1{@100^#8#0$\N1$\N1$\N1#0]#245+b#1}+@101a{+#900000a[#245]#245#0$@{sha256_block} #900000}#900023#768}#900016#2147483648^#8#0$\N1$\N1$\N1$\N1#0]#245+c#1}+#900016b#0}+#900008a[+#210a[#245]#245#0$@{sha256_block} #900000$\N1$\N1$\N1$\N1#0^#64#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#245+@6#1}c|{ca^ac*a#2*-#3&d#3#8+#900008>c#2-|a#92&a#92?-@97a#0&>{+@100>a#3*&a#7#8#255[#245]#245#0^#16#0$\N1$\N1#0]#245+[#245#1}+#900008[#245#0]#245#0}#900007#1541459225}#900006#528734635}#900005#2600822924}#900004#1359893119}#900003#2773480762}#900002#1013904242}#900001#3144134277}#900000#1779033703^#8#0$\N1$\N1$\N1#0]#245+b#1]+#210a{+#900000a[#245]#245#0$@{sha256_block} #900000}#900023*+#64@81#8$\N1$\N1$\N1}c|{ca^a#128*a#2*-#3&@81#3#8+#900008>@80#2^@79#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#245+@5#1}c|{ca^ac*a#2*-#3&c#3#8+#900008>b#2&>{+@82>a#3*&a#7#8#255[#245]#245#0^#16#0$\N1$\N1#0]#245+[#245#1}+#900008[#245#0]#245#0$@{sha256_block} #900000$\N1$\N1$\N1$\N1#0^#64#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#245+@6#1}c|{ca^ac*a#2*-#3&d#3#8+#900008>c#2-|a#54&a#54?-@78a#0&>{+@81>a#3*&a#7#8#255[#245]#245#0^#16#0$\N1$\N1#0]#245+[#245#1}+#900008[#245#0]#245#0}#900151#3329325298}#900150#3204031479}#900149#2756734187}#900148#2428436474}#900147#2361852424}#900146#2227730452}#900145#2024104815}#900144#1955562222}#900143#1747873779}#900142#1537002063}#900141#1322822218}#900140#958139571}#900139#883997877}#900138#659060556}#900137#506948616}#900136#430227734}#900135#275423344}#900134#4094571909}#900133#3600352804}#900132#3516065817}#900131#3345764771}#900130#3259730800}#900129#2820302411}#900128#2730485921}#900127#2456956037}#900126#2177026350}#900125#1986661051}#900124#1695183700}#900123#1396182291}#900122#1294757372}#900121#773529912}#900120#666307205}#900119#338241895}#900118#113926993}#900117#3584528711}#900116#3336571891}#900115#3210313671}#900114#2952996808}#900113#2821834349}#900112#2554220882}#900111#1996064986}#900110#1555081692}#900109#1249150122}#900108#770255983}#900107#604807628}#900106#264347078}#900105#4022224774}#900104#3835390401}#900103#3248222580}#900102#2614888103}#900101#2162078206}#900100#1925078388}#900099#1426881987}#900098#607225278}#900097#310598401}#900096#3624381080}#900095#2870763221}#900094#2453635748}#900093#1508970993}#900092#961987163}#900091#3921009573}#900090#3049323471}#900089#1899447441}#900088#1116352408}#900007#1541459225}#900006#528734635}#900005#2600822924}#900004#1359893119}#900003#2773480762}#900002#1013904242}#900001#3144134277}#900000#1779033703[#1[#0&>c#40#63&>b#20#1048575&a#1048575", semantics: "RFC 2104 HMAC-SHA256 (mem[0]=key_len<=32, mem[1]=out_idx, arg=key|(msg<<20)|(len<<40))" },
    KernelDef { name: "chacha20_block", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1{+@5#16^#16#0$\N1$\N1$\N1#0]#230+b#1}++@6#16a&+{++@6#16a{+@6a#4294967295[#230]#230#0^#10#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0}++@17#16#4$$@{rotr32} -|{++@17#16#4{++@17#16#9&{++@17#16#4{++@17#16#9 #25}++@16#16#9&+{++@16#16#9{++@16#16#14#4294967295}++@15#16#14$$@{rotr32} -|{++@15#16#14{++@15#16#3&{++@15#16#14{++@15#16#3 #24}++@14#16#3&+{++@14#16#3{++@14#16#4#4294967295}++@13#16#4$$@{rotr32} -|{++@13#16#4{++@13#16#9&{++@13#16#4{++@13#16#9 #20}++@12#16#9&+{++@12#16#9{++@12#16#14#4294967295}++@11#16#14$$@{rotr32} -|{++@11#16#14{++@11#16#3&{++@11#16#14{++@11#16#3 #16}++@10#16#3&+{++@10#16#3{++@10#16#4#4294967295$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0}++@16#16#7$$@{rotr32} -|{++@16#16#7{++@16#16#8&{++@16#16#7{++@16#16#8 #25}++@15#16#8&+{++@15#16#8{++@15#16#13#4294967295}++@14#16#13$$@{rotr32} -|{++@14#16#13{++@14#16#2&{++@14#16#13{++@14#16#2 #24}++@13#16#2&+{++@13#16#2{++@13#16#7#4294967295}++@12#16#7$$@{rotr32} -|{++@12#16#7{++@12#16#8&{++@12#16#7{++@12#16#8 #20}++@11#16#8&+{++@11#16#8{++@11#16#13#4294967295}++@10#16#13$$@{rotr32} -|{++@10#16#13{++@10#16#2&{++@10#16#13{++@10#16#2 #16}++@9#16#2&+{++@9#16#2{++@9#16#7#4294967295$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0}++@15#16#6$$@{rotr32} -|{++@15#16#6{++@15#16#11&{++@15#16#6{++@15#16#11 #25}++@14#16#11&+{++@14#16#11{++@14#16#12#4294967295}++@13#16#12$$@{rotr32} -|{++@13#16#12{++@13#16#1&{++@13#16#12{++@13#16#1 #24}++@12#16#1&+{++@12#16#1{++@12#16#6#4294967295}++@11#16#6$$@{rotr32} -|{++@11#16#6{++@11#16#11&{++@11#16#6{++@11#16#11 #20}++@10#16#11&+{++@10#16#11{++@10#16#12#4294967295}++@9#16#12$$@{rotr32} -|{++@9#16#12{++@9#16#1&{++@9#16#12{++@9#16#1 #16}++@8#16#1&+{++@8#16#1{++@8#16#6#4294967295$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0}++@14#16#5$$@{rotr32} -|{++@14#16#5{++@14#16#10&{++@14#16#5{++@14#16#10 #25}++@13#16#10&+{++@13#16#10{++@13#16#15#4294967295}++@12#16#15$$@{rotr32} -|{++@12#16#15{++@12#16#0&{++@12#16#15{++@12#16#0 #24}++@11#16#0&+{++@11#16#0{++@11#16#5#4294967295}++@10#16#5$$@{rotr32} -|{++@10#16#5{++@10#16#10&{++@10#16#5{++@10#16#10 #20}++@9#16#10&+{++@9#16#10{++@9#16#15#4294967295}++@8#16#15$$@{rotr32} -|{++@8#16#15{++@8#16#0&{++@8#16#15{++@8#16#0 #16}++@7#16#0&+{++@7#16#0{++@7#16#5#4294967295$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0}++@13#16#7$$@{rotr32} -|{++@13#16#7{++@13#16#11&{++@13#16#7{++@13#16#11 #25}++@12#16#11&+{++@12#16#11{++@12#16#15#4294967295}++@11#16#15$$@{rotr32} -|{++@11#16#15{++@11#16#3&{++@11#16#15{++@11#16#3 #24}++@10#16#3&+{++@10#16#3{++@10#16#7#4294967295}++@9#16#7$$@{rotr32} -|{++@9#16#7{++@9#16#11&{++@9#16#7{++@9#16#11 #20}++@8#16#11&+{++@8#16#11{++@8#16#15#4294967295}++@7#16#15$$@{rotr32} -|{++@7#16#15{++@7#16#3&{++@7#16#15{++@7#16#3 #16}++@6#16#3&+{++@6#16#3{++@6#16#7#4294967295$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0}++@12#16#6$$@{rotr32} -|{++@12#16#6{++@12#16#10&{++@12#16#6{++@12#16#10 #25}++@11#16#10&+{++@11#16#10{++@11#16#14#4294967295}++@10#16#14$$@{rotr32} -|{++@10#16#14{++@10#16#2&{++@10#16#14{++@10#16#2 #24}++@9#16#2&+{++@9#16#2{++@9#16#6#4294967295}++@8#16#6$$@{rotr32} -|{++@8#16#6{++@8#16#10&{++@8#16#6{++@8#16#10 #20}++@7#16#10&+{++@7#16#10{++@7#16#14#4294967295}++@6#16#14$$@{rotr32} -|{++@6#16#14{++@6#16#2&{++@6#16#14{++@6#16#2 #16}++@5#16#2&+{++@5#16#2{++@5#16#6#4294967295$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0}++@11#16#5$$@{rotr32} -|{++@11#16#5{++@11#16#9&{++@11#16#5{++@11#16#9 #25}++@10#16#9&+{++@10#16#9{++@10#16#13#4294967295}++@9#16#13$$@{rotr32} -|{++@9#16#13{++@9#16#1&{++@9#16#13{++@9#16#1 #24}++@8#16#1&+{++@8#16#1{++@8#16#5#4294967295}++@7#16#5$$@{rotr32} -|{++@7#16#5{++@7#16#9&{++@7#16#5{++@7#16#9 #20}++@6#16#9&+{++@6#16#9{++@6#16#13#4294967295}++@5#16#13$$@{rotr32} -|{++@5#16#13{++@5#16#1&{++@5#16#13{++@5#16#1 #16}++@4#16#1&+{++@4#16#1{++@4#16#5#4294967295$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0}++@10#16#4$$@{rotr32} -|{++@10#16#4{++@10#16#8&{++@10#16#4{++@10#16#8 #25}++@9#16#8&+{++@9#16#8{++@9#16#12#4294967295}++@8#16#12$$@{rotr32} -|{++@8#16#12{++@8#16#0&{++@8#16#12{++@8#16#0 #24}++@7#16#0&+{++@7#16#0{++@7#16#4#4294967295}++@6#16#4$$@{rotr32} -|{++@6#16#4{++@6#16#8&{++@6#16#4{++@6#16#8 #20}++@5#16#8&+{++@5#16#8{++@5#16#12#4294967295}++@4#16#12$$@{rotr32} -|{++@4#16#12{++@4#16#0&{++@4#16#12{++@4#16#0 #16}++d#16#0&+{++d#16#0{++d#16#4#4294967295^#16#0$\N1$\N1$\N1#0]#230+b#1}++d#16a{+da[#230]#230#0", semantics: "RFC 8439 ChaCha20 20-round keystream block at arena[base..] -> arena[base+16]" },
];

const A0_PQC_LATTICE_KERNELS: &[KernelDef] = &[
    KernelDef { name: "kyber_mod_q", expected_eff: Eff::Pure, src: r"\N0$\N0?-a#3328a-a#3329-a*>*a#1290167#32#3329", semantics: "Exact x mod 3329 (NIST ML-KEM modulus) for x < 2^32" },
    KernelDef { name: "poly_add_q16", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1{c^#16#0$\N1$\N1$\N1#0]#230+b#1}+da$@{kyber_mod_q} +{+@5a{+@4a[#230]#230#0&>c#40#1048575&>b#20#1048575&a#1048575", semantics: "16-coeff poly add mod 3329 (a_idx|(b_idx<<20)|(out_idx<<40))" },
    KernelDef { name: "poly_sub_q16", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1{c^#16#0$\N1$\N1$\N1#0]#230+b#1}+da$@{kyber_mod_q} -+$@{kyber_mod_q} {+@5a#3329$@{kyber_mod_q} {+@4a[#230]#230#0&>c#40#1048575&>b#20#1048575&a#1048575", semantics: "16-coeff poly sub mod 3329 (a_idx|(b_idx<<20)|(out_idx<<40))" },
    KernelDef { name: "poly_mul_negacyclic16", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1{@4^#16#0$\N1$\N1$\N1$\N1#0]#230+c#1^#16#0$\N1$\N1$\N1$\N1$\N1#0]#231+d#1?-a#15}+@10a$@{kyber_mod_q} +{+@10ab}+@10-a#16$@{kyber_mod_q} -+{+@10-a#16#3329b+@4b$@{kyber_mod_q} *{+@10d{+@9a[#231]#231#0[#230]#230#0^#16#0$\N1$\N1#0]#230+[#230#1}+c[#230#0]#230#0&>c#40#1048575&>b#20#1048575&a#1048575", semantics: "Negacyclic Z_3329[X]/(X^16+1) poly mul (a_idx|(b_idx<<20)|(out_idx<<40))" },
    KernelDef { name: "lwe_enc_dec_bit", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1?-a#831#0?-#2497a#0#1$@{kyber_mod_q} -+a#3329b$@{kyber_mod_q} ++a[#0*&b#1#1664$@{kyber_mod_q} M#16#0#16", semantics: "Ring-LWE inner-product bit enc/dec check (arg=bit&1, mem[0]=err)" },
];

const A0_SEC_DEFENSE_KERNELS: &[KernelDef] = &[
    KernelDef { name: "sec_path_safe", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1?[#230#0[#232W#256#9223372036854775808$\N1$\N1?ab$\N1$\N1$\N1$\N1$\N1$\N1$\N1|+@8#1#9223372036854775808]#230+@7#1]#231@5?=[#231#46#0?=@4#46#0]#232#0?-d#126#0]#232#0?-#32c#0]#232#0?=b#58#0]#232#0?b?=a#47?=a#92#0]#232#0]#232#0#0&>{+@5>a#3*&a#7#8#255[#230]#232#1]#231#0]#230#0", semantics: "Path-traversal & control-byte guard -> 1 iff safe relative path" },
    KernelDef { name: "sec_entropy_score", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?c#0?-a#100a#100+*?-b#20b#20#3*a#10++[#231[#232+[#233[#234[#230W#256#9223372036854775808$\N1$\N1?ab$\N1$\N1$\N1$\N1$\N1$\N1|+@7#1#9223372036854775808]#230+@6#1?++?-@4#96#0?-#123@4#0#1?-@4#64#0?-#91@4#0#1?-@4#47#0?-#58@4#0#1]#234#1#0?-d#96#0?-#123d#0]#235#1?-c#47#0?-#58c#0]#233#1?-b#64#0?-#91b#0]#232#1?-a#96#0?-#123a#0]#231#1&>{+@7>a#3*&a#7#8#255[#230]#234#0]#233#0]#232#0]#231#0]#230#0", semantics: "Password/secret strength scorer (0..100)" },
    KernelDef { name: "sec_header_audit", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1[#231^c#0$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@4#1?=c#88#0$\N1$\N1#0?-+@4#14+@8#1??=&>{+@9>+@4#13#3*&+@4#13#7#8#255#101#0?=&>{+@9>+@4#12#3*&+@4#12#7#8#255#112#0?=&>{+@9>+@4#11#3*&+@4#11#7#8#255#121#0?=&>{+@9>+@4#10#3*&+@4#10#7#8#255#84#0?=&>{+@9>+@4#9#3*&+@4#9#7#8#255#45#0?=&>{+@9>+@4#8#3*&+@4#8#7#8#255#116#0?=&>{+@9>+@4#7#3*&+@4#7#7#8#255#110#0?=&>{+@9>+@4#6#3*&+@4#6#7#8#255#101#0?=&>{+@9>+@4#5#3*&+@4#5#7#8#255#116#0?=&>{+@9>+@4#4#3*&+@4#4#7#8#255#110#0?=&>{+@9>+@4#3#3*&+@4#3#7#8#255#111#0?=&>{+@9>+@4#2#3*&+@4#2#7#8#255#67#0?=&>{+@9>+@4#1#3*&+@4#1#7#8#255#45#0?=&>{+@9>+@4#0#3*&+@4#0#7#8#255#88#0#1#0]#231|[#231#8#0?-+d#15+@7#1??=&>{+@8>+d#14#3*&+d#14#7#8#255#115#0?=&>{+@8>+d#13#3*&+d#13#7#8#255#110#0?=&>{+@8>+d#12#3*&+d#12#7#8#255#111#0?=&>{+@8>+d#11#3*&+d#11#7#8#255#105#0?=&>{+@8>+d#10#3*&+d#10#7#8#255#116#0?=&>{+@8>+d#9#3*&+d#9#7#8#255#112#0?=&>{+@8>+d#8#3*&+d#8#7#8#255#79#0?=&>{+@8>+d#7#3*&+d#7#7#8#255#45#0?=&>{+@8>+d#6#3*&+d#6#7#8#255#101#0?=&>{+@8>+d#5#3*&+d#5#7#8#255#109#0?=&>{+@8>+d#4#3*&+d#4#7#8#255#97#0?=&>{+@8>+d#3#3*&+d#3#7#8#255#114#0?=&>{+@8>+d#2#3*&+d#2#7#8#255#70#0?=&>{+@8>+d#1#3*&+d#1#7#8#255#45#0?=&>{+@8>+d#0#3*&+d#0#7#8#255#88#0#1#0]#231|[#231#4#0?=b#67#0?-+c#16+@6#1??=&>{+@7>+c#15#3*&+c#15#7#8#255#121#0?=&>{+@7>+c#14#3*&+c#14#7#8#255#116#0?=&>{+@7>+c#13#3*&+c#13#7#8#255#105#0?=&>{+@7>+c#12#3*&+c#12#7#8#255#114#0?=&>{+@7>+c#11#3*&+c#11#7#8#255#117#0?=&>{+@7>+c#10#3*&+c#10#7#8#255#99#0?=&>{+@7>+c#9#3*&+c#9#7#8#255#101#0?=&>{+@7>+c#8#3*&+c#8#7#8#255#83#0?=&>{+@7>+c#7#3*&+c#7#7#8#255#45#0?=&>{+@7>+c#6#3*&+c#6#7#8#255#116#0?=&>{+@7>+c#5#3*&+c#5#7#8#255#110#0?=&>{+@7>+c#4#3*&+c#4#7#8#255#101#0?=&>{+@7>+c#3#3*&+c#3#7#8#255#116#0?=&>{+@7>+c#2#3*&+c#2#7#8#255#110#0?=&>{+@7>+c#1#3*&+c#1#7#8#255#111#0?=&>{+@7>+c#0#3*&+c#0#7#8#255#67#0#1#0]#231|[#231#2#0?=a#83#0?-+b#16+@5#1??=&>{+@6>+b#15#3*&+b#15#7#8#255#116#0?=&>{+@6>+b#14#3*&+b#14#7#8#255#114#0?=&>{+@6>+b#13#3*&+b#13#7#8#255#111#0?=&>{+@6>+b#12#3*&+b#12#7#8#255#112#0?=&>{+@6>+b#11#3*&+b#11#7#8#255#115#0?=&>{+@6>+b#10#3*&+b#10#7#8#255#110#0?=&>{+@6>+b#9#3*&+b#9#7#8#255#97#0?=&>{+@6>+b#8#3*&+b#8#7#8#255#114#0?=&>{+@6>+b#7#3*&+b#7#7#8#255#84#0?=&>{+@6>+b#6#3*&+b#6#7#8#255#45#0?=&>{+@6>+b#5#3*&+b#5#7#8#255#116#0?=&>{+@6>+b#4#3*&+b#4#7#8#255#99#0?=&>{+@6>+b#3#3*&+b#3#7#8#255#105#0?=&>{+@6>+b#2#3*&+b#2#7#8#255#114#0?=&>{+@6>+b#1#3*&+b#1#7#8#255#116#0?=&>{+@6>+b#0#3*&+b#0#7#8#255#83#0#1#0]#231|[#231#1#0&>{+@5>a#3*&a#7#8#255[#230]#231#0]#230#0&>b#20#65535&a#1048575", semantics: "HTTP security-header 4-bit compliance mask (hdr_idx|(hdr_len<<20))" },
    KernelDef { name: "sec_sqli_scan", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1[#232W#256#9223372036854775808$\N1$\N1?ab$\N1$\N1$\N1$\N1$\N1$\N1$\N1|+@8#1#9223372036854775808]#230+@7#1]#231@5?=[#231#42#0?=@4#47#0]#232#1?=[#231#47#0?=d#42#0]#232#1?=[#231#45#0?=c#45#0]#232#1?=b#59#0]#232#1?=a#39#0]#232#1&>{+@5>a#3*&a#7#8#255[#230]#232#0]#231#0]#230#0", semantics: "Defensive SQLi/control pattern scanner -> 1 iff suspicious" },
    KernelDef { name: "sec_burst_guard", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1?-a[#8#0#1^#8#0$\N1$\N1+c[b]#230+a#1[#230]#230#0]a+[a#1&a#7", semantics: "Sliding-window rate guard in mem[0..8] vs mem[8] -> 1 iff blocked" },
    KernelDef { name: "sec_verify_mac_ct", expected_eff: Eff::State, src: r"\N1$\N1$@{ct_eq_arena} ||[#1*[#2#1048576#8796093022208$@{hmac_sha256_short} a", semantics: "Constant-time HMAC-SHA256 verifier (mem[1]=tmp, mem[2]=expected)" },
];


const A0_FORENSICS_KERNELS: &[KernelDef] = &[
    KernelDef { name: "ipv4_parse_hdr", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1?=b#4#0?-a#19#0$\N1$\N1||&>{+@5>#9#3*&#9#7#8#255*&>{+@5>#8#3*&#8#7#8#255#256|*|*&>{+@5>#2#3*&#2#7#8#255#256&>{+@5>#3#3*&#3#7#8#255#65536*c#4294967296]#1||*&>{+@4>#16#3*&#16#7#8#255#16777216*&>{+@4>#17#3*&#17#7#8#255#65536|*&>{+@4>#18#3*&#18#7#8#255#256&>{+@4>#19#3*&#19#7#8#255]#0||*&>{+d>#12#3*&#12#7#8#255#16777216*&>{+d>#13#3*&#13#7#8#255#65536|*&>{+d>#14#3*&#14#7#8#255#256&>{+d>#15#3*&#15#7#8#255*&b#15#4>a#4&>{+a>#0#3*&#0#7#8#255", semantics: "Parse IPv4 header at arena[pkt..]; mem[0]=src_ip, mem[1]=dst_ip; returns proto|(ttl<<8)|(len<<16)|(ihl<<32)" },
    KernelDef { name: "tcp_parse_flags", expected_eff: Eff::State, src: r"\N1|||*&>{+a>#0#3*&#0#7#8#255#256&>{+a>#1#3*&#1#7#8#255*|*&>{+a>#2#3*&#2#7#8#255#256&>{+a>#3#3*&#3#7#8#255#65536|*&>{+a>#13#3*&#13#7#8#255#4294967296**>&>{+a>#12#3*&#12#7#8#255#4#4#1099511627776", semantics: "Parse TCP header at arena[tcp..]; returns sport|(dport<<16)|(flags<<32)|(doff<<40)" },
    KernelDef { name: "pkt_anomaly_score", expected_eff: Eff::Pure, src: r"\N0\N0$\N0$\N0$\N0||?@4#1?-c#19#1#0?b#2#0||?a#4#0?=&a#41#41#0#8|?=&a#3#3#0#16?=&a#6#6#0#32&>c#32#255&>c#8#255&>b#32#255", semantics: "Defensive anomaly bitmask over (ipv4_meta, tcp_meta)" },
    KernelDef { name: "log_http_status", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1[#231^c#0$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@4#1?[#231?-+d#12+@7#1??=&>{+@8>+d#6#3*&+d#6#7#8#255#46#0?=&>{+@8>+d#5#3*&+d#5#7#8#255#49#0?=&>{+@8>+d#4#3*&+d#4#7#8#255#47#0?=&>{+@8>+d#3#3*&+d#3#7#8#255#80#0?=&>{+@8>+d#2#3*&+d#2#7#8#255#84#0?=&>{+@8>+d#1#3*&+d#1#7#8#255#84#0?=&>{+@8>+d#0#3*&+d#0#7#8#255#72#0#1#0?=&>{+@8>+d#8#3*&+d#8#7#8#255#32#0?*?-c#47#0?-#58c#0#1*?-b#47#0?-#58b#0#1?-a#47#0?-#58a#0#1#0]#231++*-c#48#100*-b#48#10-a#48#0#0&>{+@7>+c#11#3*&+c#11#7#8#255&>{+@6>+b#10#3*&+b#10#7#8#255&>{+@5>+a#9#3*&+a#9#7#8#255[#230]#231#0]#230#0&>b#20#65535&a#1048575", semantics: "Scan access-log line for HTTP/1.x status (100..599) or 0" },
    KernelDef { name: "flow_hash64", expected_eff: Eff::Pure, src: r"\N0\N0$@{hash_mix64} -|b*a#2654435761&b*a#2654435761", semantics: "64-bit 5-tuple flow hash via hash_mix64" },
    KernelDef { name: "pcap_magic_check", expected_eff: Eff::State, src: r"\N1$\N1?=a#2712847316?=a#3569595041?=a#2712812621?=a#168627466#0#4#3#2#1&{a#4294967295", semantics: "PCAP/PCAPNG magic check (1=LE, 2=BE, 3=nano, 4=PCAPNG, 0=invalid)" },
];

const A0_CONFIG_AUDIT_KERNELS: &[KernelDef] = &[
    KernelDef { name: "audit_secret_prefix", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1[#231^c#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@5#1?=d#45#0?-+@4#10+@8#1??=&>{+@9>+@4#9#3*&+@4#9#7#8#255#78#0?=&>{+@9>+@4#8#3*&+@4#8#7#8#255#73#0?=&>{+@9>+@4#7#3*&+@4#7#7#8#255#71#0?=&>{+@9>+@4#6#3*&+@4#6#7#8#255#69#0?=&>{+@9>+@4#5#3*&+@4#5#7#8#255#66#0?=&>{+@9>+@4#4#3*&+@4#4#7#8#255#45#0?=&>{+@9>+@4#3#3*&+@4#3#7#8#255#45#0?=&>{+@9>+@4#2#3*&+@4#2#7#8#255#45#0?=&>{+@9>+@4#1#3*&+@4#1#7#8#255#45#0?=&>{+@9>+@4#0#3*&+@4#0#7#8#255#45#0#1#0]#231|[#231#16#0?=c#115#0?-+d#3+@7#1??=&>{+@8>+d#2#3*&+d#2#7#8#255#45#0?=&>{+@8>+d#1#3*&+d#1#7#8#255#107#0?=&>{+@8>+d#0#3*&+d#0#7#8#255#115#0#1#0]#231|[#231#4#0?=b#103#0?-+c#4+@6#1??=&>{+@7>+c#3#3*&+c#3#7#8#255#95#0?=&>{+@7>+c#2#3*&+c#2#7#8#255#112#0?=&>{+@7>+c#1#3*&+c#1#7#8#255#104#0?=&>{+@7>+c#0#3*&+c#0#7#8#255#103#0#1#0]#231|[#231#2#0?=a#65#0$\N1$\N1#0?-+c#4+@6#1??=&>{+@7>+c#3#3*&+c#3#7#8#255#97#0?=&>{+@7>+c#2#3*&+c#2#7#8#255#122#0?=&>{+@7>+c#1#3*&+c#1#7#8#255#73#0?=&>{+@7>+c#0#3*&+c#0#7#8#255#65#0#1#0]#231|[#231#8#0?-+b#4+@5#1??=&>{+@6>+b#3#3*&+b#3#7#8#255#65#0?=&>{+@6>+b#2#3*&+b#2#7#8#255#73#0?=&>{+@6>+b#1#3*&+b#1#7#8#255#75#0?=&>{+@6>+b#0#3*&+b#0#7#8#255#65#0#1#0]#231|[#231#1#0&>{+@5>a#3*&a#7#8#255[#230]#231#0]#230#0&>b#20#65535&a#1048575", semantics: "5-bit secret prefix mask (AKIA, ghp_, sk-, AIza, -----BEGIN)" },
    KernelDef { name: "audit_high_entropy_run", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1[#236^@7#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@6#1?||dc|ba$\N1$\N1$\N1$\N1$\N1#0]#235#0]#234#0]#233#0]#232#0]#231#0$\N1$\N1$\N1$\N1$\N1$\N1#0?-[#231#19#0?-++[#232[#233+[#234[#235#2#0]#236#1]#235|[#235@4]#234|[#234@4]#233|[#233@4]#232|[#232@4]#231+[#231#1||=d#43=d#45||=d#47=d#61=d#95?-c#47#0?-#58c#0#1?-b#64#0?-#91b#0#1?-a#96#0?-#123a#0#1&>{+@10>a#3*&a#7#8#255[#230]#236#0]#235#0]#234#0]#233#0]#232#0]#231#0]#230#0&>b#20#65535&a#1048575", semantics: "Detects >=20-byte token run with >=3 char classes -> 1 or 0" },
    KernelDef { name: "audit_file_sha256", expected_eff: Eff::Agent, src: r"\N2$\N2$\N2$\N2$\N2$\N2?a$@{sha256_msg} ||d*&b#63#1048576*c#4294967296*a#72057594037927936&>a#56#255$@{ext_file_read} ||c*b#65536#236223201280&>c#32#65535&>b#16#65535&a#65535", semantics: "Read <=55B file via ext_file_read (--allow-fs) + sha256_msg into arena[out..]" },
    KernelDef { name: "audit_fim_verify", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$@{ct_eq_arena} ||[#1*b#1048576#8796093022208$@{sha256_msg} ||c*b#1048576*[#1#4294967296&>c#32#1048575&>b#20#4095&a#1048575", semantics: "Constant-time SHA-256 FIM check (mem[1]=tmp) -> 1 iff intact" },
    KernelDef { name: "audit_url_allowlist", expected_eff: Eff::State, src: r"\N1|?=&>{+a>+#0#7#3*&+#0#7#7#8#255#47#0?=&>{+a>+#0#6#3*&+#0#6#7#8#255#47#0?=&>{+a>+#0#5#3*&+#0#5#7#8#255#58#0?=&>{+a>+#0#4#3*&+#0#4#7#8#255#115#0?=&>{+a>+#0#3#3*&+#0#3#7#8#255#112#0?=&>{+a>+#0#2#3*&+#0#2#7#8#255#116#0?=&>{+a>+#0#1#3*&+#0#1#7#8#255#116#0?=&>{+a>+#0#0#3*&+#0#0#7#8#255#104#0#1|?=&>{+a>+#0#15#3*&+#0#15#7#8#255#49#0?=&>{+a>+#0#14#3*&+#0#14#7#8#255#46#0?=&>{+a>+#0#13#3*&+#0#13#7#8#255#48#0?=&>{+a>+#0#12#3*&+#0#12#7#8#255#46#0?=&>{+a>+#0#11#3*&+#0#11#7#8#255#48#0?=&>{+a>+#0#10#3*&+#0#10#7#8#255#46#0?=&>{+a>+#0#9#3*&+#0#9#7#8#255#55#0?=&>{+a>+#0#8#3*&+#0#8#7#8#255#50#0?=&>{+a>+#0#7#3*&+#0#7#7#8#255#49#0?=&>{+a>+#0#6#3*&+#0#6#7#8#255#47#0?=&>{+a>+#0#5#3*&+#0#5#7#8#255#47#0?=&>{+a>+#0#4#3*&+#0#4#7#8#255#58#0?=&>{+a>+#0#3#3*&+#0#3#7#8#255#112#0?=&>{+a>+#0#2#3*&+#0#2#7#8#255#116#0?=&>{+a>+#0#1#3*&+#0#1#7#8#255#116#0?=&>{+a>+#0#0#3*&+#0#0#7#8#255#104#0#1?=&>{+a>+#0#15#3*&+#0#15#7#8#255#116#0?=&>{+a>+#0#14#3*&+#0#14#7#8#255#115#0?=&>{+a>+#0#13#3*&+#0#13#7#8#255#111#0?=&>{+a>+#0#12#3*&+#0#12#7#8#255#104#0?=&>{+a>+#0#11#3*&+#0#11#7#8#255#108#0?=&>{+a>+#0#10#3*&+#0#10#7#8#255#97#0?=&>{+a>+#0#9#3*&+#0#9#7#8#255#99#0?=&>{+a>+#0#8#3*&+#0#8#7#8#255#111#0?=&>{+a>+#0#7#3*&+#0#7#7#8#255#108#0?=&>{+a>+#0#6#3*&+#0#6#7#8#255#47#0?=&>{+a>+#0#5#3*&+#0#5#7#8#255#47#0?=&>{+a>+#0#4#3*&+#0#4#7#8#255#58#0?=&>{+a>+#0#3#3*&+#0#3#7#8#255#112#0?=&>{+a>+#0#2#3*&+#0#2#7#8#255#116#0?=&>{+a>+#0#1#3*&+#0#1#7#8#255#116#0?=&>{+a>+#0#0#3*&+#0#0#7#8#255#104#0#1", semantics: "1 iff URL starts with https://, http://127.0.0.1, or http://localhost" },
    KernelDef { name: "audit_cfg_risk_score", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1?-a#100a#100++cba?$@{sec_sqli_scan} c#0#15?$@{audit_high_entropy_run} c#0#25?$@{audit_secret_prefix} b#0#60&a#1048575", semantics: "Composite config risk score 0..100 (secret_prefix + entropy_run + sqli_scan)" },
];


const A0_AUDIO_KERNELS: &[KernelDef] = &[
    KernelDef { name: "audio_osc_wave", expected_eff: Eff::Pure, src: r"\N0\N0$\N0$\N0?a?-b#127#49152#16384?-a#1+#16384*b#128?-a#2?-b#127+#16384*b#256-#49152*-b#128#256$\N0$\N0?-d#127+#32768a-#32768a**a-#128a#4&b#127&b#3&b#255", semantics: "Multi-waveform oscillator (phase8, wave_type 0=sq,1=saw,2=tri,3=sine) -> [16384..49152]" },
    KernelDef { name: "audio_adsr_env", expected_eff: Eff::Pure, src: r"\N0\N0$\N0$\N0$\N0$\N0$\N0?-@6-@4#1$\N0?a#0&^#24&*@7#256#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215@4?-@6-+@4d#1-#256$\N0?a#0&^#24&*-@7@5-#256d#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215d?-@6-b#1c?-@6-+ba#1-c$\N0?a#0&^#24&*-@7cd#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215a#0&>@4#40#255&>d#24#65535&>c#16#255&>b#8#255&a#255", semantics: "ADSR envelope (tick, atk|(dec<<8)|(sus<<16)|(rel_start<<24)|(rel<<40)) -> 0..256 Q8" },
    KernelDef { name: "audio_lpf_q8", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1b]#0a>+*[#0-#256a*ba#8&>b#16#255&a#65535", semantics: "1-pole Q8 low-pass filter (sample16|(alpha8<<16)), state in mem[0]" },
    KernelDef { name: "audio_gen_buf", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1@4^d#0$\N1$\N1$\N1#0]#230+b#1}+@6a$$@{audio_osc_wave} &*a@4#255 d[#230]#230#0&>d#48#3&>c#36#4095?-&>b#20#65535#4096&>b#20#65535#4096&a#1048575", semantics: "Generate n_samples into arena[out_idx..] via audio_osc_wave" },
    KernelDef { name: "audio_dft16_bin", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1>+*bb*aa#8$$@{abs_diff} [#233 [#234$$@{abs_diff} [#231 [#232^#16#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@5#1$\N1?-a#255$\N1$\N1$\N1#0]#234+[#234*@5b]#233+[#233*da-#256a$\N1$\N1$\N1#0]#234+[#234*@4b]#233+[#233*@4a-a#256[+#210&+*@27@4#12#15$\N1?-a#255$\N1$\N1$\N1#0]#232+[#232*@4b]#231+[#231*ca-#256a$\N1$\N1$\N1#0]#232+[#232*db]#231+[#231*da-a#256[+#210&*@26d#15-#32768b-a#32768{+@24a[#230]#234#0]#233#0]#232#0]#231#0]#230#0]#225#493]#224#437]#223#354]#222#256]#221#158]#220#75]#219#19]#218#0]#217#19]#216#75]#215#158]#214#256]#213#354]#212#437]#211#493]#210#512&>b#20#7&a#1048575", semantics: "16-point Q8 DFT magnitude power for bin k (buf_idx|(k<<20))" },
    KernelDef { name: "audio_spec16_peak", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1[#235^#7#0$\N1$\N1$\N1$\N1$\N1#0]#237+d#1?-b[#236#0$\N1$\N1#0]#235d]#236b}+@6ba$@{audio_dft16_bin} |@6*a#1048576[#237]#237#1]#236#0]#235#1&>b#20#1048575&a#1048575", semantics: "Dominant frequency bin 1..7 over 16 samples, stores spectrum at arena[out..]" },
    KernelDef { name: "wave2d_dft4x4", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1+*bb*aa$$@{abs_diff} [#233 [#234$$@{abs_diff} [#231 [#232^#16#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@5#1?b]#231+[#231a?-b#1]#234+[#234a?-b#2]#232+[#232a]#233+[#233a{+@12d&+*@10b*@9a#3>b#2&a#3[#230]#234#0]#233#0]#232#0]#231#0]#230#0&>c#24#3&>b#20#3&a#1048575", semantics: "Exact 4x4 2D wave-to-frequency DFT energy at (u, v) (grid|(u<<20)|(v<<24))" },
];

const A0_PHYSICS2D_KERNELS: &[KernelDef] = &[
    KernelDef { name: "phys2d_step_body", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1@5}+@15#3d}+@14#2@8}+@13#1c}@12@4?b@4?-@4#32768@4-#32768>*-@4#32768@7#8?ab@5?-a-@4#1#0#1-+{+@8#1b#32768-+{@7b#32768?-+{+@6#3@4#32767-#32768>*-#32768+{+@6#3@4d#8+#32768>*-+{+@6#3@4#32768d#8?-{+@5#2#32767-#32768>*-#32768{+@5#2c#8+#32768>*-{+@5#2#32768c#8{+d#3{+c#2{+b#1{a&>b#20#1048575&a#1048575", semantics: "Configurable 2D rigid body step (body_idx|(world_idx<<20)) -> y" },
    KernelDef { name: "phys2d_aabb_hit", expected_eff: Eff::State, src: r"\N1$\N1$\N1?-+{a{+a#2{b#0?-+{b{+b#2{a#0?-+{+a#1{+a#3{+b#1#0?-+{+b#1{+b#3{+a#1#0#1&>b#20#1048575&a#1048575", semantics: "2D AABB overlap test (boxA_idx|(boxB_idx<<20)) -> 1 or 0" },
    KernelDef { name: "phys2d_dist_sq", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1+*bb*aa$$@{abs_diff} {+c#1 {+b#1$$@{abs_diff} {b {a&>b#20#1048575&a#1048575", semantics: "2D squared Euclidean distance (pA_idx|(pB_idx<<20))" },
    KernelDef { name: "phys2d_circle_hit", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1?-b*aa#1#0+{+c#2{+b#2$@{phys2d_dist_sq} c&>b#20#1048575&a#1048575", semantics: "2D circle collision test (cA_idx|(cB_idx<<20)) -> 1 or 0" },
    KernelDef { name: "phys2d_elastic_1d", expected_eff: Eff::Pure, src: r"\N0\N0$\N0$\N0$\N0$\N0|&b#65535*&a#65535#65536?-c#32767-#32768>*-#32768cd#8+#32768>*-c#32768d#8?-a#32767-#32768>*-#32768ac#8+#32768>*-a#32768c#8&>c#16#65535&b#65535", semantics: "Equal-mass 1D elastic collision with restitution_q8 -> packed vA|(vB<<16)" },
    KernelDef { name: "phys2d_ray_aabb", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1W#16#9223372036854775808$\N1$\N1$\N1$\N1$\N1??-d-b#1#0?-+b{+@8#2d#0?-c-a#1#0?-+a{+@8#3c#0#1$\N1#9223372036854775808]#230+@4#1@4{+@7#1{@6-+{+@6#1*b{+@6#3*b#32768-+{@5*a{+@5#2*a#32768[#230]#231#0]#230#1&>b#20#1048575&a#1048575", semantics: "16-step 2D ray-vs-AABB early-exit march -> hit step 1..16 or 0" },
];

const A0_PHYSICS3D_KERNELS: &[KernelDef] = &[
    KernelDef { name: "phys3d_step_body", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1@7}+@19#5@11}+@18#4@4}+@17#3@11}+@16#2@5}+@15#1c}@14@5?b@6?-@6#32768@6-#32768>*-@6#32768@9#8?ac@7?-b-@6#1#0#1-+{+@10#2c#32768-+{+@9#1c#32768-+{@8c#32768?-{+@7#5#32767-#32768>*-#32768{+@7#5@4#8+#32768>*-{+@7#5#32768@4#8?-+{+@6#4@4#32767-#32768>*-#32768+{+@6#4@4d#8+#32768>*-+{+@6#4@4#32768d#8?-{+@5#3#32767-#32768>*-#32768{+@5#3c#8+#32768>*-{+@5#3#32768c#8{+d#3{+c#2{+b#1{a&>b#20#1048575&a#1048575", semantics: "Configurable 3D rigid body step (body3_idx|(world_idx<<20)) -> y" },
    KernelDef { name: "phys3d_dot_dist_sq", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1+$@{phys2d_dist_sq} d*aa$$@{abs_diff} {+b#2 {+a#2&>b#20#1048575&a#1048575", semantics: "3D squared Euclidean distance composing phys2d_dist_sq + dz^2" },
    KernelDef { name: "phys3d_sphere_hit", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1?-b*aa#1#0+{+c#3{+b#3$@{phys3d_dot_dist_sq} c&>b#20#1048575&a#1048575", semantics: "3D sphere collision test (sA_idx|(sB_idx<<20)) -> 1 or 0" },
    KernelDef { name: "phys3d_aabb_hit", expected_eff: Eff::State, src: r"\N1$\N1$\N1?-+{a{+a#3{b#0?-+{b{+b#3{a#0?-+{+a#1{+a#4{+b#1#0?-+{+b#1{+b#4{+a#1#0?-+{+a#2{+a#5{+b#2#0?-+{+b#2{+b#5{+a#2#0#1&>b#20#1048575&a#1048575", semantics: "3D AABB 3-axis overlap test (bA_idx|(bB_idx<<20)) -> 1 or 0" },
    KernelDef { name: "phys3d_cross_q8", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1{@9}+@8#2?-+*@7d*#32768+@4@6+*@6@4*#32768+d@7-#32768>-+*@6@4*#32768+d@7+*@7d*#32768+@4@6#8+#32768>-+*@7d*#32768+@4@6+*@6@4*#32768+d@7#8}+@7#1?-+*@4d*#32768+b@6+*@6b*#32768+d@4-#32768>-+*@6b*#32768+d@4+*@4d*#32768+b@6#8+#32768>-+*@4d*#32768+b@6+*@6b*#32768+d@4#8}@6?-+*@4a*#32768+bd+*db*#32768+a@4-#32768>-+*db*#32768+a@4+*@4a*#32768+bd#8+#32768>-+*@4a*#32768+bd+*db*#32768+a@4#8{+@6#2{+@5#1{@4{+@4#2{+d#1{c&>c#40#1048575&>b#20#1048575&a#1048575", semantics: "Biased Q8 3D cross product A x B -> arena[out..out+3]" },
    KernelDef { name: "phys3d_project_2d", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1|&b#65535*&a#65535#65536?-@7#32767+d$\N0?a#0&^#24&*-#32768@8@6#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215b-d$\N0?a#0&^#24&*-@8#32768@6#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215b?-@7#32767-d$\N0?a#0&^#24&*-#32768@8@5#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215a+d$\N0?a#0&^#24&*-@8#32768@5#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215a?-+@4a#32768#1-+@4a#32768{+@6#3{+@5#2{+@4#1{d{+d#2{+c#1{b&>b#20#1048575&a#1048575", semantics: "3D-to-2D perspective projection (pt3_idx|(cam_idx<<20)) -> sx|(sy<<16)" },
];







const A0_COMPRESS_KERNELS: &[KernelDef] = &[
    KernelDef { name: "rle_compress_arena", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1[#231W+d#1#9223372036854775808$\N1?-a-@5#1$\N1$\N1$\N1$\N1$\N1$\N1#9223372036854775808]#230+@5[#232]#231+[#231#1}+@7[#231|*[#232#281474976710656cW#65535#9223372036854775808$\N1?-a-@9#1?=&{+@10a#281474976710655d#0$\N1#9223372036854775808]#232+[#232#1#0+d[#232]#232#1&{+@6a#281474976710655#0[#230]#231#0]#230#0&>c#36#1048575&>b#20#65535&a#1048575", semantics: "RLE encode words (src|(len<<20)|(dst<<36)) -> n_pairs" },
    KernelDef { name: "rle_decompress_arena", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1[#231^d#0$\N1$\N1$\N1$\N1$\N1#0]#230+[#230#1^b#0$\N1$\N1#0]#231+[#231#1}+@7[#231b&b#281474976710655&>a#48#65535{+@5[#230]#231#0]#230#0&>c#36#1048575&>b#20#65535&a#1048575", semantics: "RLE decode pairs (src|(n_pairs<<20)|(dst<<36)) -> restored_len" },
    KernelDef { name: "lz_compress_arena", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1[#231W+d#1#9223372036854775808$\N1?-a-@5#1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#9223372036854775808]#231+[#231#1?-[#233#1$\N1$\N1#0]#230+@6#1}+@9[#231*{+@11@5#2$\N1$\N1#0]#230+@6[#233}+@9[#231||#1*[#232#2*[#233#131072^d#0$\N1$\N1$\N1$\N1$\N1$\N1#0]#234+@4#1?-[#235[#233#0$\N1$\N1#0]#232@4]#233[#235Wb#9223372036854775808$\N1?-a-d#1?={+@16+@10a{+@16-+@10a@4#0$\N1#9223372036854775808]#235+a#1#0[#235]#235#0?--@11@6#31-@11@6#31[#234]#234#1]#233#1]#232#0?-a#32a#32#0[#230]#231#0]#230#0&>c#36#1048575&>b#20#65535&a#1048575", semantics: "Sliding-window LZ77 compressor (32-word window) -> n_tokens" },
    KernelDef { name: "lz_decompress_arena", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1[#231^d#0$\N1$\N1$\N1#0]#230+[#230#1?&a#1$\N1$\N1#0]#231+[#231#1}+@4[#231>a#1$\N1$\N1^a#0$\N1$\N1#0]#231+[#231#1}+@7[#231{-+@7[#231c&>b#17#65535&>a#1#65535{+@5[#230]#231#0]#230#0&>c#36#1048575&>b#20#65535&a#1048575", semantics: "Bit-exact LZ77 decompressor -> restored_len" },
    KernelDef { name: "compress_verify_rt", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?=b@5#0$@{ct_eq_arena} ||@6*d#1048576*@5#1099511627776]#0b$@{lz_decompress_arena} ||c*a#1048576*b#68719476736$@{lz_compress_arena} @4++ab#16&>c#36#1048575&>b#20#65535&a#1048575", semantics: "LZ77 compress->decompress->ct_eq_arena round-trip proof (mem[0]=ntok)" },
];

const A0_DB_KERNELS: &[KernelDef] = &[
    KernelDef { name: "db_insert_row", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1+@6#1}@6+@5#1}+d#3[#3}+c#2[#2}+b#1[#1}a[#0++b#1*a#4{a", semantics: "Insert 4-word row mem[0..4] into table at arena[tbl..] -> new_count" },
    KernelDef { name: "db_find_by_id", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1[#231Wc#9223372036854775808$\N1$\N1?={a@6$\N1#9223372036854775808]#230+b#1$\N1$\N1$\N1$\N1#0]#231+@4#1]#3{+c#3]#2{+b#2]#1{+a#1++@6#1*a#4[#230]#231#0]#230#0{b>b#20&a#1048575", semantics: "Find row by id (tbl|(id<<20)), loads col1..3 into mem[1..4], returns r+1 or 0" },
    KernelDef { name: "db_filter_gt", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1[#231^c#0$\N1$\N1$\N1$\N1#0]#230+c#1?-{+a#1@6#0$\N1$\N1#0]#231+[#231#1}+@7[#231{a++@7#1*a#4[#230]#231#0]#230#0{c>c#40&>b#20#1048575&a#1048575", semantics: "Filter col1 > thresh (tbl|(out<<20)|(thresh<<40)) -> match_count" },
    KernelDef { name: "db_agg_col1", expected_eff: Eff::State, src: r"\N1$\N1?a$\N1$\N1#0]#2#0]#1#0$\N1$\N1$\N1$\N1$\N1[#231^@4#0$\N1$\N1$\N1$\N1$\N1$\N1#0]#230+@4#1?-c[#2#0]#2c?-[#1b#0]#1b]#231+[#231a{++@7#2*a#4[#230]#2{+@4#2]#1{+d#2]#231#0]#230#0{a", semantics: "Compute SUM(col1), MIN(col1)->mem[1], MAX(col1)->mem[2]" },
    KernelDef { name: "db_sort_by_col1", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1c^b#0$\N1$\N1$\N1$\N1#0]#230+c#1^--@4b#1#0$\N1$\N1$\N1$\N1$\N1#0]#231+d#1?-{+b#1{+a#1#0$\N1$\N1$\N1$\N1#0$\N1$\N1$\N1#0}+@5#3b}+@5#3{+@4#3{+@4#3$\N1$\N1$\N1#0}+@4#2b}+@4#2{+d#2{+d#2$\N1$\N1$\N1#0}+d#1b}+d#1{+c#1{+c#1$\N1$\N1$\N1#0}+c#0b}+c#0{+b#0{+b#0++@8#1*b#4++@7#1*d#4[#231]#231+a#1[#230]#230#0{a", semantics: "In-place ascending sort of 4-word rows by col1 -> row_count" },
    KernelDef { name: "db_delete_by_id", expected_eff: Eff::State, src: r"\N1$\N1$\N1?a#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#1}@9@6}+@4#3{+d#3}+d#2{+c#2}+c#1{+b#1}b{a++@4#1*b#4++d#1*b#4-{c#1-a#1$@{db_find_by_id} b&a#1048575", semantics: "Swap-remove row by id -> 1 if deleted else 0" },
];

const A0_VISION_KERNELS: &[KernelDef] = &[
    KernelDef { name: "cv_blur3x3", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1{+@6+*>@4#1@5>@5#1^-d#2#0$\N1$\N1$\N1$\N1#0]#230+c#1^-@7#2#0$\N1$\N1$\N1$\N1#0]#231+c#1}+@11+*@4@10b>a#4+++{+@11+*-d#1@9-a#1*{+@11+*-d#1@9a#2+{+@11+*-d#1@9+a#1*{+@11+*d@9-a#1#2++*{+@11+*d@9a#4*{+@11+*d@9+a#1#2+{+@11+*+d#1@9-a#1+*{+@11+*+d#1@9a#2{+@11+*+d#1@9+a#1[#231]#231#1[#230]#230#1^*cb#0$\N1$\N1$\N1#0]#230+b#1}+@5a{+@6a[#230]#230#0?[#249#16[#249?[#248#16[#248&>b#20#1048575&a#1048575", semantics: "3x3 Gaussian blur over WxH arena image (mem[248]=W, mem[249]=H)" },
    KernelDef { name: "cv_sobel_edge", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1[#232^-@4#2#0$\N1$\N1$\N1$\N1#0]#230+c#1^-@8#2#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0]#231+@5#1?-b[#232#0]#232b}+@14+*@6@13da?->+ba#2#255>+ba#2#255$$@{abs_diff} ++{+@13+*+@4#1@11-b#1*{+@13+*+@4#1@11b#2{+@13+*+@4#1@11+b#1 ++{+@13+*-@4#1@11-b#1*{+@13+*-@4#1@11b#2{+@13+*-@4#1@11+b#1$$@{abs_diff} ++{+@12+*-d#1@10+a#1*{+@12+*d@10+a#1#2{+@12+*+d#1@10+a#1 ++{+@12+*-d#1@10-a#1*{+@12+*d@10-a#1#2{+@12+*+d#1@10-a#1[#231]#231#1[#230]#230#1^*dc#0$\N1$\N1#0]#230+[#230#1}+@5[#230#0]#232#0]#230#0?[#249#16[#249?[#248#16[#248&>b#20#1048575&a#1048575", semantics: "3x3 Sobel edge magnitude -> max_edge" },
    KernelDef { name: "cv_threshold_bin", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1[#231^*dc#0$\N1$\N1$\N1#0]#230+b#1?-{+@8a-@6#1}+@7a#0$\N1$\N1#0]#231+[#231#1}+@7a#255[#230]#231#0]#230#0?[#249#16[#249?[#248#16[#248&>c#40#255&>b#20#1048575&a#1048575", semantics: "Binary threshold >= thresh -> 255/0, returns fg_count" },
    KernelDef { name: "cv_corner_score", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1>*[#232[#233#12^#3#0$\N1$\N1$\N1$\N1#0]#230+[#230#1^#3#0$\N1$\N1$\N1$\N1$\N1$\N1#0]#231+[#231#1]#233+[#233*bb]#232+[#232*bb$$@{abs_diff} {+@13+*+@4#1@10b {+@13+*-@4#1@10b$$@{abs_diff} {+@12+*d@9+a#1 {+@12+*d@9-a#1-+@10[#231#1]#231#0-+@6[#230#1]#233#0]#232#0]#230#0?[#249#16[#249?[#248#16[#248&>c#32#4095&>b#20#4095&a#1048575", semantics: "Harris-style gradient corner response at (x, y)" },
    KernelDef { name: "cv_blob_bbox", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?[#0#0$\N1$\N1$\N1$\N1$\N1||[#231*[#232#4096|*+-[#233[#231#1#16777216*+-[#234[#232#1#68719476736]#2$\N0?a#0&^#24&c#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215d]#1$\N0?a#0&^#24&c#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215c[#236[#235[#0^@8#0$\N1$\N1$\N1$\N1#0]#230+c#1^@12#0$\N1$\N1$\N1#0]#237+b#1?-{+@16+*d@14a-@15#1#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0?-@9[#234#0]#234@9?-@5[#233#0]#233@5?-[#232@7#0]#232@7?-[#231d#0]#231d]#236+[#236@5]#235+[#235b]#0+[#0#1[#237]#237#0[#230]#230#0]#236#0]#235#0]#234#0]#233#0]#232#4095]#231#4095]#0#0?[#249#16[#249?[#248#16[#248&>b#20#255&a#1048575", semantics: "Tight blob box48 + area(mem[0]) + centroid(mem[1],mem[2])" },
    KernelDef { name: "cv_template_sad4", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1||[#232*[#233#65536*[#234#4294967296^-@4#3#0$\N1$\N1$\N1$\N1#0]#230+c#1^-@8#3#0$\N1$\N1$\N1$\N1$\N1$\N1#0]#231+@4#1?-[#234[#235#0$\N1$\N1$\N1#0]#233@8]#232@4]#234[#235^#16#0$\N1$\N1$\N1$\N1$\N1#0]#236+d#1]#235+[#235$$@{abs_diff} {+@18+*+@9a@16+@6b {+@17c>b#2&a#3[#236]#236#0]#235#0[#231]#231#0[#230]#230#0]#234#999999]#233#0]#232#0?[#249#16[#249?[#248#16[#248&>b#20#1048575&a#1048575", semantics: "4x4 SAD template matcher -> best_x|(best_y<<16)|(min_sad<<32)" },
];

const A0_DATETIME_KERNELS: &[KernelDef] = &[
    KernelDef { name: "dt_is_leap_year", expected_eff: Eff::Pure, src: r"\N0?$\N0-a*$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#400#400a#1?$\N0-a*$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#100#100a#0?$\N0-a*$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#4#4a#1#0", semantics: "Exact Gregorian leap year predicate -> 1 or 0" },
    KernelDef { name: "dt_day_of_week", expected_eff: Eff::Pure, src: r"\N0$\N0-a*$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#7#7+$\N0?a#0&^#36&b#68719476735$\N0$\N0?-a-d#1b||*-ad#68719476736&b#68719476735#1>a#36*a#2#68719476735#86400#4", semantics: "Weekday (0=Sun..6=Sat) from unix_epoch_s" },
    KernelDef { name: "dt_from_epoch_s", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1||@6*@7#65536*@8#16777216]#5@16]#4@16]#3@17]#2@4]#1c]#0a+@4?-a#2#1#0?-b#9+b#3-b#9+-b$\N0?a#0&^#24&+*#153b#2#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#5#1$\N0?a#0&^#24&+*#5b#2#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#153-d-+*#365b>b#2$\N0?a#0&^#24&c#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#100+a*d#400$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#365-+-a$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#1460$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#36524$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#146096-b*a#146097$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#146097+@5#719468-b*a#60$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#60-b*a#3600$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#3600-b*a#86400$\N0?a#0&^#36&b#68719476735$\N0$\N0?-a-d#1b||*-ad#68719476736&b#68719476735#1>a#36*a#2#68719476735#86400", semantics: "Howard Hinnant civil calendar -> mem[0..6]=(Y,M,D,h,m,s)" },
    KernelDef { name: "dt_tz_apply", expected_eff: Eff::Pure, src: r"\N0\N0?-a#719-b*-#720a#60+b*-a#720#60", semantics: "Apply biased timezone offset (min+720) to unix_epoch_s" },
    KernelDef { name: "dt_deadline_rem_ms", expected_eff: Eff::Pure, src: r"\N0\N0-ab", semantics: "Saturating deadline_ms - now_ms" },
    KernelDef { name: "dt_format_iso8601", expected_eff: Eff::State, src: r"\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#20$@{str_set_byte} ||@13#20971520*#0#68719476736$@{str_set_byte} ||@12#19922944*#90#68719476736$\N1$\N1$\N1$\N1#0$@{str_set_byte} ||@14#18874368*+#48-c*b#10#68719476736$@{str_set_byte} ||@13#17825792*+#48a#68719476736$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#10[#5$@{str_set_byte} ||@10#16777216*#58#68719476736$\N1$\N1$\N1$\N1#0$@{str_set_byte} ||@12#15728640*+#48-c*b#10#68719476736$@{str_set_byte} ||@11#14680064*+#48a#68719476736$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#10[#4$@{str_set_byte} ||@8#13631488*#58#68719476736$\N1$\N1$\N1$\N1#0$@{str_set_byte} ||@10#12582912*+#48-c*b#10#68719476736$@{str_set_byte} ||@9#11534336*+#48a#68719476736$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#10[#3$@{str_set_byte} ||@6#10485760*#84#68719476736$\N1$\N1$\N1$\N1#0$@{str_set_byte} ||@8#9437184*+#48-c*b#10#68719476736$@{str_set_byte} ||@7#8388608*+#48a#68719476736$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#10[#2$@{str_set_byte} ||@4#7340032*#45#68719476736$\N1$\N1$\N1$\N1#0$@{str_set_byte} ||@6#6291456*+#48-c*b#10#68719476736$@{str_set_byte} ||@5#5242880*+#48a#68719476736$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#10[#1$@{str_set_byte} ||c#4194304*#45#68719476736$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#0$@{str_set_byte} ||@9#3145728*+#48-@4*d#10#68719476736$@{str_set_byte} ||@8#2097152*+#48c#68719476736$@{str_set_byte} ||@7#1048576*+#48-@4*d#10#68719476736$@{str_set_byte} ||@6#0*+#48c#68719476736$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#10-c*b#100$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#10$\N0?a#0&^#24&b#16777215$\N0$\N0?-a-d#1b||*-ad#16777216&b#16777215#1>a#24*a#2#16777215#100[#0$@{dt_from_epoch_s} b>b#36&a#68719476735", semantics: "Format YYYY-MM-DDTHH:MM:SSZ to arena[out..] -> 20" },
];

const A0_COLOR_KERNELS: &[KernelDef] = &[
    KernelDef { name: "color_pack_rgb", expected_eff: Eff::Pure, src: r"\N0\N0\N0|#16777216|*$\N0$\N0?-baba#255c#65536|*$\N0$\N0?-baba#255b#256$\N0$\N0?-baba#255a", semantics: "Pack clamped (r, g, b) into 25-bit TrueColor 0x01RRGGBB" },
    KernelDef { name: "color_hsv_to_rgb", expected_eff: Eff::Pure, src: r"\N0\N0\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0?@4$$$@{color_pack_rgb} @6 a c?-@4#1$$$@{color_pack_rgb} b @6 c?-@4#2$$$@{color_pack_rgb} c @6 a?-@4#3$$$@{color_pack_rgb} c b @6?-@4#4$$$@{color_pack_rgb} a c @6$$$@{color_pack_rgb} @6 c b>++*@5-#255&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#60&*@6-#60c#536870911#536870911#1>*@5-#255&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#60&*@6-#60c#536870911#536870911#8#8>++*@4-#255&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#60&*@5b#536870911#536870911#1>*@4-#255&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#60&*@5b#536870911#536870911#8#8>++*d-#255@4#1>*d-#255@4#8#8&>b#29#536870911&a#536870911$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#60&c#536870911$\N0$\N0?-baba#255@4$\N0$\N0?-baba#255@4?>@4#63a?a#0-#360a&>$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>c#63c+-#18446744073709551615c#1", semantics: "Integer HSV(h_deg, s, v) -> 25-bit TrueColor" },
    KernelDef { name: "color_lerp", expected_eff: Eff::Pure, src: r"\N0\N0\N0$\N0$\N0$\N0$\N0$\N0|#16777216|*c#65536|*b#256a>+*&@6#255c*&@5#255d#8>+*&>@5#8#255b*&>@4#8#255c#8>+*&>@4#16#255a*&>d#16#255b#8-#256a$\N0$\N0?-baba#256a", semantics: "Q8 RGB lerp(c0, c1, t_q8 in 0..256) -> TrueColor" },
    KernelDef { name: "color_spectrum_ramp", expected_eff: Eff::Pure, src: r"\N0\N0$\N0$\N0?a$\N0$$$@{color_hsv_to_rgb} a #255 #255&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#255&*b#359#536870911#536870911?-a#1?-#85b?-#170b$\N0$$$@{color_lerp} #33540666 #33554431 a&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#85&*-b#170#256#536870911#536870911$\N0$$$@{color_lerp} #31006262 #33540666 a&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#85&*-b#85#256#536870911#536870911$\N0$$$@{color_lerp} #17502259 #31006262 a&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#85&*b#256#536870911#536870911?-a#2?-#85b?-#170b$\N0$$$@{color_lerp} #25910518 #32262297 a&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#85&*-b#170#256#536870911#536870911$\N0$$$@{color_lerp} #17217236 #25910518 a&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#85&*-b#85#256#536870911#536870911$\N0$$$@{color_lerp} #17766186 #17217236 a&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#85&*b#256#536870911#536870911?-#128b$\N0$$$@{color_lerp} #32873995 #17873281 a&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#127&*-b#128#256#536870911#536870911$\N0$$$@{color_lerp} #32457796 #32873995 a*b#2&b#3$\N0$\N0?-baba#255b", semantics: "Color ramp (val 0..255, mode 0=rainbow,1=thermal,2=neon,3=status)" },
    KernelDef { name: "color_shade", expected_eff: Eff::Pure, src: r"\N0\N0$\N0$\N0$\N0|#16777216|*c#65536|*b#256a$\N0$\N0?-baba#255>*&d#255c#8$\N0$\N0?-baba#255>*&>c#8#255b#8$\N0$\N0?-baba#255>*&>b#16#255a#8", semantics: "Scale RGB channels by factor_q8 (256=1.0x) -> TrueColor" },
    KernelDef { name: "color_gradient_arena", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1b^a#0$\N1$\N1+c#1}+db?-c#1@5$$$@{color_lerp} @5 @4 a&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-c#1&*a#256#536870911#536870911$\N0$\N0?-baba#1024$\N0$\N0?-baab#1&>d#20#4095&c#1048575", semantics: "Write count (1..1024) TrueColor gradient entries (base|(count<<20), c0, c1)" },
];

const A0_SHAPES2D_KERNELS: &[KernelDef] = &[
    KernelDef { name: "shape2d_make_regular", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1@5^@4#0$\N1$\N1$\N1+d#1}++@8*c#2#1+@5$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@4$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1b}+@7*b#2+@5$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*d$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+a#90+b&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1@6&*a#360#536870911#536870911$\N1?&a#32768a|a#18446744073709486080&>@5#16#65535&@4#65535$\N1?&a#2147483648a|a#18446744069414584320&>@4#32#4294967295$\N1?&a#2147483648a|a#18446744069414584320&d#4294967295$\N0$\N0?-baba#64$\N0$\N0?-baab#3&>d#20#63&c#1048575", semantics: "Generate regular N-gon (base|(sides<<20), cx|(cy<<32), r|(rot<<16))" },
    KernelDef { name: "shape2d_make_star", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1@6^@5#0$\N1$\N1$\N1$\N1+@4#1}++@11*d#2#1+@7$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*c$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1b}+@10*c#2+@7$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*b$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+a#90+c&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1@8&*b#360#536870911#536870911?&a#1dc$\N1?&a#32768a|a#18446744073709486080&>@7#32#65535&>@6#16#65535&@5#65535$\N1?&a#2147483648a|a#18446744069414584320&>@5#32#4294967295$\N1?&a#2147483648a|a#18446744069414584320&@4#4294967295*a#2$\N0$\N0?-baba#32$\N0$\N0?-baab#3&>d#20#63&c#1048575", semantics: "Generate 2*pts star (base|(pts<<20), cx|(cy<<32), r_out|(r_in<<16)|(rot<<32))" },
    KernelDef { name: "shape2d_transform", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1@7^@6#0$\N1$\N1$\N1$\N1+@4#1}++@11*d#2#1+@8$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8+*c@4*b@5}+@10*c#2+@8$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8++*b@4-#18446744073709551615*ad#1$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*{++@10*b#2#1@5$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*{+@9*a#2@4$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1b$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+a#90$\N1?&a#32768a|a#18446744073709486080&>@6#16#65535&@5#65535$\N1?&a#2147483648a|a#18446744069414584320&>@5#32#4294967295$\N1?&a#2147483648a|a#18446744069414584320&@4#4294967295$\N0$\N0?-baba#128$\N0$\N0?-baab#0&>@4#40#255&>d#20#1048575&c#1048575", semantics: "2D rotate+scale+translate (src|(dst<<20)|(n<<40), tx|(ty<<32), scale_q8|(rot<<16))" },
    KernelDef { name: "shape2d_point_in_poly", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1&^a#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1|*+@10#1#2?a@9-#1@9?a#0?>++@5-#18446744073709551615d#1#63>++*++@14-#18446744073709551615@6#1++@5-#18446744073709551615d#1-#18446744073709551615*++@6-#18446744073709551615@4#1++@13-#18446744073709551615@5#1#1#63>++*++@14-#18446744073709551615@6#1++d-#18446744073709551615@5#1-#18446744073709551615*++@4-#18446744073709551615@6#1++@13-#18446744073709551615@5#1#1#63?=ba#1#0>++@11-#18446744073709551615b#1#63>++@10-#18446744073709551615c#1#63{++@8*d#2#1{+@7*c#2{++@6*d#2#1{+@5*c#2?-d+b#1#0+b#1&b#1>a#1#1$\N0$\N0?-baba#128$\N0$\N0?-baab#0&>d#20#255&c#1048575", semantics: "Exact integer ray-casting point-in-polygon (base|(n<<20), px, py) -> 0|1" },
    KernelDef { name: "shape2d_draw_outline", expected_eff: Eff::Agent, src: r"\N2\N2$\N2$\N2$\N2b^a#0$\N2$\N2+c#1$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505@9}#1048504{++@7*@4#2#1}#1048503{+@6*d#2}#1048502{++@5*d#2#1}#1048501{+@4*c#2}#1048500#8?-b+a#1#0+a#1$\N0$\N0?-baba#128$\N0$\N0?-baab#0&>c#20#255&b#1048575", semantics: "Draw closed 2D polygon outline (base|(n<<20), color)" },
    KernelDef { name: "shape2d_draw_filled", expected_eff: Eff::Agent, src: r"\N2\N2\N2$\N2$\N2$\N2$\N2$\N2d^c#0$\N2$\N2+c#1$\N2$\N2$\N2$\N2$\N2$\N2$\N2!20#12682136550676365236}#1048506@12}#1048505{++@10*@5#2#1}#1048504{+@9*@4#2}#1048503{++@8*@4#2#1}#1048502{+@7*d#2}#1048501d}#1048500d?-d+a#1#0+a#1$\N2?&a#2147483648a|a#18446744069414584320&>@4#32#4294967295$\N2?&a#2147483648a|a#18446744069414584320&d#4294967295$\N0$\N0?-baba#128$\N0$\N0?-baab#0&>d#20#255&c#1048575", semantics: "Fan-triangulate and fill 2D polygon (base|(n<<20), cx|(cy<<32), color)" },
];

const A0_SHAPES3D_KERNELS: &[KernelDef] = &[
    KernelDef { name: "shape3d_make_cube", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#34360524812$\N1$\N1$\N1#0}+@36#35#5}+@35#34#6}+@34#33#1$\N1$\N1$\N1#0}+@35#32#6}+@34#31#2}+@33#30#1$\N1$\N1$\N1#0}+@34#29#3}+@33#28#7}+@32#27#0$\N1$\N1$\N1#0}+@33#26#7}+@32#25#4}+@31#24#0$\N1$\N1$\N1#0}+@32#23#2}+@31#22#6}+@30#21#3$\N1$\N1$\N1#0}+@31#20#6}+@30#19#7}+@29#18#3$\N1$\N1$\N1#0}+@30#17#4}+@29#16#5}+@28#15#0$\N1$\N1$\N1#0}+@29#14#5}+@28#13#1}+@27#12#0$\N1$\N1$\N1#0}+@28#11#7}+@27#10#6}+@26#9#4$\N1$\N1$\N1#0}+@27#8#6}+@26#7#5}+@25#6#4$\N1$\N1$\N1#0}+@26#5#1}+@25#4#2}+@24#3#0$\N1$\N1$\N1#0}+@25#2#2}+@24#1#3}+@23#0#0$\N1$\N1#0}+@24#23#7}+@23#22#3$\N1$\N1#0}+@23#21#6}+@22#20#2$\N1$\N1#0}+@22#19#5}+@21#18#1$\N1$\N1#0}+@21#17#4}+@20#16#0$\N1$\N1#0}+@20#15#4}+@19#14#7$\N1$\N1#0}+@19#13#7}+@18#12#6$\N1$\N1#0}+@18#11#6}+@17#10#5$\N1$\N1#0}+@17#9#5}+@16#8#4$\N1$\N1#0}+@16#7#0}+@15#6#3$\N1$\N1#0}+@15#5#3}+@14#4#2$\N1$\N1#0}+@14#3#2}+@13#2#1$\N1$\N1#0}+@13#1#1}+@12#0#0$\N1$\N1$\N1#0}+@11#23@10}+@10#22@9}+@9#21@7$\N1$\N1$\N1#0}+@10#20@9}+@9#19@8}+@8#18@7$\N1$\N1$\N1#0}+@9#17@8}+@8#16@6}+@7#15@6$\N1$\N1$\N1#0}+@8#14@7}+@7#13@5}+@6#12@4$\N1$\N1$\N1#0}+@7#11@5}+@6#10@5}+@5#9d$\N1$\N1$\N1#0}+@6#8@4}+@5#7@4}+@4#6d$\N1$\N1$\N1#0}+@5#5d}+@4#4c}+d#3c$\N1$\N1$\N1#0}+@4#2c}+d#1b}+c#0a+-#18446744073709551615a#1&>d#20#65535&c#1048575", semantics: "Write 3D cube 8v/12e/12f (v_base|(half_q8<<20), e_base, f_base)" },
    KernelDef { name: "shape3d_make_pyramid", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1#21475360774$\N1$\N1$\N1#0}+@23#17#2}+@22#16#3}+@21#15#1$\N1$\N1$\N1#0}+@22#14#3}+@21#13#4}+@20#12#1$\N1$\N1$\N1#0}+@21#11#1}+@20#10#4}+@19#9#0$\N1$\N1$\N1#0}+@20#8#4}+@19#7#3}+@18#6#0$\N1$\N1$\N1#0}+@19#5#3}+@18#4#2}+@17#3#0$\N1$\N1$\N1#0}+@18#2#2}+@17#1#1}+@16#0#0$\N1$\N1#0}+@17#15#1}+@16#14#4$\N1$\N1#0}+@16#13#4}+@15#12#3$\N1$\N1#0}+@15#11#3}+@14#10#2$\N1$\N1#0}+@14#9#2}+@13#8#1$\N1$\N1#0}+@13#7#4}+@12#6#0$\N1$\N1#0}+@12#5#3}+@11#4#0$\N1$\N1#0}+@11#3#2}+@10#2#0$\N1$\N1#0}+@10#1#1}+@9#0#0$\N1$\N1$\N1#0}+@8#14@7}+@7#13@5}+@6#12@4$\N1$\N1$\N1#0}+@7#11@6}+@6#10@4}+@5#9@4$\N1$\N1$\N1#0}+@6#8@4}+@5#7d}+@4#6d$\N1$\N1$\N1#0}+@5#5d}+@4#4c}+d#3b$\N1$\N1$\N1#0}+@4#2#0}+d#1c}+c#0#0+-#18446744073709551615a#1&>d#20#65535&c#1048575", semantics: "Write 3D pyramid 5v/8e/6f (v_base|(half_q8<<20), e_base, f_base)" },
    KernelDef { name: "shape3d_make_prism", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1|**@4#2#65536*@4#3^d#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1+@16#1}++@20*+*@19#2@15#2#1+@19@15}+@19*+*@18#2@14#2@14}++@18*+@17@13#2#1+@17@9}+@17*+@16@12#2+@16@12}++@16*@11#2#1@7}+@15*@10#2@10}++@15*+@13@9#3#2@6}++@14*+@12@8#3#1@9}+@13*+@11@7#3@5}++@12*@6#3#2d}++@11*@5#3#1@7}+@10*@4#3c?-@7+d#1#0+d#1$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@5$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1b$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@4$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+a#90&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1@5&*a#360#536870911#536870911+-#18446744073709551615a#1&>@4#16#65535&d#65535$\N0$\N0?-baba#16$\N0$\N0?-baab#3d&>d#20#1048575&c#1048575", semantics: "Write 3D N-prism (v_base|(e_base<<20), sides, r_q8|(h_q8<<16))" },
    KernelDef { name: "shape3d_transform", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1@10^@9#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1+@12#1}++@22*@11#3#2+@4@12}++@21*@10#3#1+b@12}+@20*@9#3+b@12$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8+*c@12*@4@13$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8++*b@12-#18446744073709551615*d@11#1$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8++*b@13-#18446744073709551615*@5@12#1$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8+*@4@12*a@11$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8+*c@12*b@13$\N1?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8++*b@12-#18446744073709551615*a@11#1{++@14*c#3#2{++@13*b#3#1{+@12*a#3$\N1?&a#32768a|a#18446744073709486080&>@11#32#65535$\N1?&a#32768a|a#18446744073709486080&>@10#16#65535$\N1?&a#32768a|a#18446744073709486080&@9#65535$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1$\N1?&a#32768a|a#18446744073709486080&>@9#32#65535$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+$\N1?&a#32768a|a#18446744073709486080&>@8#32#65535#90$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1$\N1?&a#32768a|a#18446744073709486080&>@7#16#65535$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+$\N1?&a#32768a|a#18446744073709486080&>@6#16#65535#90$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1$\N1?&a#32768a|a#18446744073709486080&@5#65535$\N1$\N1$\N1$\N1$\N1$\N1$\N1$\N1?da+-#18446744073709551615a#1&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+$\N1?&a#32768a|a#18446744073709486080&@4#65535#90$\N0$\N0?-baba#128$\N0$\N0?-baab#0&>@4#40#255&>d#20#1048575&c#1048575", semantics: "3D Euler Rx->Ry->Rz + translate (src|(dst<<20)|(n<<40), rx|(ry<<16)|(rz<<32), tx|(ty<<16)|(tz<<32))" },
    KernelDef { name: "shape3d_project_mesh", expected_eff: Eff::State, src: r"\N1\N1\N1$\N1$\N1$\N1$\N1$\N1$\N1d^c#0$\N1$\N1$\N1$\N1$\N1$\N1$\N1+@7#1}++@10*@6#3#2c}++@9*@5#3#1++@6-#18446744073709551615$\N1$\N1?>b#63&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1b&b#536870911#536870911+-#18446744073709551615&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1b&+-#18446744073709551615b#1#536870911#536870911#1c*d@12#1}+@8*@4#3+@6$\N1$\N1?>b#63&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1b&b#536870911#536870911+-#18446744073709551615&$\N1$\N1^#32#8935141660703064064$\N1$\N1$\N1$\N1?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1b&+-#18446744073709551615b#1#536870911#536870911#1b*d@11?>++a-#18446744073709551615#64#1#63a#64{++@7*c#3#2{++@6*b#3#1{+@5*a#3$\N1?&a#2147483648a|a#18446744069414584320&>@4#32#4294967295$\N1?&a#2147483648a|a#18446744069414584320&d#4294967295$\N0$\N0?-baba#128$\N0$\N0?-baab#0&>@4#40#255&>d#20#1048575&c#1048575", semantics: "Perspective project 3D->2D (v3d|(v2d<<20)|(n<<40), focal, cx|(cy<<32))" },
    KernelDef { name: "shape3d_draw_mesh", expected_eff: Eff::Agent, src: r"\N2\N2\N2$\N2$\N2$\N2?d$\N2b^a#0$\N2$\N2$\N2+d#1$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505@12}#1048504{++@9*@4#3#1}#1048503{+@8*d#3}#1048502{++@7*d#3#1}#1048501{+@6*c#3}#1048500#8{++d*b#2#1{+c*a#2&^a#0$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?>++#0-#18446744073709551615a#1#63|*+@11#1#65536@10$\N2$\N2$\N2|*+@14#1#65536+@13#1$\N2$\N2$\N2$\N2$\N2$\N2$\N2!20#12682136550676365236}#1048506$$@{color_shade} @25 @6}#1048505@8}#1048504@8}#1048503@8}#1048502@8}#1048501@8}#1048500@8$\N0$\N0?-baba#256$\N0$\N0?-baab#72-#320>a#2&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#3&+{++@15*@9#3#2+{++@15*@8#3#2{++@15*@7#3#2#536870911#536870911++*++d-#18446744073709551615@5#1++a-#18446744073709551615@4#1-#18446744073709551615*++c-#18446744073709551615@4#1++b-#18446744073709551615@5#1#1{++@13*@5#3#1{+@12*@4#3{++@11*@4#3#1{+@10*d#3{++@9*d#3#1{+@8*c#3{++@6*d#3#2{++@5*c#3#1{+@4*b#3&b#65535>a#16#65535$\N0$\N0?-baba#128$\N0$\N0?-baab#0&>@4#40#255&>d#20#1048575&c#1048575", semantics: "Draw 3D mesh mode=0 wireframe, mode=1 culled flat-shaded (v2d|(idx<<20)|(cnt<<40), color, mode)" },
];

const A0_HUD_KERNELS: &[KernelDef] = &[
    KernelDef { name: "hud_layout_grid", expected_eff: Eff::Pure, src: r"\N0\N0\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0$\N0|*b#4294967296&a#4294967295+@9*c+@7@6+@9*a+@7@5&>b#29#536870911&a#536870911$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1c&a#536870911&>@6#16#65535$\N0$\N0?-baab#1&@5#65535&>@5#32#65535&>@4#16#65535&d#65535>d#32&c#4294967295", semantics: "Pure grid layout (ox|(oy<<32), cw|(ch<<16)|(gap<<32), cols|(idx<<16)) -> (x<<32)|y" },
    KernelDef { name: "hud_progress_bar", expected_eff: Eff::Agent, src: r"\N2\N2\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2@6$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505@7}#1048504-@13#2}#1048503-@8#1}#1048502+@13#1}#1048501+@13#1}#1048500#1$\N2$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048506#20136277}#1048505#4}#1048504@12}#1048503@12}#1048502@12}#1048501@12}#1048500#6$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505#17766186}#1048504@11}#1048503@11}#1048502@11}#1048501@11}#1048500#1$$$@{color_lerp} b a d>@9#32&@8#4294967295$\N0$\N0?-baba@5&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1c&*@4c#536870911#536870911$\N0$\N0?-baba#256&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1b&*b#256#536870911#536870911$\N0$\N0?-baab#1>@6#32&@5#4294967295&>@5#48#65535&>@4#32#65535&>d#16#65535&c#65535", semantics: "TrueColor progress bar (xywh16, val|(max<<32), c_low|(c_high<<32)) -> fill_w" },
    KernelDef { name: "hud_slider", expected_eff: Eff::Agent, src: r"\N2\N2\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2@5$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048504#33094396}#1048503$\N0$\N0?-baab#6>@17#1}#1048502+@18>@16#1}#1048501+@18@4}#1048500#7$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505@13}#1048504$\N0$\N0?-baab#4>@17#1}#1048503@5}#1048502+@17>@15#2}#1048501@17}#1048500#1$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505@13}#1048504$\N0$\N0?-baab#4>@16#1}#1048503@16}#1048502+@16>@14#2}#1048501@16}#1048500#1]@5b&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#255&*@11a#536870911#536870911?ab$\N0$\N0?-baba#255&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1@11&*-@8@12#255#536870911#536870911?@5#0?--@11#6@7?-@7++@11@9#6?--@10#6@6?-@6++@10@8#6#1#0#0#0#0$\N0$\N0?-baba#255a[a&>@9#50#255&>@8#25#33554431&@7#33554431&>@7#60#1&>@6#40#4095&>@5#28#4095&>@5#48#65535$\N0$\N0?-baab#1&>@4#32#65535&>d#16#65535&c#65535", semantics: "Interactive slider (xywh16, in_word, c_track|(c_knob<<25)|(slot<<50)) -> new_val" },
    KernelDef { name: "hud_spectrum_bars", expected_eff: Eff::Agent, src: r"\N2\N2\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2&>^d#0$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2|*+@12#1#1048576?-@10@8|*@12#1024@8|*@11#1024@10$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505#33094396}#1048504#2}#1048503@16}#1048502-+@23@21@5}#1048501d}#1048500#1$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505$$@{color_spectrum_ramp} @11 @18}#1048504$\N0$\N0?-baab#1@7}#1048503@15}#1048502-+@22@20@5}#1048501c}#1048500#1}+@15@9d+@19*@8+@10#2>++*b@15#1>*b@15#8#8>++*c@14#1>*c@14#8#8$\N0$\N0?-baab-b@10b{+@10@4$\N0$\N0?-baba#255a{+@9c&c#1023&>b#10#1023>a#20#10#1023$\N0$\N0?-baab#2-&$\N0$\N0^#32#8935141660703064064$\N0$\N0$\N0$\N0?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1d&@6#536870911#536870911#2&>@8#8#3&@7#255$\N0$\N0?-baba#32$\N0$\N0?-baab#1&>@7#40#63&>@6#20#1048575&@5#1048575&>@5#48#65535&>@4#32#65535&>d#16#65535&c#65535", semantics: "Animated decaying spectrum bars (xywh16, data|(peak<<20)|(n<<40), decay|(mode<<8)) -> max_bin" },
    KernelDef { name: "hud_radial_gauge", expected_eff: Eff::Agent, src: r"\N2\N2\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2d^#16#0$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2+@13#1$\N2$\N2$\N2$\N2$\N2$\N2$\N2!20#12682136550676365236}#1048506@15}#1048505@6}#1048504@6}#1048503@6}#1048502@6}#1048501@8}#1048500@8$\N2$\N2$\N2$\N2$\N2$\N2$\N2!20#12682136550676365236}#1048506@14}#1048505@7}#1048504@7}#1048503@7}#1048502@7}#1048501@7}#1048500@7+@17$\N2?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@15$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?da+-#18446744073709551615a#1&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1@8+@17$\N2?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@14$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?da+-#18446744073709551615a#1&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+@7#90+@15$\N2?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@14$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?da+-#18446744073709551615a#1&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1@6+@15$\N2?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@13$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?da+-#18446744073709551615a#1&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+@5#90+@13$\N2?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@12$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?da+-#18446744073709551615a#1&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1@5+@13$\N2?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@11$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?da+-#18446744073709551615a#1&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+@4#90+@11$\N2?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@9$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?da+-#18446744073709551615a#1&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1d+@11$\N2?>a#63>a#8-#18446744073709551615>-#18446744073709551615a#8*@8$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2?da+-#18446744073709551615a#1&$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1-#40500b&*#1024a#536870911#536870911*a-#180a?ab-b#180?-#179a#1#0?>c#63a?a#0-#360a&>$\N2$\N2^#32#8935141660703064064$\N2$\N2$\N2$\N2?-@5c|*a#288230376151711744|*-c@5#536870912|b#1|*a#288230376151711744|*c#536870912b-c#1*&c#536870911#2+*&>b#29#536870911#2&>da#1&>a#58#31$\N0$\N0?-baab#1#360&a#536870911#29#536870911?>a#63a+-#18446744073709551615a#1+c#90?-@5+c#1@4d-+#135>*+b#1#270#4#2+#135>*a#270#4&>@7#25#33554431&@6#33554431>+++*a#16#127#1>+*a#16#127#8#8$\N0$\N0?-baba#255@5&>@5#48#65535&>@4#32#65535&>d#16#65535&c#65535", semantics: "16-segment 270-deg radial gauge (cx|(cy<<16)|(ro<<32)|(ri<<48), val, c_bg|(c_fill<<25)) -> lit" },
    KernelDef { name: "hud_panel_grad", expected_eff: Eff::Agent, src: r"\N2\N2\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2$\N2#1$\N2$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048506#33094396}#1048505#2}#1048504@10}#1048503@10}#1048502+@12#7}#1048501+@12#12}#1048500#10$\N2$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048506@8}#1048505#6}#1048504@11}#1048503@11}#1048502@11}#1048501@11}#1048500#6$\N2$\N2$\N2$\N2$\N2$\N2!20#13835058055283212212}#1048505@7}#1048504@7}#1048503#28}#1048502-@9#2}#1048501+@9#1}#1048500+@9#1$\N2$\N2$\N2$\N2$\N2$\N2!20#14987979559890059188}#1048505#17502496}#1048504@9}#1048503@9}#1048502@9}#1048501@9}#1048500#1?[#210#20136277[#210&>@7#25#33554431&@6#33554431&>@6#20#63&@5#1048575&>@5#48#65535&>@4#32#65535&>d#16#65535&c#65535", semantics: "Gradient HUD card (xywh16, title_idx|(len<<20), c_top|(c_bot<<25)) -> 1" },
];


const PACKS: &[PackDef] = &[
    PackDef {
        filename: "libs/math.a0lib",
        title: "Pack 1: `libs/math.a0lib`",
        description: "Pure branchless arithmetic, clamping, bitcount, and 64-bit hashing",
        kernels: MATH_KERNELS,
    },
    PackDef {
        filename: "libs/nn_quant.a0lib",
        title: "Pack 2: `libs/nn_quant.a0lib`",
        description: "Quantized neural ops, register-allocated `K` dot products, and argmax",
        kernels: NN_QUANT_KERNELS,
    },
    PackDef {
        filename: "libs/dsp_state.a0lib",
        title: "Pack 3: `libs/dsp_state.a0lib`",
        description: "Stateful EMA filters, ring buffers, Schmitt trigger, and rate limiter",
        kernels: DSP_STATE_KERNELS,
    },
    PackDef {
        filename: "libs/ai_control.a0lib",
        title: "Pack 4: `libs/ai_control.a0lib`",
        description: "AI confidence gating, token budget guard, retry backoff, and L1 KV hashing",
        kernels: AI_CONTROL_KERNELS,
    },
    PackDef {
        filename: "libs/ai_protocol.a0lib",
        title: "Pack 5: `libs/ai_protocol.a0lib`",
        description: "Zero-JSON 64-bit packed agent message frame encoders/decoders",
        kernels: AI_PROTOCOL_KERNELS,
    },
    PackDef {
        filename: "libs/agents.a0lib",
        title: "Pack 6: `libs/agents.a0lib`",
        description: "Composable multi-agent stream stages and framed priority router",
        kernels: AGENTS_KERNELS,
    },
    PackDef {
        filename: "libs/ffi_bridge.a0lib",
        title: "Pack 7: `libs/ffi_bridge.a0lib`",
        description: "Zero-JSON 64-bit external tool/RPC calling, budget guard, and bounded retry",
        kernels: FFI_BRIDGE_KERNELS,
    },
    PackDef {
        filename: "libs/transformer.a0lib",
        title: "Pack 8: `libs/transformer.a0lib`",
        description: "Quantized Q8 Transformer attention, exp/GELU, RMSNorm energy, and residual skip",
        kernels: TRANSFORMER_KERNELS,
    },
    PackDef {
        filename: "libs/translator.a0lib",
        title: "Pack 9: `libs/translator.a0lib`",
        description: "Q16/Q8 quantization, delta codec, hex nibble, and frame priority remapping",
        kernels: TRANSLATOR_KERNELS,
    },
    PackDef {
        filename: "libs/math_adv.a0lib",
        title: "Pack 10: `libs/math_adv.a0lib`",
        description: "Integer sqrt/log2/pow, Q8 lerp, L2 squared distance, Fibonacci, and checksum",
        kernels: MATH_ADV_KERNELS,
    },
    PackDef {
        filename: "libs/data_ops.a0lib",
        title: "Pack 11: `libs/data_ops.a0lib`",
        description: "L1 vector min/max/sum/argmax, L1 distance, and 256-bit Bloom filter",
        kernels: DATA_OPS_KERNELS,
    },
    PackDef {
        filename: "libs/rl_bandit.a0lib",
        title: "Pack 12: `libs/rl_bandit.a0lib`",
        description: "Q-learning EMA, UCB exploration bonus/select, epsilon gate, TD & temperature",
        kernels: RL_BANDIT_KERNELS,
    },
    PackDef {
        filename: "libs/graph_search.a0lib",
        title: "Pack 13: `libs/graph_search.a0lib`",
        description: "64-node bitset, A* score, BFS frontier step, DAG task readiness, min_idx4",
        kernels: GRAPH_SEARCH_KERNELS,
    },
    PackDef {
        filename: "libs/crypto_sched.a0lib",
        title: "Pack 14: `libs/crypto_sched.a0lib`",
        description: "64-bit XOR, FNV-1a, 32-bit MAC tag, RLE codec, round-robin & EDF schedulers",
        kernels: CRYPTO_SCHED_KERNELS,
    },
    PackDef {
        filename: "libs/sys_io.a0lib",
        title: "Pack 15: `libs/sys_io.a0lib`",
        description: "Live external host tool RPC clients (ping, clock, KV get/put, logger, oracle)",
        kernels: SYS_IO_KERNELS,
    },
    PackDef {
        filename: "libs/stats_prob.a0lib",
        title: "Pack 16: `libs/stats_prob.a0lib`",
        description: "64-bit PRNG, bounded random, online min/max, 8-bin histogram, MAD & z-score",
        kernels: STATS_PROB_KERNELS,
    },
    PackDef {
        filename: "libs/fsm_rules.a0lib",
        title: "Pack 17: `libs/fsm_rules.a0lib`",
        description: "Circuit breaker, 3-sample debounce, cooldown, 64-bit ACL, FSM table & quorum",
        kernels: FSM_RULES_KERNELS,
    },
    PackDef {
        filename: "libs/matrix_linalg.a0lib",
        title: "Pack 18: `libs/matrix_linalg.a0lib`",
        description: "3D dot/norm, AVX2 4x4 matvec4, 4-tap FIR, 1D Kalman filter & cosine numerator",
        kernels: MATRIX_LINALG_KERNELS,
    },
    PackDef {
        filename: "libs/cache_mem.a0lib",
        title: "Pack 19: `libs/cache_mem.a0lib`",
        description: "L1 stack, 16-slot FIFO queue, 8-slot direct-mapped KV & branchless median3",
        kernels: CACHE_MEM_KERNELS,
    },
    PackDef {
        filename: "libs/parsing_bytes.a0lib",
        title: "Pack 20: `libs/parsing_bytes.a0lib`",
        description: "Zero-alloc byte extraction, u16 pair, bswap32/64 & ASCII classification",
        kernels: PARSING_BYTES_KERNELS,
    },
    PackDef {
        filename: "libs/ui_draw.a0lib",
        title: "Pack 21: `libs/ui_draw.a0lib`",
        description: "64-bit GPU-style draw commands (CLEAR, RECT, BAR, NUM) & input decoders",
        kernels: UI_DRAW_KERNELS,
    },
    PackDef {
        filename: "libs/a0_torch.a0lib",
        title: "Pack 22: `libs/a0_torch.a0lib`",
        description: "Layer-2 neural & training micro-framework (linear_relu4, gelu4, mlp_2layer4, attn4, mse, sgd)",
        kernels: A0_TORCH_KERNELS,
    },
    PackDef {
        filename: "libs/a0_ui_kit.a0lib",
        title: "Pack 23: `libs/a0_ui_kit.a0lib`",
        description: "Layer-2 declarative UI widgets (hit_rect, clicked, card, button, gauge, slider, sparkline8)",
        kernels: A0_UI_KIT_KERNELS,
    },
    PackDef {
        filename: "libs/a0_nn_large.a0lib",
        title: "Pack 24: `libs/a0_nn_large.a0lib`",
        description: "8 MB Arena large-scale neural kernels (arena_dot64, 16x16 dense/ReLU/MSE/backprop/epochs)",
        kernels: A0_NN_LARGE_KERNELS,
    },
    PackDef {
        filename: "libs/a0_search.a0lib",
        title: "Pack 25: `libs/a0_search.a0lib`",
        description: "8 MB Arena large-scale search & game-tree kernels (bsearch, 65K hash, 64x64 BFS, top_move, tt_eval)",
        kernels: A0_SEARCH_KERNELS,
    },
    PackDef {
        filename: "libs/a0_gfx2d.a0lib",
        title: "Pack 26: `libs/a0_gfx2d.a0lib`",
        description: "A0-UI v2 TrueColor & vector drawing command encoders (SET_PAL, RRECT, BORDER, CIRCLE, LINE, GRAD_V, TEXT_ARENA)",
        kernels: A0_GFX2D_KERNELS,
    },
    PackDef {
        filename: "libs/a0_ui_pro.a0lib",
        title: "Pack 27: `libs/a0_ui_pro.a0lib`",
        description: "Human-grade UI pro components (ui_click_edge, ui_pro_card, ui_pro_button, ui_pro_toggle, ui_pro_badge, ui_pro_tabs)",
        kernels: A0_UI_PRO_KERNELS,
    },
    PackDef {
        filename: "libs/a0_strings.a0lib",
        title: "Pack 28: `libs/a0_strings.a0lib`",
        description: "Arena packed LE ASCII string & JSON numeric extraction kernels",
        kernels: A0_STRINGS_KERNELS,
    },
    PackDef {
        filename: "libs/a0_io_ext.a0lib",
        title: "Pack 29: `libs/a0_io_ext.a0lib`",
        description: "Capability-gated external calling RPC clients (file read/write, HTTP GET, clipboard, sys_time_ms)",
        kernels: A0_IO_EXT_KERNELS,
    },
    PackDef {
        filename: "libs/a0_crypto.a0lib",
        title: "Pack 30: `libs/a0_crypto.a0lib`",
        description: "Constant-time equality, FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, RFC 8439 ChaCha20",
        kernels: A0_CRYPTO_KERNELS,
    },
    PackDef {
        filename: "libs/a0_pqc_lattice.a0lib",
        title: "Pack 31: `libs/a0_pqc_lattice.a0lib`",
        description: "Post-quantum lattice primitives over NIST ML-KEM modulus q=3329 and Z_3329[X]/(X^16+1)",
        kernels: A0_PQC_LATTICE_KERNELS,
    },
    PackDef {
        filename: "libs/a0_sec_defense.a0lib",
        title: "Pack 32: `libs/a0_sec_defense.a0lib`",
        description: "Defensive security & auditing (path guard, entropy, HTTP headers, SQLi scan, burst guard, CT MAC)",
        kernels: A0_SEC_DEFENSE_KERNELS,
    },
    PackDef {
        filename: "libs/a0_forensics.a0lib",
        title: "Pack 33: `libs/a0_forensics.a0lib`",
        description: "Offline IPv4/TCP/PCAP forensics, malformed-packet anomaly scoring, HTTP log status, 5-tuple flow hash",
        kernels: A0_FORENSICS_KERNELS,
    },
    PackDef {
        filename: "libs/a0_config_audit.a0lib",
        title: "Pack 34: `libs/a0_config_audit.a0lib`",
        description: "Secret-prefix scanning, high-entropy token detection, URL allowlist, constant-time SHA-256 FIM, risk score",
        kernels: A0_CONFIG_AUDIT_KERNELS,
    },
    PackDef {
        filename: "libs/a0_audio.a0lib",
        title: "Pack 35: `libs/a0_audio.a0lib`",
        description: "Controllable waveform synthesis, ADSR, LPF, 1D 16-pt DFT & 2D 4x4 wave-to-frequency spectrum",
        kernels: A0_AUDIO_KERNELS,
    },
    PackDef {
        filename: "libs/a0_physics2d.a0lib",
        title: "Pack 36: `libs/a0_physics2d.a0lib`",
        description: "Configurable 2D physics world (gravity, drag, restitution, floor), AABB/circle/raycast",
        kernels: A0_PHYSICS2D_KERNELS,
    },
    PackDef {
        filename: "libs/a0_physics3d.a0lib",
        title: "Pack 37: `libs/a0_physics3d.a0lib`",
        description: "Hierarchical 3D rigid body, sphere/AABB collision, cross product, and 3D-to-2D perspective projection",
        kernels: A0_PHYSICS3D_KERNELS,
    },
    PackDef {
        filename: "libs/a0_compress.a0lib",
        title: "Pack 38: `libs/a0_compress.a0lib`",
        description: "Lossless RLE & sliding-window LZ77 compression, decompression, and round-trip proof",
        kernels: A0_COMPRESS_KERNELS,
    },
    PackDef {
        filename: "libs/a0_db.a0lib",
        title: "Pack 39: `libs/a0_db.a0lib`",
        description: "Embedded in-arena 4-column relational table (insert, find, filter, agg, sort, delete)",
        kernels: A0_DB_KERNELS,
    },
    PackDef {
        filename: "libs/a0_vision.a0lib",
        title: "Pack 40: `libs/a0_vision.a0lib`",
        description: "2D computer vision (Gaussian blur, Sobel edges, threshold, corner score, blob bbox, 4x4 SAD)",
        kernels: A0_VISION_KERNELS,
    },
    PackDef {
        filename: "libs/a0_datetime.a0lib",
        title: "Pack 41: `libs/a0_datetime.a0lib`",
        description: "Exact Gregorian calendar (Hinnant civil-from-days), leap year, weekday, TZ, ISO-8601 format",
        kernels: A0_DATETIME_KERNELS,
    },
    PackDef {
        filename: "libs/a0_color.a0lib",
        title: "Pack 42: `libs/a0_color.a0lib`",
        description: "24-bit TrueColor packing, HSV->RGB, Q8 lerp, spectrum ramps, shading & arena gradients",
        kernels: A0_COLOR_KERNELS,
    },
    PackDef {
        filename: "libs/a0_shapes2d.a0lib",
        title: "Pack 43: `libs/a0_shapes2d.a0lib`",
        description: "Custom 2D polygons, regular N-gons, stars, 2D transforms, ray-cast point-in-poly & rasterization",
        kernels: A0_SHAPES2D_KERNELS,
    },
    PackDef {
        filename: "libs/a0_shapes3d.a0lib",
        title: "Pack 44: `libs/a0_shapes3d.a0lib`",
        description: "3D meshes (cube, pyramid, prism), 3D Euler transform, perspective projection & culled flat-shaded draw",
        kernels: A0_SHAPES3D_KERNELS,
    },
    PackDef {
        filename: "libs/a0_hud.a0lib",
        title: "Pack 45: `libs/a0_hud.a0lib`",
        description: "Composable TrueColor HUD widgets (grid layout, progress bar, slider, spectrum bars, radial gauge, gradient card)",
        kernels: A0_HUD_KERNELS,
    },
];

fn expand_cross_pack(src: &str, name_to_hash: &HashMap<String, String>) -> Result<String, String> {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(pos) = rest.find("@{") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 2..];
        let end = after
            .find('}')
            .ok_or_else(|| format!("unclosed '@{{' in '{src}'"))?;
        let kname = &after[..end];
        let hash = name_to_hash
            .get(kname)
            .ok_or_else(|| format!("unresolved cross-pack reference '@{{{kname}}}'"))?;
        out.push_str(hash);
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

pub fn cmd_build_stdlib() -> Result<(), String> {
    let mut total_kernels = 0usize;
    let mut total_bytes = 0u64;
    let mut short_hashes: HashSet<String> = HashSet::new();
    let mut cumulative_lib = LibPack::default();
    let mut name_to_hash: HashMap<String, String> = HashMap::new();

    let mut index_md = String::new();
    index_md.push_str("# `Agent-Zero (A0) StdLib v4.0 + v2.2 Pro UI & Ext I/O` — AI Library Index (29 Packs, 184 Verified Kernels)\n\n");
    index_md.push_str("> Auto-generated by `a0c build-stdlib`. Every kernel is typechecked and verified for `A0B` roundtrip.\n");
    index_md.push_str("> Load packs with `LIB_LOAD <path>` in `a0c daemon` (or `A0Runtime.lib_load` in `sdk/a0.py`) and call by `%hash8`.\n");
    index_md.push_str("> Multi-arg `Nat -> ...` kernels are invoked as `$ $ %hash8 #arg1 #arg2` (or `$ $ $ %hash8 #a #b #t`); unary kernels as `$ %hash8 #arg1`.\n\n");

    let mut summary_rows = String::new();
    let mut pack_sections = String::new();

    for pack_def in PACKS {
        let mut pack = LibPack::default();
        let mut rows = String::new();

        for k in pack_def.kernels {
            let expanded_src = expand_cross_pack(k.src, &name_to_hash)?;
            let expr = parse_expr_with_lib(&expanded_src, Some(&cumulative_lib))
                .map_err(|e| format!("parse failed for {} ({}): {e}", k.name, pack_def.filename))?;
            let mut gamma = Vec::new();
            let (eff, ty) = typecheck(&mut gamma, &expr)
                .ok_or_else(|| format!("typecheck failed for {} ({})", k.name, pack_def.filename))?;
            let callable_eff = match &ty {
                Ty::Fn(_, fn_eff, _) => *fn_eff,
                Ty::Nat => eff,
            };
            if callable_eff != k.expected_eff {
                return Err(format!(
                    "effect mismatch for {}: expected {:?}, got {:?}",
                    k.name, k.expected_eff, callable_eff
                ));
            }
            let a0b = encode_a0b(&expr);
            let decoded = decode_a0b(&a0b)
                .map_err(|e| format!("A0B decode failed for {}: {e}", k.name))?;
            if decoded != expr {
                return Err(format!("A0B roundtrip AST mismatch for {}", k.name));
            }

            pack.add_kernel(k.name, callable_eff, expr);
            let entry = pack.entries.last().unwrap().clone();
            let short = format!("%{:08x}", (entry.hash >> 32) as u32);
            if !short_hashes.insert(short.clone()) {
                return Err(format!("hash8 collision on {short} for {}", k.name));
            }
            name_to_hash.insert(k.name.to_string(), short.clone());
            cumulative_lib.entries.push(entry.clone());

            rows.push_str(&format!(
                "| `{}` | `{}` | `({:?}, {})` | {} | {} |\n",
                k.name,
                short,
                callable_eff,
                ty.to_compact(),
                entry.a0b.len(),
                k.semantics
            ));
        }

        let path = Path::new(pack_def.filename);
        pack.save_to_file(path)?;
        let reloaded = LibPack::load_from_file(path)?;
        if reloaded.entries.len() != pack.entries.len() {
            return Err(format!("reload count mismatch for {}", pack_def.filename));
        }
        let file_size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        total_kernels += pack.entries.len();
        total_bytes += file_size;

        println!(
            "STDLIB_PACK path={} kernels={} size_bytes={}",
            pack_def.filename,
            pack.entries.len(),
            file_size
        );

        summary_rows.push_str(&format!(
            "| `{}` | {} | {} | {} |\n",
            pack_def.filename,
            pack.entries.len(),
            file_size,
            pack_def.description
        ));

        pack_sections.push_str(&format!("## {} (`{}` B)\n\n", pack_def.title, file_size));
        pack_sections.push_str("| Kernel | `%hash8` | `(Eff, Ty)` | `A0B` B | Semantics |\n");
        pack_sections.push_str("| :--- | :--- | :--- | ---: | :--- |\n");
        pack_sections.push_str(&rows);
        pack_sections.push('\n');
    }

    index_md.push_str("## Pack Summary\n\n");
    index_md.push_str("| Pack | Kernels | `.a0lib` Bytes | Purpose |\n");
    index_md.push_str("| :--- | ---: | ---: | :--- |\n");
    index_md.push_str(&summary_rows);
    index_md.push_str(&format!(
        "| **Total** | **{total_kernels}** | **{total_bytes}** | **All 23 verified packs** |\n\n"
    ));
    index_md.push_str(&pack_sections);

    let index_path = Path::new("specs/a0_stdlib_index.md");
    if let Some(parent) = index_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create specs dir: {e}"))?;
    }
    fs::write(index_path, &index_md)
        .map_err(|e| format!("failed to write {}: {e}", index_path.display()))?;

    println!(
        "STDLIB_BUILT packs={} kernels={} total_bytes={} index=specs/a0_stdlib_index.md",
        PACKS.len(),
        total_kernels,
        total_bytes
    );
    Ok(())
}
