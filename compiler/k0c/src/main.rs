mod arm64_sim;
mod ast;
mod dag;
mod fuse;
mod graph;
mod jit_arm64;
mod jit_x64;
mod jit_x64_ssa;
mod libpack;
mod opt;
mod par_exec;
mod parser;
mod regalloc;
mod ssa;
mod ssa_opt;
mod stdlib;
mod typecheck;
mod vm;
mod wire;

use std::env;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use ast::{Eff, Event, Expr, Ty};
use dag::compile_dag_to_bytes;
use fuse::compile_fused_to_bytes;
use graph::compile_graph_to_bytes;
use jit_arm64::{compile_to_arm64_bytes, compile_to_arm64_words};
use jit_x64::{
    compile_to_bytes, compile_to_bytes_scalar, host_emit_count, host_recv_zero, run_jit,
    HostVTable, JitBuffer,
};
use libpack::LibPack;
use opt::optimize;
use parser::{parse_expr, parse_expr_with_lib};
use typecheck::typecheck;
use vm::{code_size, compile, run as vm_run, Val};
use wire::{decode_k0b, encode_k0b};

macro_rules! jit_callback {
    ($name:ident($($arg:ident: $arg_ty:ty),*) -> $ret:ty $body:block) => {
        #[cfg(target_arch = "x86_64")]
        extern "win64" fn $name($($arg: $arg_ty),*) -> $ret $body
        #[cfg(not(target_arch = "x86_64"))]
        extern "C" fn $name($($arg: $arg_ty),*) -> $ret $body
    };
}

const PURE_ADD_WIRE: &str = "$ $ λN0 λN0 + @1 @0 #5 #7";
const AGENT_DISPATCH_WIRE: &str = "λN2 ? @0 !1 #42 !2 + @0 #10";
const RUN_AGENT_ZERO_WIRE: &str = "$ λN2 ? @0 !1 #42 !2 + @0 #10 #0";
const RUN_AGENT_FIVE_WIRE: &str = "$ λN2 ? @0 !1 #42 !2 + @0 #10 #5";
const ILLEGAL_PURE_EMIT_WIRE: &str = "λN0 !1 @0";
const PURE_LOOP_SUM_WIRE: &str = "^ #10 #0 + @0 #3";
const PURE_LOOP_10M_WIRE: &str = "^ #10000000 #0 + @0 #3";
const AGENT_THERMOSTAT_WIRE: &str = "$ λN2 ? @0 !1 #99 !2 * @0 #2 ~0";
const ILLEGAL_PURE_RECV_WIRE: &str = "λN0 ~0";
const STATE_COUNTER_WIRE: &str = "^ #5 #0 ] #0 + [ #0 #10";
const ILLEGAL_PURE_LOAD_WIRE: &str = "λN0 [ #0";
const ILLEGAL_STATE_EMIT_WIRE: &str = "λN1 !1 #7";
const QUANT_SCORE_WIRE: &str = "> * + #7 #3 #5 #2";
const BIT_MASK_EQ_WIRE: &str = "= & #13 #7 #5";
const SHR_OVERFLOW_WIRE: &str = "> #100 #64";
const CLAMP_DENSE_WIRE: &str = "C#300#0#255";
const GATE_DENSE_WIRE: &str = "G#10#8#99#0";
const ACCUM_DENSE_WIRE: &str = "A#0#42";
const DOT_SETUP_DENSE_WIRE: &str = "$\\N1$\\N1$\\N1$\\N1K#2#0#16]#17#5]#16#2]#1#4]#0#3";

const AGENT_A_WIRE: &str = "$ λN2 !1 ] #0 + [ #0 @0 ~0";
const AGENT_B_WIRE: &str = "$ λN2 ? - @0 #50 !2 #0 !2 ] #0 + [ #0 #1 ~1";

const GRAPH_STAGE0_WIRE: &str = "$ λN2 !1 + @0 #5 ~0";
const GRAPH_STAGE1_WIRE: &str = "$ λN2 !2 ] #0 + [ #0 @0 ~1";
const GRAPH_STAGE2_WIRE: &str = "$ λN2 !3 $ λN1 $ λN1 @1 ] #0 @1 - @0 [ #0 ~2";
const GRAPH_STAGE3_WIRE: &str = "$ λN2 ? - @0 #8 !4 #0 !4 ] #0 + [ #0 #1 ~3";

fn format_hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn format_events(events: &[Event]) -> String {
    let inner = events
        .iter()
        .map(|e| format!("{e}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{inner}]")
}

fn cmd_check(wire: &str) -> Result<(), String> {
    let expr = parse_expr(wire)?;
    let mut gamma = Vec::new();
    match typecheck(&mut gamma, &expr) {
        Some((eff, ty)) => println!("Some(({eff:?}, {ty:?}))"),
        None => println!("None"),
    }
    Ok(())
}

fn cmd_vm(wire: &str) -> Result<(), String> {
    let expr = parse_expr(wire)?;
    let mut gamma = Vec::new();
    let (eff, ty) = typecheck(&mut gamma, &expr)
        .ok_or_else(|| "typecheck failed (effect escape or type mismatch)".to_string())?;
    let bytecode = compile(&expr);
    let zero_oracle = |_: u64| 0u64;
    let (val, events, mem0) =
        vm_run(10_000, &bytecode, &zero_oracle).ok_or_else(|| "VM execution failed".to_string())?;
    println!(
        "Type: ({eff:?}, {ty:?}) | CodeSize: {} | Result: {val:?} | mem[0]={mem0} | Events: {}",
        code_size(&bytecode),
        format_events(&events)
    );
    Ok(())
}

fn cmd_jit_arm64(dump: bool, wire: Option<&str>) -> Result<(), String> {
    let w = wire.ok_or_else(|| "usage: k0c jit --arch arm64 [--dump] <expr>".to_string())?;
    let expr = parse_expr(w)?;
    let mut gamma = Vec::new();
    let (eff, ty) = typecheck(&mut gamma, &expr)
        .ok_or_else(|| "typecheck failed (effect escape or type mismatch)".to_string())?;
    let opt_expr = optimize(&expr);
    let words = compile_to_arm64_words(&opt_expr)?;
    let bytes = compile_to_arm64_bytes(&opt_expr)?;
    if dump {
        println!(
            "Arch: arm64 | Type: ({eff:?}, {ty:?}) | Opt: {} | Bytes: {} | Hex: {}",
            opt_expr.to_compact(),
            bytes.len(),
            format_hex(&bytes)
        );
    }
    let (val, events, mem0) = arm64_sim::run_arm64_sim(&words, 0, 0)?;
    println!(
        "ARM64 Sim => {val} | mem[0]={mem0} | Events: {}",
        format_events(&events)
    );
    Ok(())
}

fn cmd_test_arm64() -> Result<(), String> {
    // 1. All 19 golden cases (positive & negative)
    let golden_wires = [
        ("pureAdd", PURE_ADD_WIRE, 0u64, Some((12u64, 0u64, 0usize))),
        ("runAgentZero", AGENT_DISPATCH_WIRE, 0, Some((42, 0, 1))),
        ("runAgentFive", r"$\N2?a!1+a#42!2*a#3#5", 0, Some((15, 0, 1))),
        ("pureLoopSum", r"^ #10 #0 + @0 #3", 0, Some((30, 0, 0))),
        ("agentThermostat(0)", AGENT_THERMOSTAT_WIRE, 0, Some((99, 0, 1))),
        ("agentThermostat(7)", AGENT_THERMOSTAT_WIRE, 7, Some((14, 0, 1))),
        ("stateCounter", STATE_COUNTER_WIRE, 0, Some((50, 50, 0))),
        ("illegalPureEmit", ILLEGAL_PURE_EMIT_WIRE, 0, None),
        ("illegalPureRecv", ILLEGAL_PURE_RECV_WIRE, 0, None),
        ("illegalPureLoad", ILLEGAL_PURE_LOAD_WIRE, 0, None),
        ("illegalStateEmit", ILLEGAL_STATE_EMIT_WIRE, 0, None),
        ("quantScore(x=7)", QUANT_SCORE_WIRE, 0, Some((12, 0, 0))),
        ("bitMaskEq(x=13)", BIT_MASK_EQ_WIRE, 0, Some((1, 0, 0))),
        ("shrOverflow(100>>64)", SHR_OVERFLOW_WIRE, 0, Some((0, 0, 0))),
        ("clampDense(300,0,255)", CLAMP_DENSE_WIRE, 0, Some((255, 0, 0))),
        ("gateDense(10,8,99,0)", GATE_DENSE_WIRE, 0, Some((99, 0, 0))),
        ("accumDense(0,42)", ACCUM_DENSE_WIRE, 0, Some((42, 42, 0))),
        ("dotDense(2,0,16=>26)", DOT_SETUP_DENSE_WIRE, 0, Some((26, 3, 0))),
        ("dotAvx64Bit(4,0,16)", r"$\N1 $\N1 K#4#0#16 ]#16#3 ]#0#4294967298", 0, Some((12884901894, 4294967298, 0))),
        ("arenaStoreLoad", r"$\N1 {#1048576 }#0 #77", 0, Some((77, 0, 0))),
        ("arenaDot64Bit(4,0,16)", r"$\N1 $\N1 M#4#0#16 }#16#3 }#0#4294967298", 0, Some((12884901894, 0, 0))),
        ("whileBoundedEarly", r"W #100 #9223372036854775808 ? - #5 & a #1023 & a #1023 | + & a #1023 #1 #9223372036854775808", 0, Some((5, 0, 0))),
        ("illegalPureArena", r"\N0 {#0", 0, None),
        ("arenaByteEndian", r"$\N1 + * B#1 #256 B#0 }#0 #4660", 0, Some((4660, 0, 0))),
        ("arenaStore8Trunc", r"$\N1 $\N1 + B#8 B#9 S#9 #266 S#8 #321", 0, Some((75, 0, 0))),
        ("illegalPureArenaByte", r"\N0 B#0", 0, None),
    ];
    let mut gamma = Vec::new();
    let mut golden_pass = 0usize;
    for (name, w, oracle, exp) in golden_wires {
        let expr = parse_expr(w)?;
        match exp {
            None => {
                if typecheck(&mut gamma, &expr).is_some() {
                    return Err(format!("ARM64 golden {name}: expected typecheck rejection"));
                }
            }
            Some((exp_v, exp_m0, exp_ev)) => {
                typecheck(&mut gamma, &expr).ok_or_else(|| format!("{name} typecheck failed"))?;
                let opt = optimize(&expr);
                let words = compile_to_arm64_words(&opt)?;
                let (v, evs, m0) = arm64_sim::run_arm64_sim(&words, 0, oracle)?;
                let emit_cnt = evs.iter().filter(|e| matches!(e, Event::Emit { .. })).count();
                if (v, m0, emit_cnt) != (exp_v, exp_m0, exp_ev) {
                    return Err(format!(
                        "ARM64 golden {name} mismatch: got ({v}, {m0}, {emit_cnt}) != ({exp_v}, {exp_m0}, {exp_ev})"
                    ));
                }
                let (jv, jevs, jm0) = run_jit(&opt, 0, oracle)?;
                let j_emit = jevs.iter().filter(|e| matches!(e, Event::Emit { .. })).count();
                if (v, m0, emit_cnt) != (jv, jm0, j_emit) {
                    return Err(format!("ARM64 vs x64 mismatch on {name}"));
                }
            }
        }
        golden_pass += 1;
    }

    // 2. All 69 StdLib v2.0 kernels across 11 packs
    let packs = [
        "libs/math.k0lib",
        "libs/nn_quant.k0lib",
        "libs/dsp_state.k0lib",
        "libs/ai_control.k0lib",
        "libs/ai_protocol.k0lib",
        "libs/agents.k0lib",
        "libs/ffi_bridge.k0lib",
        "libs/transformer.k0lib",
        "libs/translator.k0lib",
        "libs/math_adv.k0lib",
        "libs/data_ops.k0lib",
        "libs/rl_bandit.k0lib",
        "libs/graph_search.k0lib",
        "libs/crypto_sched.k0lib",
        "libs/sys_io.k0lib",
        "libs/stats_prob.k0lib",
        "libs/fsm_rules.k0lib",
        "libs/matrix_linalg.k0lib",
        "libs/cache_mem.k0lib",
        "libs/parsing_bytes.k0lib",
        "libs/ui_draw.k0lib",
        "libs/k0_torch.k0lib",
        "libs/k0_ui_kit.k0lib",
        "libs/k0_nn_large.k0lib",
        "libs/k0_search.k0lib",
        "libs/k0_gfx2d.k0lib",
        "libs/k0_ui_pro.k0lib",
        "libs/k0_strings.k0lib",
        "libs/k0_io_ext.k0lib",
        "libs/k0_crypto.k0lib",
        "libs/k0_pqc_lattice.k0lib",
        "libs/k0_sec_defense.k0lib",
        "libs/k0_forensics.k0lib",
        "libs/k0_config_audit.k0lib",
        "libs/k0_audio.k0lib",
        "libs/k0_physics2d.k0lib",
        "libs/k0_physics3d.k0lib",
        "libs/k0_compress.k0lib",
        "libs/k0_db.k0lib",
        "libs/k0_vision.k0lib",
        "libs/k0_datetime.k0lib",
        "libs/k0_color.k0lib",
        "libs/k0_shapes2d.k0lib",
        "libs/k0_shapes3d.k0lib",
        "libs/k0_hud.k0lib",
    ];
    let mut stdlib_pass = 0usize;
    for pack_path in packs {
        let lib = LibPack::load_from_file(Path::new(pack_path))?;
        for entry in &lib.entries {
            let mut arg0 = 42u64;
            let mut oracle = 13u64;
            // Apply 2-arg or 3-arg curried Pure kernels so both x64 and ARM64 execute them
            let test_expr = match &entry.expr {
                Expr::Lam(_, _, l1) => match l1.as_ref() {
                    Expr::Lam(_, _, l2) if matches!(l2.as_ref(), Expr::Lam(_, _, _)) => {
                        arg0 = 0;
                        Expr::App(
                            Box::new(Expr::App(
                                Box::new(Expr::App(
                                    Box::new(entry.expr.clone()),
                                    Box::new(Expr::Lit(100)),
                                )),
                                Box::new(Expr::Lit(200)),
                            )),
                            Box::new(Expr::Lit(128)),
                        )
                    }
                    Expr::Lam(_, _, _) => {
                        arg0 = 0;
                        Expr::App(
                            Box::new(Expr::App(
                                Box::new(entry.expr.clone()),
                                Box::new(Expr::Lit(100)),
                            )),
                            Box::new(Expr::Lit(37)),
                        )
                    }
                    _ => entry.expr.clone(),
                },
                _ => entry.expr.clone(),
            };
            if entry.name == "framed_router" {
                oracle = (7u64 << 40) | 12345;
            } else if entry.name == "ipow" {
                // Keep exp small (<= 16)
                arg0 = 0;
            }
            let opt = if entry.name == "ipow" {
                optimize(&Expr::App(
                    Box::new(Expr::App(
                        Box::new(entry.expr.clone()),
                        Box::new(Expr::Lit(3)),
                    )),
                    Box::new(Expr::Lit(5)),
                ))
            } else {
                optimize(&test_expr)
            };
            let words = compile_to_arm64_words(&opt)?;

            // Initialize scratchpad & arena identically for both ARM64 sim and x64 JIT
            let mut mem_arm = [0u64; 256];
            let mut mem_x64 = [0u64; 256];
            for i in 0..16u64 {
                mem_arm[i as usize] = i + 1;
                mem_arm[16 + i as usize] = i + 2;
                mem_x64[i as usize] = i + 1;
                mem_x64[16 + i as usize] = i + 2;
            }
            let mut arena_arm = vec![0u64; vm::ARENA_LEN];
            let mut arena_x64 = vec![0u64; vm::ARENA_LEN];
            let (av, aevs, am0) = arm64_sim::run_arm64_sim_with_mem_arena(
                &words,
                arg0,
                oracle,
                &mut mem_arm,
                &mut arena_arm,
            )?;

            let x64_bytes = compile_to_bytes(&opt)?;
            let x64_buf = JitBuffer::from_bytes(&x64_bytes)?;
            let x64_fn = x64_buf.as_fn();
            let mut xctx = jit_x64::JitCtx {
                events: Vec::new(),
                oracle_val: oracle,
            };
            let mut vt = HostVTable {
                ctx: (&mut xctx as *mut jit_x64::JitCtx) as *mut u64,
                mem: mem_x64.as_mut_ptr(),
                emit_fn: jit_x64::host_emit_collect,
                recv_fn: jit_x64::host_recv_collect,
                arena: arena_x64.as_mut_ptr(),
            };
            let xv = unsafe { x64_fn(arg0, &mut vt as *mut HostVTable) };
            let xm0 = mem_x64[0];
            if av != xv || am0 != xm0 || aevs != xctx.events {
                return Err(format!(
                    "ARM64 vs x64 mismatch on stdlib '{}': arm=({av}, {am0}, {:?}) x64=({xv}, {xm0}, {:?})",
                    entry.name, aevs, xctx.events
                ));
            }
            stdlib_pass += 1;
        }
    }

    println!(
        "ARM64_SIM_VERIFIED (arm64_sim) goldens={golden_pass}/{} stdlib={stdlib_pass}/{stdlib_pass} (x64 == ARM64 simulator)",
        golden_wires.len()
    );
    Ok(())
}

#[cfg(target_arch = "aarch64")]
fn cmd_test_arm64_native() -> Result<(), String> {
    let golden_wires = [
        ("pureAdd", PURE_ADD_WIRE, 0u64),
        ("runAgentZero", RUN_AGENT_ZERO_WIRE, 0),
        ("runAgentFive", r"$\N2?a!1+a#42!2*a#3#5", 0),
        ("pureLoopSum", r"^ #10 #0 + @0 #3", 0),
        ("agentThermostat(0)", AGENT_THERMOSTAT_WIRE, 0),
        ("agentThermostat(7)", AGENT_THERMOSTAT_WIRE, 7),
        ("stateCounter", STATE_COUNTER_WIRE, 0),
        ("quantScore(x=7)", QUANT_SCORE_WIRE, 0),
        ("bitMaskEq(x=13)", BIT_MASK_EQ_WIRE, 0),
        ("shrOverflow(100>>64)", SHR_OVERFLOW_WIRE, 0),
        ("clampDense(300,0,255)", CLAMP_DENSE_WIRE, 0),
        ("gateDense(10,8,99,0)", GATE_DENSE_WIRE, 0),
        ("accumDense(0,42)", ACCUM_DENSE_WIRE, 0),
        ("dotDense(2,0,16=>26)", DOT_SETUP_DENSE_WIRE, 0),
        ("dotAvx64Bit(4,0,16)", r"$\N1 $\N1 K#4#0#16 ]#16#3 ]#0#4294967298", 0),
        ("arenaStoreLoad", r"$\N1 {#1048576 }#0 #77", 0),
        ("arenaDot64Bit(4,0,16)", r"$\N1 $\N1 M#4#0#16 }#16#3 }#0#4294967298", 0),
        ("whileBoundedEarly", r"W #100 #9223372036854775808 ? - #5 & a #1023 & a #1023 | + & a #1023 #1 #9223372036854775808", 0),
        ("arenaByteEndian", r"$\N1 + * B#1 #256 B#0 }#0 #4660", 0),
        ("arenaStore8Trunc", r"$\N1 $\N1 + B#8 B#9 S#9 #266 S#8 #321", 0),
    ];
    let mut golden_pass = 0usize;
    for (name, wire, oracle) in golden_wires {
        let expr = parse_expr(wire)?;
        let mut gamma = Vec::new();
        if typecheck(&mut gamma, &expr).is_none() {
            return Err(format!("native ARM64 golden {name}: typecheck failed"));
        }
        let opt = optimize(&expr);
        let bytecode = compile(&opt);
        let mut vm_mem = [0u64; 256];
        let mut vm_arena = vec![0u64; vm::ARENA_LEN];
        let (vm_val, vm_events) = vm::run_with_mem_arena_checked(
            1_000_000,
            &bytecode,
            &|_| oracle,
            &mut vm_mem,
            &mut vm_arena,
        )
        .map_err(|e| format!("native ARM64 golden {name}: VM failed: {e:?}"))?;
        let Val::Nat(vm_val) = vm_val else {
            return Err(format!("native ARM64 golden {name}: VM returned a closure"));
        };
        let mut native_mem = [0u64; 256];
        let mut native_arena = vec![0u64; vm::ARENA_LEN];
        let (native_val, native_events, native_mem0) = jit_arm64::run_arm64_native_with_mem_arena(
            &opt,
            0,
            oracle,
            &mut native_mem,
            &mut native_arena,
        )?;
        if native_val != vm_val
            || native_mem0 != vm_mem[0]
            || native_mem != vm_mem
            || native_arena != vm_arena
            || native_events != vm_events
        {
            let mem_diff = (0..256).find(|&i| native_mem[i] != vm_mem[i]).map(|i| format!("mem[{i}]: native={} vm={}", native_mem[i], vm_mem[i]));
            let arena_diff = (0..vm_arena.len()).find(|&i| native_arena[i] != vm_arena[i]).map(|i| format!("arena[{i}]: native={} vm={}", native_arena[i], vm_arena[i]));
            return Err(format!(
                "native ARM64 golden {name} mismatch: native=({native_val}, {native_mem0}, {native_events:?}) VM=({vm_val}, {}, {vm_events:?}) mem_diff={mem_diff:?} arena_diff={arena_diff:?}",
                vm_mem[0]
            ));
        }
        golden_pass += 1;
    }

    let packs = [
        "libs/math.k0lib", "libs/nn_quant.k0lib", "libs/dsp_state.k0lib",
        "libs/ai_control.k0lib", "libs/ai_protocol.k0lib", "libs/agents.k0lib",
        "libs/ffi_bridge.k0lib", "libs/transformer.k0lib", "libs/translator.k0lib",
        "libs/math_adv.k0lib", "libs/data_ops.k0lib", "libs/rl_bandit.k0lib",
        "libs/graph_search.k0lib", "libs/crypto_sched.k0lib", "libs/sys_io.k0lib",
        "libs/stats_prob.k0lib", "libs/fsm_rules.k0lib", "libs/matrix_linalg.k0lib",
        "libs/cache_mem.k0lib", "libs/parsing_bytes.k0lib", "libs/ui_draw.k0lib",
        "libs/k0_torch.k0lib", "libs/k0_ui_kit.k0lib", "libs/k0_nn_large.k0lib",
        "libs/k0_search.k0lib", "libs/k0_gfx2d.k0lib", "libs/k0_ui_pro.k0lib",
        "libs/k0_strings.k0lib", "libs/k0_io_ext.k0lib", "libs/k0_crypto.k0lib",
        "libs/k0_pqc_lattice.k0lib", "libs/k0_sec_defense.k0lib", "libs/k0_forensics.k0lib",
        "libs/k0_config_audit.k0lib", "libs/k0_audio.k0lib", "libs/k0_physics2d.k0lib",
        "libs/k0_physics3d.k0lib", "libs/k0_compress.k0lib", "libs/k0_db.k0lib",
        "libs/k0_vision.k0lib", "libs/k0_datetime.k0lib", "libs/k0_color.k0lib",
        "libs/k0_shapes2d.k0lib", "libs/k0_shapes3d.k0lib", "libs/k0_hud.k0lib",
    ];
    let mut stdlib_pass = 0usize;
    for pack_path in packs {
        let lib = LibPack::load_from_file(Path::new(pack_path))?;
        for entry in &lib.entries {
            let mut arg0 = 42u64;
            let mut oracle = 13u64;
            let test_expr = match &entry.expr {
                Expr::Lam(_, _, l1) => match l1.as_ref() {
                    Expr::Lam(_, _, l2) if matches!(l2.as_ref(), Expr::Lam(_, _, _)) => {
                        arg0 = 0;
                        Expr::App(
                            Box::new(Expr::App(
                                Box::new(Expr::App(
                                    Box::new(entry.expr.clone()),
                                    Box::new(Expr::Lit(100)),
                                )),
                                Box::new(Expr::Lit(200)),
                            )),
                            Box::new(Expr::Lit(128)),
                        )
                    }
                    Expr::Lam(_, _, _) => {
                        arg0 = 0;
                        Expr::App(
                            Box::new(Expr::App(
                                Box::new(entry.expr.clone()),
                                Box::new(Expr::Lit(100)),
                            )),
                            Box::new(Expr::Lit(37)),
                        )
                    }
                    _ => entry.expr.clone(),
                },
                _ => entry.expr.clone(),
            };
            if entry.name == "framed_router" {
                oracle = (7u64 << 40) | 12345;
            } else if entry.name == "ipow" {
                arg0 = 0;
            }
            let opt = if entry.name == "ipow" {
                optimize(&Expr::App(
                    Box::new(Expr::App(
                        Box::new(entry.expr.clone()),
                        Box::new(Expr::Lit(3)),
                    )),
                    Box::new(Expr::Lit(5)),
                ))
            } else {
                optimize(&test_expr)
            };

            let mut vm_mem = [0u64; 256];
            let mut native_mem = [0u64; 256];
            for i in 0..16u64 {
                vm_mem[i as usize] = i + 1;
                vm_mem[16 + i as usize] = i + 2;
                native_mem[i as usize] = i + 1;
                native_mem[16 + i as usize] = i + 2;
            }
            let mut vm_arena = vec![0u64; vm::ARENA_LEN];
            let mut native_arena = vec![0u64; vm::ARENA_LEN];
            let vm_expr = if matches!(&opt, Expr::Lam(_, _, _)) {
                Expr::App(Box::new(opt.clone()), Box::new(Expr::Lit(arg0)))
            } else {
                opt.clone()
            };
            let bytecode = compile(&vm_expr);
            let (vm_val, vm_events) = vm::run_with_mem_arena_checked(
                1_000_000,
                &bytecode,
                &|_| oracle,
                &mut vm_mem,
                &mut vm_arena,
            )
            .map_err(|e| format!("native ARM64 stdlib '{}': VM failed: {e:?}", entry.name))?;
            let Val::Nat(vm_val) = vm_val else {
                return Err(format!(
                    "native ARM64 stdlib '{}': VM returned a closure",
                    entry.name
                ));
            };
            let (native_val, native_events, native_mem0) =
                jit_arm64::run_arm64_native_with_mem_arena(
                    &opt,
                    arg0,
                    oracle,
                    &mut native_mem,
                    &mut native_arena,
                )?;
            if native_val != vm_val
                || native_mem0 != vm_mem[0]
                || native_mem != vm_mem
                || native_arena != vm_arena
                || native_events != vm_events
            {
                return Err(format!("native ARM64 mismatch on stdlib '{}'", entry.name));
            }
            stdlib_pass += 1;
        }
    }

    println!(
        "ARM64_NATIVE_VERIFIED goldens={golden_pass}/{} stdlib={stdlib_pass}/{stdlib_pass} (native aarch64 silicon == VM)",
        golden_wires.len()
    );
    Ok(())
}

fn cmd_jit(dump: bool, wire: Option<&str>) -> Result<(), String> {
    if dump && wire.is_none() {
        for (name, w) in [
            ("pureAdd", PURE_ADD_WIRE),
            ("agentDispatch", AGENT_DISPATCH_WIRE),
            ("stateCounter", STATE_COUNTER_WIRE),
            ("pureLoop10M", PURE_LOOP_10M_WIRE),
        ] {
            let expr = parse_expr(w)?;
            let mut gamma = Vec::new();
            let (eff, ty) = typecheck(&mut gamma, &expr)
                .ok_or_else(|| format!("{name} failed typecheck"))?;
            let opt_expr = optimize(&expr);
            let bytes = compile_to_bytes(&opt_expr)?;
            println!(
                "{name}: type=({eff:?}, {ty:?}) | opt={} | bytes={} | hex={}",
                opt_expr.to_compact(),
                bytes.len(),
                format_hex(&bytes)
            );
        }
        return Ok(());
    }

    let w = wire.ok_or_else(|| "missing expression argument".to_string())?;
    let expr = parse_expr(w)?;
    let mut gamma = Vec::new();
    let (eff, ty) = typecheck(&mut gamma, &expr)
        .ok_or_else(|| "typecheck failed (effect escape or type mismatch)".to_string())?;
    let opt_expr = optimize(&expr);
    let bytes = compile_to_bytes(&opt_expr)?;
    if dump {
        println!(
            "Type: ({eff:?}, {ty:?}) | Opt: {} | Bytes: {} | Hex: {}",
            opt_expr.to_compact(),
            bytes.len(),
            format_hex(&bytes)
        );
    }
    let (res, events, mem0) = run_jit(&opt_expr, 0, 0)?;
    println!(
        "Result: {res} | mem[0]={mem0} | Events: {}",
        format_events(&events)
    );
    Ok(())
}

fn cmd_test_golden() -> Result<(), String> {
    struct GoldenCase {
        name: &'static str,
        wire: &'static str,
        oracle_val: u64,
        expected: Option<(Eff, Ty, u64, Vec<Event>, u64)>,
    }

    let cases = [
        GoldenCase {
            name: "pureAdd",
            wire: PURE_ADD_WIRE,
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 12, vec![], 0)),
        },
        GoldenCase {
            name: "runAgentZero",
            wire: RUN_AGENT_ZERO_WIRE,
            oracle_val: 0,
            expected: Some((
                Eff::Agent,
                Ty::Nat,
                42,
                vec![Event::Emit {
                    channel: 1,
                    payload: 42,
                }],
                0,
            )),
        },
        GoldenCase {
            name: "runAgentFive",
            wire: RUN_AGENT_FIVE_WIRE,
            oracle_val: 0,
            expected: Some((
                Eff::Agent,
                Ty::Nat,
                15,
                vec![Event::Emit {
                    channel: 2,
                    payload: 15,
                }],
                0,
            )),
        },
        GoldenCase {
            name: "pureLoopSum",
            wire: PURE_LOOP_SUM_WIRE,
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 30, vec![], 0)),
        },
        GoldenCase {
            name: "agentThermostat(oracle=0)",
            wire: AGENT_THERMOSTAT_WIRE,
            oracle_val: 0,
            expected: Some((
                Eff::Agent,
                Ty::Nat,
                99,
                vec![
                    Event::Recv { channel: 0, val: 0 },
                    Event::Emit {
                        channel: 1,
                        payload: 99,
                    },
                ],
                0,
            )),
        },
        GoldenCase {
            name: "agentThermostat(oracle=7)",
            wire: AGENT_THERMOSTAT_WIRE,
            oracle_val: 7,
            expected: Some((
                Eff::Agent,
                Ty::Nat,
                14,
                vec![
                    Event::Recv { channel: 0, val: 7 },
                    Event::Emit {
                        channel: 2,
                        payload: 14,
                    },
                ],
                0,
            )),
        },
        GoldenCase {
            name: "stateCounter",
            wire: STATE_COUNTER_WIRE,
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 50, vec![], 50)),
        },
        GoldenCase {
            name: "illegalPureEmit",
            wire: ILLEGAL_PURE_EMIT_WIRE,
            oracle_val: 0,
            expected: None,
        },
        GoldenCase {
            name: "illegalPureRecv",
            wire: ILLEGAL_PURE_RECV_WIRE,
            oracle_val: 0,
            expected: None,
        },
        GoldenCase {
            name: "illegalPureLoad",
            wire: ILLEGAL_PURE_LOAD_WIRE,
            oracle_val: 0,
            expected: None,
        },
        GoldenCase {
            name: "illegalStateEmit",
            wire: ILLEGAL_STATE_EMIT_WIRE,
            oracle_val: 0,
            expected: None,
        },
        GoldenCase {
            name: "quantScore(x=7)",
            wire: QUANT_SCORE_WIRE,
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 12, vec![], 0)),
        },
        GoldenCase {
            name: "bitMaskEq(x=13)",
            wire: BIT_MASK_EQ_WIRE,
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 1, vec![], 0)),
        },
        GoldenCase {
            name: "shrOverflow(100>>64)",
            wire: SHR_OVERFLOW_WIRE,
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 0, vec![], 0)),
        },
        GoldenCase {
            name: "clampDense(300,0,255)",
            wire: CLAMP_DENSE_WIRE,
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 255, vec![], 0)),
        },
        GoldenCase {
            name: "gateDense(10,8,99,0)",
            wire: GATE_DENSE_WIRE,
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 99, vec![], 0)),
        },
        GoldenCase {
            name: "accumDense(0,42)",
            wire: ACCUM_DENSE_WIRE,
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 42, vec![], 42)),
        },
        GoldenCase {
            name: "dotDense(2,0,16=>26)",
            wire: DOT_SETUP_DENSE_WIRE,
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 26, vec![], 3)),
        },
        GoldenCase {
            name: "dotAvx64Bit(4,0,16)",
            wire: r"$\N1 $\N1 K#4#0#16 ]#16#3 ]#0#4294967298",
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 12884901894, vec![], 4294967298)),
        },
        GoldenCase {
            name: "arenaStoreLoad",
            wire: r"$\N1 {#1048576 }#0 #77",
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 77, vec![], 0)),
        },
        GoldenCase {
            name: "arenaDot64Bit(4,0,16)",
            wire: r"$\N1 $\N1 M#4#0#16 }#16#3 }#0#4294967298",
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 12884901894, vec![], 0)),
        },
        GoldenCase {
            name: "whileBoundedEarly",
            wire: r"W #100 #9223372036854775808 ? - #5 & a #1023 & a #1023 | + & a #1023 #1 #9223372036854775808",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 5, vec![], 0)),
        },
        GoldenCase {
            name: "illegalPureArena",
            wire: r"\N0 {#0",
            oracle_val: 0,
            expected: None,
        },
        GoldenCase {
            name: "arenaByteEndian",
            wire: r"$\N1 + * B#1 #256 B#0 }#0 #4660",
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 4660, vec![], 0)),
        },
        GoldenCase {
            name: "arenaStore8Trunc",
            wire: r"$\N1 $\N1 + B#8 B#9 S#9 #266 S#8 #321",
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 75, vec![], 0)),
        },
        GoldenCase {
            name: "illegalPureArenaByte",
            wire: r"\N0 B#0",
            oracle_val: 0,
            expected: None,
        },
        GoldenCase {
            name: "divByZero",
            wire: r"/ #42 #0",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 0, vec![], 0)),
        },
        GoldenCase {
            name: "modByZero",
            wire: r": #42 #0",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 0, vec![], 0)),
        },
        GoldenCase {
            name: "divPow2",
            wire: r"$ \N0 / a #16 #1000",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 62, vec![], 0)),
        },
        GoldenCase {
            name: "modPow2",
            wire: r"$ \N0 : a #16 #1000",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 8, vec![], 0)),
        },
        GoldenCase {
            name: "divMagic3_7_10_60",
            wire: r"$ \N0 + / a #3 + / a #7 + / a #10 / a #60 #100000",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 59284, vec![], 0)),
        },
        GoldenCase {
            name: "divMagic255_360_3329",
            wire: r"$ \N0 + / a #255 + / a #360 / a #3329 #100000",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 699, vec![], 0)),
        },
        GoldenCase {
            name: "modMagic3329",
            wire: r"$ \N0 : a #3329 #100000",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 130, vec![], 0)),
        },
        GoldenCase {
            name: "scevLinearLoop",
            wire: r"^ #10000000 #0 + a #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 30000000, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N0",
            wire: r"^ #0 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 0, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N1",
            wire: r"^ #1 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 3, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N2",
            wire: r"^ #2 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 7, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N3",
            wire: r"^ #3 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 11, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N4",
            wire: r"^ #4 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 15, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N5",
            wire: r"^ #5 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 19, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N7",
            wire: r"^ #7 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 27, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N16",
            wire: r"^ #16 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 63, vec![], 0)),
        },
        GoldenCase {
            name: "unroll4_N100",
            wire: r"^ #100 #0 + a + & a #1 #3",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 399, vec![], 0)),
        },
        GoldenCase {
            name: "highRegPressure14",
            wire: r"$\N0 $\N0 $\N0 $\N0 $\N0 $\N0 $\N0 $\N0 $\N0 $\N0 $\N0 $\N0 $\N0 $\N0 +++++++++++++@0@1@2@3@4@5@6@7@8@9@10@11@12@13 #14 #13 #12 #11 #10 #9 #8 #7 #6 #5 #4 #3 #2 #1",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 105, vec![], 0)),
        },
        GoldenCase {
            name: "phiSwapFib10",
            wire: r"$\N1 ^ #10 #0 $\N1 $\N1 ] #0 @1 ] #1 + [ #0 @0 [ #1 ] #1 #1",
            oracle_val: 0,
            expected: Some((Eff::State, Ty::Nat, 55, vec![], 55)),
        },
        GoldenCase {
            name: "u32BoundaryAdd",
            wire: r"+ #4294967295 #1",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 4294967296, vec![], 0)),
        },
        GoldenCase {
            name: "divModZeroDyn",
            wire: r"$\N0 + / #123 a : #456 a #0",
            oracle_val: 0,
            expected: Some((Eff::Pure, Ty::Nat, 0, vec![], 0)),
        },
    ];

    for c in cases {
        let expr = parse_expr(c.wire)?;
        let k0b = encode_k0b(&expr);
        let decoded = decode_k0b(&k0b)?;
        if decoded != expr {
            return Err(format!("{}: K0B roundtrip mismatch", c.name));
        }
        let mut gamma = Vec::new();
        let tc = typecheck(&mut gamma, &expr);
        match (tc, c.expected) {
            (None, None) => {
                println!(
                    "[PASS] {}: rejected by typechecker (None) | K0B={}B roundtrip=OK",
                    c.name,
                    k0b.len()
                );
            }
            (Some((eff, ty)), Some((exp_eff, exp_ty, exp_val, exp_events, exp_mem0))) => {
                if eff != exp_eff || ty != exp_ty {
                    return Err(format!("{}: type mismatch ({eff:?}, {ty:?})", c.name));
                }
                let bytecode = compile(&expr);
                let oracle_fn = |_: u64| c.oracle_val;
                let fuel = if c.name == "scevLinearLoop" {
                    60_000_000
                } else {
                    1_000
                };
                let (vm_val, vm_events, vm_mem0) = vm_run(fuel, &bytecode, &oracle_fn)
                    .ok_or_else(|| format!("{}: VM failed", c.name))?;
                if vm_val != Val::Nat(exp_val) || vm_events != exp_events || vm_mem0 != exp_mem0 {
                    return Err(format!(
                        "{}: VM mismatch got ({vm_val:?}, {vm_events:?}, mem0={vm_mem0})",
                        c.name
                    ));
                }
                #[cfg(target_arch = "x86_64")]
                {
                    let opt_expr = optimize(&expr);
                    let (jit_val, jit_events, jit_mem0) =
                        run_jit(&opt_expr, 0, c.oracle_val)?;
                    if jit_val != exp_val || jit_events != exp_events || jit_mem0 != exp_mem0 {
                        return Err(format!(
                            "{}: JIT mismatch got ({jit_val}, {jit_events:?}, mem0={jit_mem0})",
                            c.name
                        ));
                    }
                    println!(
                        "[PASS] {}: type=({eff:?}, {ty:?}) | K0B={}B | VM & JIT => {jit_val}, mem[0]={jit_mem0}, events={}",
                        c.name,
                        k0b.len(),
                        format_events(&jit_events)
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                println!(
                    "[PASS] {}: type=({eff:?}, {ty:?}) | K0B={}B | VM => {exp_val}, mem[0]={exp_mem0}, events={}",
                    c.name,
                    k0b.len(),
                    format_events(&exp_events)
                );
            }
            (got, exp) => {
                return Err(format!(
                    "{}: typecheck mismatch got={got:?}, expected={exp:?}",
                    c.name
                ));
            }
        }
    }
    Ok(())
}

#[repr(C)]
struct PipeBus {
    ch0: u64,
    ch1: u64,
    ch2: u64,
}

jit_callback!(pipe_recv_ch0(ctx: *mut u64, _ch: u64) -> u64 {
    unsafe { (*(ctx as *const PipeBus)).ch0 }
});

jit_callback!(pipe_emit_ch1(ctx: *mut u64, _ch: u64, payload: u64) -> u64 {
    unsafe {
        (*(ctx as *mut PipeBus)).ch1 = payload;
    }
    payload
});

jit_callback!(pipe_recv_ch1(ctx: *mut u64, _ch: u64) -> u64 {
    unsafe { (*(ctx as *const PipeBus)).ch1 }
});

jit_callback!(pipe_emit_ch2(ctx: *mut u64, _ch: u64, payload: u64) -> u64 {
    unsafe {
        (*(ctx as *mut PipeBus)).ch2 = payload;
    }
    payload
});

fn compile_agent(wire: &str) -> Result<(JitBuffer, usize), String> {
    let expr = parse_expr(wire)?;
    let mut gamma = Vec::new();
    typecheck(&mut gamma, &expr).ok_or_else(|| "agent failed typecheck".to_string())?;
    let opt_expr = optimize(&expr);
    let bytes = compile_to_bytes(&opt_expr)?;
    let len = bytes.len();
    let buf = JitBuffer::from_bytes(&bytes)?;
    Ok((buf, len))
}

fn cmd_graph(n: u64) -> Result<(), String> {
    let stage_wires = [
        GRAPH_STAGE0_WIRE,
        GRAPH_STAGE1_WIRE,
        GRAPH_STAGE2_WIRE,
        GRAPH_STAGE3_WIRE,
    ];
    let t_c0 = Instant::now();
    let mut agents = Vec::with_capacity(stage_wires.len());
    let mut gamma = Vec::new();
    for w in stage_wires {
        let expr = parse_expr(w)?;
        typecheck(&mut gamma, &expr).ok_or_else(|| format!("graph stage failed typecheck: {w}"))?;
        agents.push(optimize(&expr));
    }
    let bytes = compile_graph_to_bytes(&agents)?;
    let buf = JitBuffer::from_bytes(&bytes)?;
    let compile_us = t_c0.elapsed().as_nanos() as f64 / 1000.0;
    let graph_fn = buf.as_fn();

    let mut mem = vec![0u64; 256 * stage_wires.len()];
    let mut ch4_count: u64 = 0;
    let mut vt = HostVTable {
        ctx: &mut ch4_count as *mut u64,
        mem: mem.as_mut_ptr(),
        emit_fn: host_emit_count,
        recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
    };

    let mut sum_out: u64 = 0;
    let t0 = Instant::now();
    for i in 0..n {
        let out = unsafe { graph_fn(i % 7, &mut vt as *mut HostVTable) };
        sum_out = sum_out.wrapping_add(out);
    }
    let elapsed = t0.elapsed();
    let ms = elapsed.as_secs_f64() * 1000.0;
    let ns_per_pipe = elapsed.as_nanos() as f64 / (n as f64);
    let m_msg_sec = (n as f64) / elapsed.as_secs_f64() / 1_000_000.0;
    println!(
        "GRAPH4 N={n} fused_bytes={} compile_us={compile_us:.3} stage1_mem0={} stage2_mem0={} stage3_alerts={} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_pipe={ns_per_pipe:.2} m_msg_sec={m_msg_sec:.2}",
        bytes.len(),
        mem[256],
        mem[512],
        mem[768]
    );
    Ok(())
}

fn cmd_fuse(n: u64) -> Result<(), String> {
    let expr_a = parse_expr(AGENT_A_WIRE)?;
    let expr_b = parse_expr(AGENT_B_WIRE)?;
    let mut gamma = Vec::new();
    typecheck(&mut gamma, &expr_a).ok_or_else(|| "Agent A failed typecheck".to_string())?;
    typecheck(&mut gamma, &expr_b).ok_or_else(|| "Agent B failed typecheck".to_string())?;

    let opt_a = optimize(&expr_a);
    let opt_b = optimize(&expr_b);
    let bytes = compile_fused_to_bytes(&opt_a, &opt_b, 0, 1)?;
    let buf = JitBuffer::from_bytes(&bytes)?;
    let fused_fn = buf.as_fn();

    let mut mem = [0u64; 512];
    let mut ch2_last: u64 = 0;
    let mut vt = HostVTable {
        ctx: &mut ch2_last as *mut u64,
        mem: mem.as_mut_ptr(),
        emit_fn: host_emit_count,
        recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
    };

    let mut sum_out: u64 = 0;
    let t0 = Instant::now();
    for i in 0..n {
        let out = unsafe { fused_fn(i % 7, &mut vt as *mut HostVTable) };
        sum_out = sum_out.wrapping_add(out);
    }
    let elapsed = t0.elapsed();
    let ms = elapsed.as_secs_f64() * 1000.0;
    let ns_per_hop = elapsed.as_nanos() as f64 / (n as f64);
    let m_msg_sec = (n as f64) / elapsed.as_secs_f64() / 1_000_000.0;
    println!(
        "FUSED N={n} fused_bytes={} agent_a_mem0={} agent_b_alerts={} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_hop={ns_per_hop:.2} m_msg_sec={m_msg_sec:.2}",
        bytes.len(),
        mem[0],
        mem[256]
    );
    Ok(())
}

fn cmd_wire_stats() -> Result<(), String> {
    for (name, wire) in [
        ("pureLoopSum", PURE_LOOP_SUM_WIRE),
        ("stateCounter", STATE_COUNTER_WIRE),
        ("agentThermostat", AGENT_THERMOSTAT_WIRE),
        ("agentA_RunningSum", AGENT_A_WIRE),
        ("agentB_AlertMonitor", AGENT_B_WIRE),
    ] {
        let expr = parse_expr(wire)?;
        let k0b = encode_k0b(&expr);
        let decoded = decode_k0b(&k0b)?;
        if decoded != expr {
            return Err(format!("{name}: K0B roundtrip failed"));
        }
        println!("WIRE {name} k0b_bytes={} a0_text_bytes={}", k0b.len(), wire.len());
    }
    Ok(())
}

fn cmd_pipe(n: u64) -> Result<(), String> {
    let (buf_a, bytes_a) = compile_agent(AGENT_A_WIRE)?;
    let (buf_b, bytes_b) = compile_agent(AGENT_B_WIRE)?;
    let fn_a = buf_a.as_fn();
    let fn_b = buf_b.as_fn();

    let mut mem_a = [0u64; 256];
    let mut mem_b = [0u64; 256];
    let mut bus = PipeBus {
        ch0: 0,
        ch1: 0,
        ch2: 0,
    };

    let mut vt_a = HostVTable {
        ctx: (&mut bus as *mut PipeBus) as *mut u64,
        mem: mem_a.as_mut_ptr(),
        emit_fn: pipe_emit_ch1,
        recv_fn: pipe_recv_ch0,
        arena: std::ptr::null_mut(),
    };
    let mut vt_b = HostVTable {
        ctx: (&mut bus as *mut PipeBus) as *mut u64,
        mem: mem_b.as_mut_ptr(),
        emit_fn: pipe_emit_ch2,
        recv_fn: pipe_recv_ch1,
        arena: std::ptr::null_mut(),
    };

    let mut sum_out: u64 = 0;
    let t0 = Instant::now();
    for i in 0..n {
        unsafe {
            std::ptr::write_volatile(&mut bus.ch0, i % 7);
            fn_a(0, &mut vt_a as *mut HostVTable);
            let out_b = fn_b(0, &mut vt_b as *mut HostVTable);
            sum_out = sum_out.wrapping_add(out_b);
        }
    }
    let elapsed = t0.elapsed();
    let ms = elapsed.as_secs_f64() * 1000.0;
    let ns_per_hop = elapsed.as_nanos() as f64 / (n as f64);
    let m_msg_sec = (n as f64) / elapsed.as_secs_f64() / 1_000_000.0;
    println!(
        "PIPE N={n} bytes_a={bytes_a} bytes_b={bytes_b} agent_a_mem0={} agent_b_alerts={} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_hop={ns_per_hop:.2} m_msg_sec={m_msg_sec:.2}",
        mem_a[0], mem_b[0]
    );
    Ok(())
}

fn cmd_bench(mode: &str, n: u64) -> Result<(), String> {
    match mode {
        "--lib-pipe" => {
            let lib = LibPack::load_from_file(Path::new("libs/std_agents.k0lib"))?;
            let h0 = format!("%{:08x}", (lib.entries[0].hash >> 32) as u32);
            let h1 = format!("%{:08x}", (lib.entries[1].hash >> 32) as u32);
            let h2 = format!("%{:08x}", (lib.entries[2].hash >> 32) as u32);
            let h3 = format!("%{:08x}", (lib.entries[3].hash >> 32) as u32);
            let t_c0 = Instant::now();
            let mut agents = Vec::with_capacity(4);
            let mut gamma = Vec::new();
            for h in [&h0, &h1, &h2, &h3] {
                let expr = parse_expr_with_lib(h, Some(&lib))?;
                typecheck(&mut gamma, &expr).ok_or_else(|| "lib typecheck failed".to_string())?;
                agents.push(optimize(&expr));
            }
            let bytes = compile_graph_to_bytes(&agents)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let compile_us = t_c0.elapsed().as_nanos() as f64 / 1000.0;
            let f = buf.as_fn();

            let mut mem = vec![0u64; 256 * 4];
            let mut ch4_count: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut ch4_count as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let t0 = Instant::now();
            for i in 0..n {
                let out = unsafe { f(i % 7, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(out);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_pipe = elapsed.as_nanos() as f64 / (n as f64);
            let m_msg_sec = (n as f64) / elapsed.as_secs_f64() / 1_000_000.0;
            println!(
                "LIB_PIPE N={n} fused_bytes={} compile_us={compile_us:.3} stage1_mem0={} stage2_mem0={} stage3_alerts={} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_pipe={ns_per_pipe:.2} m_msg_sec={m_msg_sec:.2}",
                bytes.len(),
                mem[256],
                mem[512],
                mem[768]
            );
        }
        "--dot8" => {
            let lib = LibPack::load_from_file(Path::new("libs/std_agents.k0lib"))?;
            let dot_entry = &lib.entries[5]; // quant_dot8
            let opt_expr = optimize(&dot_entry.expr);
            let bytes = compile_to_bytes(&opt_expr)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();

            let mut mem = [0u64; 256];
            for i in 0..8 {
                mem[i] = (i as u64) + 1;        // weights: 1..8
                mem[16 + i] = (i as u64) + 2;   // inputs:  2..9
            }
            let mut dummy: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut dummy as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let mut last_val: u64 = 0;
            let t0 = Instant::now();
            for _ in 0..n {
                last_val = unsafe { f(0, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(last_val);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_call = elapsed.as_nanos() as f64 / (n as f64);
            println!(
                "DOT8 N={n} jit_bytes={} val={last_val} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_call={ns_per_call:.2}",
                bytes.len()
            );
        }
        "--v15-mlp" | "--v15-attn" | "--v15-sgd" => {
            let kname = match mode {
                "--v15-mlp" => "mlp_2layer4",
                "--v15-attn" => "transformer_attn4",
                _ => "sgd_step4",
            };
            let lib = LibPack::load_from_file(Path::new("libs/k0_torch.k0lib"))?;
            let entry = lib
                .entries
                .iter()
                .find(|e| e.name == kname)
                .ok_or_else(|| format!("{kname} not found in libs/k0_torch.k0lib"))?;
            let opt_expr = optimize(&entry.expr);
            let bytes = compile_to_bytes(&opt_expr)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();

            let mut mem = [0u64; 256];
            if kname == "mlp_2layer4" {
                for i in 0..16u64 {
                    mem[i as usize] = (i % 4) + 1;
                    mem[48 + i as usize] = (i % 3) + 2;
                }
                for i in 0..4u64 {
                    mem[16 + i as usize] = 64 + i * 16;
                    mem[20 + i as usize] = 1;
                    mem[64 + i as usize] = i;
                }
            } else if kname == "transformer_attn4" {
                for i in 0..4u64 {
                    mem[i as usize] = 10 + i * 5;
                    mem[16 + i as usize] = 20 + i * 10;
                }
                mem[24] = 42;
            } else {
                // sgd_step4
                for i in 0..4u64 {
                    mem[i as usize] = 100 + i * 10;
                    mem[16 + i as usize] = 200;
                }
            }
            let mut dummy: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut dummy as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let mut last_val: u64 = 0;
            let t0 = Instant::now();
            for _ in 0..n {
                let arg0 = if kname == "sgd_step4" { 2 } else { 0 };
                last_val = unsafe { f(arg0, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(last_val);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_call = elapsed.as_nanos() as f64 / (n as f64);
            println!(
                "V15BENCH kernel={kname} N={n} jit_bytes={} val={last_val} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_call={ns_per_call:.2}",
                bytes.len()
            );
        }
        "--v4-matvec" | "--v4-cb" | "--v4-bswap64" | "--v4-median3" => {
            let (pack_path, kname) = match mode {
                "--v4-matvec" => ("libs/matrix_linalg.k0lib", "matvec4"),
                "--v4-cb" => ("libs/fsm_rules.k0lib", "circuit_breaker"),
                "--v4-bswap64" => ("libs/parsing_bytes.k0lib", "bswap64"),
                _ => ("libs/cache_mem.k0lib", "median3"),
            };
            let lib = LibPack::load_from_file(Path::new(pack_path))?;
            let entry = lib
                .entries
                .iter()
                .find(|e| e.name == kname)
                .ok_or_else(|| format!("{kname} not found in {pack_path}"))?;
            let compiled_expr = if kname == "median3" {
                let Expr::Lam(_, _, l1) = &entry.expr else {
                    return Err("median3 must be Lam".to_string());
                };
                let Expr::Lam(_, _, l2) = l1.as_ref() else {
                    return Err("median3 must be 3-arg Lam".to_string());
                };
                let Expr::Lam(_, _, l3) = l2.as_ref() else {
                    return Err("median3 must be 3-arg Lam".to_string());
                };
                let b1 = opt::subst(0, &Expr::Lit(50), l3);
                let b2 = opt::subst(0, &Expr::Lit(90), &b1);
                optimize(&Expr::Lam(Ty::Nat, Eff::Pure, Box::new(b2)))
            } else {
                optimize(&entry.expr)
            };
            let bytes = compile_to_bytes(&compiled_expr)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();

            let mut mem = [0u64; 256];
            if kname == "matvec4" {
                for i in 0..16u64 {
                    mem[i as usize] = i + 1;
                }
                for i in 0..4u64 {
                    mem[16 + i as usize] = i + 1;
                }
            }
            let mut dummy: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut dummy as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let mut last_val: u64 = 0;
            let t0 = Instant::now();
            for i in 0..n {
                let arg0 = match kname {
                    "matvec4" => 0,
                    "circuit_breaker" => i % 3,
                    "bswap64" => 0x0102030405060708u64.wrapping_add(i),
                    _ => (i * 17) % 120,
                };
                last_val = unsafe { f(arg0, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(last_val);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_call = elapsed.as_nanos() as f64 / (n as f64);
            println!(
                "V4BENCH kernel={kname} N={n} jit_bytes={} val={last_val} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_call={ns_per_call:.2}",
                bytes.len()
            );
        }
        "--v3-ucb" | "--v3-dag-ready" | "--v3-mac" => {
            let (pack_path, kname) = match mode {
                "--v3-ucb" => ("libs/rl_bandit.k0lib", "ucb_select4"),
                "--v3-dag-ready" => ("libs/graph_search.k0lib", "dag_ready_mask8"),
                _ => ("libs/crypto_sched.k0lib", "mac_tag32"),
            };
            let lib = LibPack::load_from_file(Path::new(pack_path))?;
            let entry = lib
                .entries
                .iter()
                .find(|e| e.name == kname)
                .ok_or_else(|| format!("{kname} not found in {pack_path}"))?;
            let compiled_expr = if kname == "mac_tag32" {
                let Expr::Lam(_, _, outer_body) = &entry.expr else {
                    return Err("mac_tag32 must be Lam".to_string());
                };
                let Expr::Lam(_, _, inner_body) = outer_body.as_ref() else {
                    return Err("mac_tag32 must be 2-arg Lam".to_string());
                };
                optimize(&Expr::Lam(
                    Ty::Nat,
                    Eff::Pure,
                    Box::new(opt::subst(0, &Expr::Lit(0xCAFEBABE_12345678), inner_body)),
                ))
            } else {
                optimize(&entry.expr)
            };
            let bytes = compile_to_bytes(&compiled_expr)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();

            let mut mem = [0u64; 256];
            if kname == "ucb_select4" {
                mem[0] = 120;
                mem[1] = 200;
                mem[2] = 180;
                mem[3] = 90;
                mem[4] = 25;
                mem[5] = 10;
                mem[6] = 2;
                mem[7] = 1;
            } else if kname == "dag_ready_mask8" {
                mem[0] = 0b0000_0000;
                mem[1] = 0b0000_0001;
                mem[2] = 0b0000_0001;
                mem[3] = 0b0000_0110;
                mem[4] = 0b0000_1000;
                mem[5] = 0b0001_0000;
                mem[6] = 0b0010_0000;
                mem[7] = 0b0100_0000;
            }
            let mut dummy: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut dummy as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let mut last_val: u64 = 0;
            let t0 = Instant::now();
            for i in 0..n {
                let arg0 = match kname {
                    "ucb_select4" => 0,
                    "dag_ready_mask8" => i & 255,
                    _ => i,
                };
                last_val = unsafe { f(arg0, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(last_val);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_call = elapsed.as_nanos() as f64 / (n as f64);
            println!(
                "V3BENCH kernel={kname} N={n} jit_bytes={} val={last_val} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_call={ns_per_call:.2}",
                bytes.len()
            );
        }
        "--v2-qk16" | "--v2-l2" | "--v2-isqrt" => {
            let (pack_path, kname, arg0) = match mode {
                "--v2-qk16" => ("libs/transformer.k0lib", "qk_score16", 0u64),
                "--v2-l2" => ("libs/math_adv.k0lib", "l2_dist_sq8", 0u64),
                _ => ("libs/math_adv.k0lib", "isqrt32", 1_000_000u64),
            };
            let lib = LibPack::load_from_file(Path::new(pack_path))?;
            let entry = lib
                .entries
                .iter()
                .find(|e| e.name == kname)
                .ok_or_else(|| format!("{kname} not found in {pack_path}"))?;
            let opt_expr = optimize(&entry.expr);
            let bytes = compile_to_bytes(&opt_expr)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();

            let mut mem = [0u64; 256];
            for i in 0..16u64 {
                mem[i as usize] = i + 1;
                mem[16 + i as usize] = i + 3;
            }
            let mut dummy: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut dummy as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let mut last_val: u64 = 0;
            let t0 = Instant::now();
            for _ in 0..n {
                last_val = unsafe { f(arg0, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(last_val);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_call = elapsed.as_nanos() as f64 / (n as f64);
            println!(
                "V2BENCH kernel={kname} N={n} jit_bytes={} val={last_val} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_call={ns_per_call:.2}",
                bytes.len()
            );
        }
        "--dag-diamond" => {
            // Load StdLib packs for 5-node diamond DAG:
            // Node 0 (Router): %2528d769 (framed_router)
            // Node 1 (UrgentWorker): ~2 -> unpack_payload40 (%6f8d943a) -> mem[0]+=1 -> !3 payload
            // Node 2 (AuditTap): ~2 -> budget_guard (%c1766849, cost 1) -> if 1 then mem[1]+=1 else 0
            // Node 3 (NormalWorker): ~1 -> unpack_payload40 (%6f8d943a) -> ema_shift2 (%b1214586) -> !3 ema
            // Node 4 (FanInAggregator): ~3 -> mem[0]+=val -> !4 mem[0]
            let mut lib = LibPack::default();
            for p in ["libs/agents.k0lib", "libs/ai_protocol.k0lib", "libs/ai_control.k0lib", "libs/dsp_state.k0lib"] {
                let loaded = LibPack::load_from_file(Path::new(p))?;
                lib.entries.extend(loaded.entries);
            }
            let n0_src = "%2528d769";
            let n1_src = r"$\N2 $\N2 !3 b A#0#1 $ %6f8d943a ~2";
            let n2_src = r"$\N2 ? $ %c1766849 #1 #0 A#1#1 ~2";
            let n3_src = r"$\N2 !3 $ %b1214586 $ %6f8d943a a ~1";
            let n4_src = r"$\N2 !4 A#0 a ~3";

            let t_c0 = Instant::now();
            let mut nodes = Vec::with_capacity(5);
            let mut gamma = Vec::new();
            for s in [n0_src, n1_src, n2_src, n3_src, n4_src] {
                let expr = parse_expr_with_lib(s, Some(&lib))?;
                typecheck(&mut gamma, &expr).ok_or_else(|| format!("dag typecheck failed: {s}"))?;
                nodes.push(optimize(&expr));
            }
            let bytes = compile_dag_to_bytes(&nodes)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let compile_us = t_c0.elapsed().as_nanos() as f64 / 1000.0;
            let f = buf.as_fn();

            let mut mem = vec![0u64; 256 * 5];
            // Initialize AuditTap (Node 2) budget mem[0] = 500_000
            mem[2 * 256] = 500_000;
            let mut ch4_count: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut ch4_count as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let t0 = Instant::now();
            for i in 0..n {
                let prio = i % 10;
                let payload = (i * 13) & 0xFFFF;
                let frame = (prio << 40) | payload;
                let out = unsafe { f(frame, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(out);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_dag = elapsed.as_nanos() as f64 / (n as f64);
            let m_msg_sec = (n as f64) / elapsed.as_secs_f64() / 1_000_000.0;
            println!(
                "DAG5 N={n} jit_bytes={} compile_us={compile_us:.3} urgent_cnt={} audit_rem={} audit_ok={} normal_ema={} agg_total={} ch4_emits={ch4_count} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_dag={ns_per_dag:.2} m_msg_sec={m_msg_sec:.2}",
                bytes.len(),
                mem[1 * 256],
                mem[2 * 256],
                mem[2 * 256 + 1],
                mem[3 * 256],
                mem[4 * 256]
            );
        }
        "--dot-avx2" | "--dot-scalar" => {
            let use_avx2 = mode == "--dot-avx2";
            let dim = n;
            let x_base = if dim > 16 { 64 } else { 16 };
            let calls = 1_000_000u64;
            let src = format!(r"\N1K#{dim}#0#{x_base}");
            let expr = parse_expr(&src)?;
            let opt_expr = optimize(&expr);
            let bytes = if use_avx2 {
                compile_to_bytes(&opt_expr)?
            } else {
                compile_to_bytes_scalar(&opt_expr)?
            };
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();

            let mut mem = [0u64; 256];
            for i in 0..dim {
                mem[i as usize] = i + 1;
                mem[(x_base + i) as usize] = i + 2;
            }
            let mut dummy: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut dummy as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let mut last_val: u64 = 0;
            let t0 = Instant::now();
            for _ in 0..calls {
                last_val = unsafe { f(0, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(last_val);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_call = elapsed.as_nanos() as f64 / (calls as f64);
            println!(
                "DOT{} avx2={} N={calls} jit_bytes={} val={last_val} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_call={ns_per_call:.2}",
                dim,
                use_avx2,
                bytes.len()
            );
        }
        "--dot16" => {
            let lib = LibPack::load_from_file(Path::new("libs/nn_quant.k0lib"))?;
            let entry = lib
                .entries
                .iter()
                .find(|e| e.name == "quant_dot16")
                .ok_or_else(|| "quant_dot16 not found in libs/nn_quant.k0lib".to_string())?;
            let opt_expr = optimize(&entry.expr);
            let bytes = compile_to_bytes(&opt_expr)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();

            let mut mem = [0u64; 256];
            for i in 0..16u64 {
                mem[i as usize] = i + 1;
                mem[16 + i as usize] = i + 2;
            }
            let mut dummy: u64 = 0;
            let mut vt = HostVTable {
                ctx: &mut dummy as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let mut last_val: u64 = 0;
            let t0 = Instant::now();
            for _ in 0..n {
                last_val = unsafe { f(0, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(last_val);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_call = elapsed.as_nanos() as f64 / (n as f64);
            println!(
                "DOT16 N={n} jit_bytes={} val={last_val} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_call={ns_per_call:.2}",
                bytes.len()
            );
        }
        "--framed-router" => {
            #[repr(C)]
            struct RouterCtx {
                urgent: u64,
                normal: u64,
                oracle: u64,
            }
jit_callback!(router_emit(ctx: *mut u64, ch: u64, payload: u64) -> u64 {
                unsafe {
                    let r = &mut *(ctx as *mut RouterCtx);
                    if ch == 2 {
                        r.urgent += 1;
                    } else {
                        r.normal += 1;
                    }
                }
                payload
            });
jit_callback!(router_recv(ctx: *mut u64, _ch: u64) -> u64 {
                unsafe { (*(ctx as *const RouterCtx)).oracle }
            });

            let lib = LibPack::load_from_file(Path::new("libs/agents.k0lib"))?;
            let entry = lib
                .entries
                .iter()
                .find(|e| e.name == "framed_router")
                .ok_or_else(|| "framed_router not found in libs/agents.k0lib".to_string())?;
            let opt_expr = optimize(&entry.expr);
            let bytes = compile_to_bytes(&opt_expr)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();

            let mut mem = [0u64; 256];
            let mut rctx = RouterCtx {
                urgent: 0,
                normal: 0,
                oracle: 0,
            };
            let mut vt = HostVTable {
                ctx: (&mut rctx as *mut RouterCtx) as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: router_emit,
                recv_fn: router_recv,
        arena: std::ptr::null_mut(),
            };
            let mut sum_out: u64 = 0;
            let t0 = Instant::now();
            for i in 0..n {
                let prio = i % 10;
                rctx.oracle = (prio << 40) | i;
                let out = unsafe { f(0, &mut vt as *mut HostVTable) };
                sum_out = sum_out.wrapping_add(out);
            }
            let elapsed = t0.elapsed();
            let ms = elapsed.as_secs_f64() * 1000.0;
            let ns_per_call = elapsed.as_nanos() as f64 / (n as f64);
            let m_msg_sec = (n as f64) / elapsed.as_secs_f64() / 1_000_000.0;
            println!(
                "ROUTER N={n} jit_bytes={} urgent={} normal={} sum_out={sum_out} elapsed_ms={ms:.3} ns_per_call={ns_per_call:.2} m_msg_sec={m_msg_sec:.2}",
                bytes.len(),
                rctx.urgent,
                rctx.normal
            );
        }
        "--loop-10m" => {
            let t_c0 = Instant::now();
            let expr = parse_expr(PURE_LOOP_10M_WIRE)?;
            let mut gamma = Vec::new();
            typecheck(&mut gamma, &expr).ok_or_else(|| "typecheck failed".to_string())?;
            let opt_expr = optimize(&expr);
            let bytes = compile_to_bytes(&opt_expr)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let compile_us = t_c0.elapsed().as_nanos() as f64 / 1000.0;

            let jit_fn = buf.as_fn();
            let mut dummy: u64 = 0;
            let mut mem = [0u64; 256];
            let mut vtable = HostVTable {
                ctx: &mut dummy as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: host_emit_count,
                recv_fn: host_recv_zero,
        arena: std::ptr::null_mut(),
            };
            let t_e0 = Instant::now();
            let res = unsafe { jit_fn(0, &mut vtable as *mut HostVTable) };
            let exec_ms = t_e0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "LOOP10M bytes={} compile_us={compile_us:.3} result={res} exec_ms={exec_ms:.3}",
                bytes.len()
            );
        }
        _ => return Err(format!("unknown bench mode '{mode}'")),
    }
    let _ = n;
    Ok(())
}

#[repr(C)]
struct DaemonCtx {
    events_count: u64,
    oracle_val: u64,
}

jit_callback!(daemon_emit_count(ctx: *mut u64, _ch: u64, payload: u64) -> u64 {
    unsafe {
        let dctx = &mut *(ctx as *mut DaemonCtx);
        dctx.events_count += 1;
    }
    payload
});

jit_callback!(daemon_recv(ctx: *mut u64, _ch: u64) -> u64 {
    unsafe { (*(ctx as *const DaemonCtx)).oracle_val }
});

struct CachedKernel {
    buf: JitBuffer,
    batch_buf: Option<JitBuffer>,
    mem: Vec<u64>,
    vm_mem: [u64; 256],
    expr: Option<Expr>,
    callable_eff: Eff,
    uses_arena: bool,
}

fn expr_uses_arena(expr: &Expr) -> bool {
    match expr {
        Expr::ArenaLoad(_)
        | Expr::ArenaStore(_, _)
        | Expr::ArenaLoad8(_)
        | Expr::ArenaStore8(_, _)
        | Expr::ArenaDot(_, _, _)
        | Expr::ArenaLoad32(_)
        | Expr::ArenaStore32(_, _)
        | Expr::F32DotW(_, _, _)
        | Expr::F32DotA(_, _, _)
        | Expr::I8DotW(_, _, _)
        | Expr::I8DotA(_, _, _) => true,
        Expr::Var(_) | Expr::Lit(_) | Expr::Recv(_) => false,
        Expr::Emit(_, e)
        | Expr::Load(e)
        | Expr::Lam(_, _, e)
        | Expr::FSqrt(e)
        | Expr::FFromI(e)
        | Expr::FToI(e)
        | Expr::WeightLoad32(e)
        | Expr::InLoad32(e) => expr_uses_arena(e),
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b)
        | Expr::Div(a, b)
        | Expr::Mod(a, b)
        | Expr::Store(a, b)
        | Expr::App(a, b)
        | Expr::FAdd(a, b)
        | Expr::FSub(a, b)
        | Expr::FMul(a, b)
        | Expr::FDiv(a, b)
        | Expr::FLt(a, b)
        | Expr::OutStore32(a, b) => expr_uses_arena(a) || expr_uses_arena(b),
        Expr::Ifz(a, b, c) | Expr::Loop(a, b, c) | Expr::WhileBounded(a, b, c) => {
            expr_uses_arena(a) || expr_uses_arena(b) || expr_uses_arena(c)
        }
    }
}

fn format_hex_compact(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect::<String>()
}

fn parse_hex_bytes(hex: &str) -> Result<Vec<u8>, String> {
    if hex.len() % 2 != 0 {
        return Err("odd hex length".to_string());
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for i in (0..hex.len()).step_by(2) {
        let b = u8::from_str_radix(&hex[i..i + 2], 16)
            .map_err(|e| format!("invalid hex byte: {e}"))?;
        out.push(b);
    }
    Ok(out)
}

fn cmd_lib_build(out_path: &str) -> Result<(), String> {
    let mut pack = LibPack::default();
    let specs = [
        ("calibrator", r"$\N2!1+a#5~0"),
        ("running_sum", r"$\N2!2A#0a~1"),
        ("delta_filter", r"$\N2!3$\N1$\N1b]#0b-a[#0~2"),
        ("alert_monitor", r"$\N2Ga#8!4A#0#1!4#0~3"),
        ("clamp_u8", r"\N0Ca#0#255"),
        ("quant_dot8", r"\N1K#8#0#16"),
    ];
    let mut gamma = Vec::new();
    for (name, dense_src) in specs {
        let expr = parse_expr(dense_src)?;
        let (eff, _ty) =
            typecheck(&mut gamma, &expr).ok_or_else(|| format!("{name} failed typecheck"))?;
        pack.add_kernel(name, eff, expr);
    }
    let path = Path::new(out_path);
    pack.save_to_file(path)?;
    let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    println!("LIB_BUILT path={out_path} entries={} size_bytes={file_size}", pack.entries.len());
    for e in &pack.entries {
        println!(
            "  {:<14} eff={:?} k0b={}B hash=%{:016x} (short=%{:08x})",
            e.name,
            e.eff,
            e.k0b.len(),
            e.hash,
            (e.hash >> 32) as u32
        );
    }
    Ok(())
}

fn cmd_daemon() -> Result<(), String> {
    use std::collections::HashMap;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut cache: HashMap<String, CachedKernel> = HashMap::new();
    let mut lib = LibPack::default();
    let mut arena = vec![0u64; vm::ARENA_LEN];
    let mut arena_hi: usize = 0;
    let mut vm_arena = vec![0u64; vm::ARENA_LEN];

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "QUIT" {
            break;
        }
        let parts: Vec<&str> = trimmed.splitn(3, ' ').collect();
        match parts[0] {
            "LIB_LOAD" => {
                if parts.len() < 2 {
                    writeln!(out, "ERR usage: LIB_LOAD <path>").ok();
                } else {
                    let path_str = trimmed["LIB_LOAD".len()..].trim();
                    match LibPack::load_from_file(Path::new(path_str)) {
                        Ok(loaded) => {
                            let n = loaded.entries.len();
                            for e in loaded.entries {
                                lib.entries.push(e);
                            }
                            writeln!(out, "OK_LIB {n}").ok();
                        }
                        Err(e) => {
                            writeln!(out, "ERR {e}").ok();
                        }
                    }
                }
            }
            "LIB_LIST" => {
                let items: Vec<String> = lib
                    .entries
                    .iter()
                    .map(|e| format!("{}=%{:08x}", e.name, (e.hash >> 32) as u32))
                    .collect();
                writeln!(out, "OK_LIST {}", items.join(" ")).ok();
            }
            "MEM_SET" => {
                let mparts: Vec<&str> = trimmed.split_whitespace().collect();
                if mparts.len() < 4 {
                    writeln!(out, "ERR usage: MEM_SET <name> <slot> <val>").ok();
                } else {
                    let name = mparts[1];
                    let slot = mparts[2].parse::<usize>().unwrap_or(0);
                    let val = mparts[3].parse::<u64>().unwrap_or(0);
                    if let Some(k) = cache.get_mut(name) {
                        if slot < k.mem.len() {
                            k.mem[slot] = val;
                            if slot < k.vm_mem.len() {
                                k.vm_mem[slot] = val;
                            }
                            writeln!(out, "OK_MEM").ok();
                        } else {
                            writeln!(out, "ERR slot {slot} out of range").ok();
                        }
                    } else {
                        writeln!(out, "ERR unknown kernel '{name}'").ok();
                    }
                }
            }
            "ARENA_SET" => {
                let mparts: Vec<&str> = trimmed.split_whitespace().collect();
                if mparts.len() < 3 {
                    writeln!(out, "ERR usage: ARENA_SET <idx> <val>").ok();
                } else {
                    let idx = (mparts[1].parse::<usize>().unwrap_or(0)) & vm::ARENA_MASK;
                    let val = mparts[2].parse::<u64>().unwrap_or(0);
                    arena[idx] = val;
                    vm_arena[idx] = val;
                    if val != 0 {
                        arena_hi = arena_hi.max(idx + 1);
                    }
                    writeln!(out, "OK_ARENA").ok();
                }
            }
            "ARENA_GET" => {
                let mparts: Vec<&str> = trimmed.split_whitespace().collect();
                if mparts.len() < 2 {
                    writeln!(out, "ERR usage: ARENA_GET <idx>").ok();
                } else {
                    let idx = (mparts[1].parse::<usize>().unwrap_or(0)) & vm::ARENA_MASK;
                    writeln!(out, "OK_ARENA_VAL {}", arena[idx]).ok();
                }
            }
            "ARENA_ZERO" => {
                arena.fill(0);
                vm_arena.fill(0);
                writeln!(out, "OK_ARENA").ok();
            }
            "LOAD" => {
                if parts.len() < 3 {
                    writeln!(out, "ERR usage: LOAD <name> <a0_text>").ok();
                } else {
                    let name = parts[1];
                    let wire = parts[2];
                    let t0 = Instant::now();
                    match parse_expr_with_lib(wire, Some(&lib)).and_then(|expr| {
                        let mut gamma = Vec::new();
                        let (eff, ty) = typecheck(&mut gamma, &expr)
                            .ok_or_else(|| "typecheck failed".to_string())?;
                        let k0b = encode_k0b(&expr);
                        let opt_expr = optimize(&expr);
                        let bytes = compile_to_bytes(&opt_expr)?;
                        let jit_len = bytes.len();
                        let buf = JitBuffer::from_bytes(&bytes)?;
                        let us = t0.elapsed().as_nanos() as f64 / 1000.0;
                        Ok((eff, ty, k0b, jit_len, us, buf, expr))
                    }) {
                        Ok((eff, ty, k0b, jit_len, us, buf, expr)) => {
                            let callable_eff = match &ty {
                                Ty::Fn(_, fe, _) => *fe,
                                Ty::Nat => eff,
                            };
                            let uses_arena = expr_uses_arena(&expr);
                            cache.insert(
                                name.to_string(),
                                CachedKernel {
                                    buf,
                                    batch_buf: None,
                                    mem: vec![0u64; 256],
                                    vm_mem: [0u64; 256],
                                    expr: Some(expr),
                                    callable_eff,
                                    uses_arena,
                                },
                            );
                            writeln!(
                                out,
                                "OK {eff:?} {} {} {jit_len} {us:.3} {}",
                                ty.to_compact(),
                                k0b.len(),
                                format_hex_compact(&k0b)
                            )
                            .ok();
                        }
                        Err(e) => {
                            writeln!(out, "ERR {e}").ok();
                        }
                    }
                }
            }
            "LOAD_K0B" => {
                if parts.len() < 3 {
                    writeln!(out, "ERR usage: LOAD_K0B <name> <k0b_hex>").ok();
                } else {
                    let name = parts[1];
                    let hex_str = parts[2];
                    let t0 = Instant::now();
                    match parse_hex_bytes(hex_str).and_then(|k0b| {
                        let expr = decode_k0b(&k0b)?;
                        let mut gamma = Vec::new();
                        let (eff, ty) = typecheck(&mut gamma, &expr)
                            .ok_or_else(|| "typecheck failed".to_string())?;
                        let opt_expr = optimize(&expr);
                        let bytes = compile_to_bytes(&opt_expr)?;
                        let jit_len = bytes.len();
                        let buf = JitBuffer::from_bytes(&bytes)?;
                        let us = t0.elapsed().as_nanos() as f64 / 1000.0;
                        Ok((eff, ty, k0b, jit_len, us, buf, expr))
                    }) {
                        Ok((eff, ty, k0b, jit_len, us, buf, expr)) => {
                            let callable_eff = match &ty {
                                Ty::Fn(_, fe, _) => *fe,
                                Ty::Nat => eff,
                            };
                            let uses_arena = expr_uses_arena(&expr);
                            cache.insert(
                                name.to_string(),
                                CachedKernel {
                                    buf,
                                    batch_buf: None,
                                    mem: vec![0u64; 256],
                                    vm_mem: [0u64; 256],
                                    expr: Some(expr),
                                    callable_eff,
                                    uses_arena,
                                },
                            );
                            writeln!(
                                out,
                                "OK {eff:?} {} {} {jit_len} {us:.3} {}",
                                ty.to_compact(),
                                k0b.len(),
                                format_hex_compact(&k0b)
                            )
                            .ok();
                        }
                        Err(e) => {
                            writeln!(out, "ERR {e}").ok();
                        }
                    }
                }
            }
            "DAG" => {
                if parts.len() < 3 {
                    writeln!(out, "ERR usage: DAG <name> <n0> ;; <n1> ...").ok();
                } else {
                    let name = parts[1];
                    let nodes_raw: Vec<&str> = parts[2].split(";;").map(|s| s.trim()).collect();
                    let t0 = Instant::now();
                    let mut nodes = Vec::with_capacity(nodes_raw.len());
                    let mut gamma = Vec::new();
                    let mut err: Option<String> = None;
                    for s in &nodes_raw {
                        match parse_expr_with_lib(s, Some(&lib)) {
                            Ok(expr) => match typecheck(&mut gamma, &expr) {
                                Some(_) => nodes.push(optimize(&expr)),
                                None => {
                                    err = Some(format!("typecheck failed on DAG node: {s}"));
                                    break;
                                }
                            },
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = err {
                        writeln!(out, "ERR {e}").ok();
                    } else {
                        match compile_dag_to_bytes(&nodes)
                            .and_then(|bytes| Ok((bytes.len(), JitBuffer::from_bytes(&bytes)?)))
                        {
                            Ok((jit_len, buf)) => {
                                let us = t0.elapsed().as_nanos() as f64 / 1000.0;
                                let n_nodes = nodes_raw.len();
                                cache.insert(
                                    name.to_string(),
                                    CachedKernel {
                                        buf,
                                        batch_buf: None,
                                        mem: vec![0u64; 256 * n_nodes],
                                        vm_mem: [0u64; 256],
                                        expr: None,
                                        callable_eff: Eff::Agent,
                                        uses_arena: false,
                                    },
                                );
                                writeln!(out, "OK_DAG {n_nodes} {jit_len} {us:.3}").ok();
                            }
                            Err(e) => {
                                writeln!(out, "ERR {e}").ok();
                            }
                        }
                    }
                }
            }
            "GRAPH" => {
                if parts.len() < 3 {
                    writeln!(out, "ERR usage: GRAPH <name> <s0> || <s1> ...").ok();
                } else {
                    let name = parts[1];
                    let stages_raw: Vec<&str> = parts[2].split("||").map(|s| s.trim()).collect();
                    let t0 = Instant::now();
                    let mut agents = Vec::with_capacity(stages_raw.len());
                    let mut gamma = Vec::new();
                    let mut err: Option<String> = None;
                    for s in &stages_raw {
                        match parse_expr_with_lib(s, Some(&lib)) {
                            Ok(expr) => match typecheck(&mut gamma, &expr) {
                                Some(_) => agents.push(optimize(&expr)),
                                None => {
                                    err = Some(format!("typecheck failed on stage: {s}"));
                                    break;
                                }
                            },
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = err {
                        writeln!(out, "ERR {e}").ok();
                    } else {
                        match compile_graph_to_bytes(&agents)
                            .and_then(|bytes| Ok((bytes.len(), JitBuffer::from_bytes(&bytes)?)))
                        {
                            Ok((jit_len, buf)) => {
                                let us = t0.elapsed().as_nanos() as f64 / 1000.0;
                                let n_stages = stages_raw.len();
                                cache.insert(
                                    name.to_string(),
                                    CachedKernel {
                                        buf,
                                        batch_buf: None,
                                        mem: vec![0u64; 256 * n_stages],
                                        vm_mem: [0u64; 256],
                                        expr: None,
                                        callable_eff: Eff::Agent,
                                        uses_arena: false,
                                    },
                                );
                                writeln!(out, "OK_GRAPH {n_stages} {jit_len} {us:.3}").ok();
                            }
                            Err(e) => {
                                writeln!(out, "ERR {e}").ok();
                            }
                        }
                    }
                }
            }
            "RUN_IO" => {
                struct IoCtx {
                    ch0: u64,
                    ch11: u64,
                    emits: Vec<(u64, u64)>,
                }
jit_callback!(io_emit(ctx: *mut u64, ch: u64, payload: u64) -> u64 {
                    unsafe {
                        let ictx = &mut *(ctx as *mut IoCtx);
                        ictx.emits.push((ch, payload));
                    }
                    payload
                });
jit_callback!(io_recv(ctx: *mut u64, ch: u64) -> u64 {
                    unsafe {
                        let ictx = &*(ctx as *const IoCtx);
                        if ch == 0 {
                            ictx.ch0
                        } else {
                            ictx.ch11
                        }
                    }
                });
                let rparts: Vec<&str> = trimmed.split_whitespace().collect();
                if rparts.len() < 4 {
                    writeln!(out, "ERR usage: RUN_IO <name> <arg0> <ch0> [ch11]").ok();
                } else {
                    let name = rparts[1];
                    let arg0 = rparts[2].parse::<u64>().unwrap_or(0);
                    let ch0 = rparts[3].parse::<u64>().unwrap_or(0);
                    let ch11 = rparts.get(4).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                    if let Some(k) = cache.get_mut(name) {
                        let mut ictx = IoCtx {
                            ch0,
                            ch11,
                            emits: Vec::new(),
                        };
                        let mut vt = HostVTable {
                            ctx: (&mut ictx as *mut IoCtx) as *mut u64,
                            mem: k.mem.as_mut_ptr(),
                            emit_fn: io_emit,
                            recv_fn: io_recv,
                            arena: arena.as_mut_ptr(),
                        };
                        let f = k.buf.as_fn();
                        let val = unsafe { f(arg0, &mut vt as *mut HostVTable) };
                        if k.uses_arena {
                            arena_hi = arena.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1);
                        }
                        let ev_str: Vec<String> = ictx
                            .emits
                            .iter()
                            .map(|(c, p)| format!("{c}:{p}"))
                            .collect();
                        writeln!(
                            out,
                            "RES_IO {val} {} {}",
                            k.mem[0],
                            if ev_str.is_empty() { "-".to_string() } else { ev_str.join(",") }
                        )
                        .ok();
                    } else {
                        writeln!(out, "ERR unknown kernel '{name}'").ok();
                    }
                }
            }
            "RUN" => {
                let rparts: Vec<&str> = trimmed.split_whitespace().collect();
                if rparts.len() < 3 {
                    writeln!(out, "ERR usage: RUN <name> <arg0> [oracle_val]").ok();
                } else {
                    let name = rparts[1];
                    let arg0 = rparts[2].parse::<u64>().unwrap_or(0);
                    let oracle = rparts.get(3).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                    if let Some(k) = cache.get_mut(name) {
                        let mut dctx = DaemonCtx {
                            events_count: 0,
                            oracle_val: oracle,
                        };
                        let mut vt = HostVTable {
                            ctx: (&mut dctx as *mut DaemonCtx) as *mut u64,
                            mem: k.mem.as_mut_ptr(),
                            emit_fn: daemon_emit_count,
                            recv_fn: daemon_recv,
                            arena: arena.as_mut_ptr(),
                        };
                        let f = k.buf.as_fn();
                        let val = unsafe { f(arg0, &mut vt as *mut HostVTable) };
                        if k.uses_arena {
                            arena_hi = arena.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1);
                        }
                        writeln!(out, "RES {val} {} {}", k.mem[0], dctx.events_count).ok();
                    } else {
                        writeln!(out, "ERR unknown kernel '{name}'").ok();
                    }
                }
            }
            "VM_RUN" => {
                let rparts: Vec<&str> = trimmed.split_whitespace().collect();
                if rparts.len() < 3 {
                    writeln!(out, "ERR usage: VM_RUN <name> <arg0> [oracle_val]").ok();
                } else {
                    let name = rparts[1];
                    let arg0 = rparts[2].parse::<u64>().unwrap_or(0);
                    let oracle = rparts.get(3).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                    if let Some(k) = cache.get_mut(name) {
                        if let Some(ref expr) = k.expr {
                            let applied = match expr {
                                Expr::Lam(_, _, _) => Expr::App(
                                    Box::new(expr.clone()),
                                    Box::new(Expr::Lit(arg0)),
                                ),
                                other => other.clone(),
                            };
                            let bytecode = compile(&applied);
                            let oracle_fn = |_: u64| oracle;
                            match vm::run_with_mem_arena(1_000_000, &bytecode, &oracle_fn, &mut k.vm_mem, &mut vm_arena) {
                                Some((Val::Nat(v), evs)) => {
                                    let ev_cnt = evs
                                        .iter()
                                        .filter(|e| matches!(e, Event::Emit { .. }))
                                        .count();
                                    writeln!(out, "RES {v} {} {ev_cnt}", k.vm_mem[0]).ok();
                                }
                                Some((Val::Clos(_, _), _)) => {
                                    writeln!(out, "ERR VM returned closure (curried fn needs applied wrapper)").ok();
                                }
                                None => {
                                    writeln!(out, "ERR VM execution failed").ok();
                                }
                            }
                        } else {
                            writeln!(out, "ERR VM_RUN not supported for GRAPH '{name}'").ok();
                        }
                    } else {
                        writeln!(out, "ERR unknown kernel '{name}'").ok();
                    }
                }
            }
            "CPU_CORES" => {
                let n = std::thread::available_parallelism()
                    .map(|v| v.get())
                    .unwrap_or(1)
                    .max(1);
                writeln!(out, "CORES {n}").ok();
            }
            "PAR_RUN" => {
                let rparts: Vec<&str> = trimmed.split_whitespace().collect();
                if rparts.len() < 5 {
                    writeln!(out, "ERR usage: PAR_RUN <name> <threads> <total_calls> <arg0>").ok();
                } else {
                    let name = rparts[1];
                    let threads = rparts[2].parse::<usize>().unwrap_or(1);
                    let total_calls = rparts[3].parse::<u64>().unwrap_or(0);
                    let arg0 = rparts[4].parse::<u64>().unwrap_or(0);
                    if let Some(k) = cache.get_mut(name) {
                        if k.callable_eff == Eff::Agent {
                            writeln!(out, "ERR par_requires_no_io").ok();
                        } else {
                            if k.batch_buf.is_none() {
                                if let Some(ref expr) = k.expr {
                                    let opt_expr = optimize(expr);
                                    if let Ok(b_bytes) = jit_x64::compile_batch_x64(&opt_expr) {
                                        if let Ok(bb) = JitBuffer::from_bytes(&b_bytes) {
                                            k.batch_buf = Some(bb);
                                        }
                                    }
                                }
                            }
                            let mut init_mem = [0u64; 256];
                            let n_copy = k.mem.len().min(256);
                            init_mem[..n_copy].copy_from_slice(&k.mem[..n_copy]);
                            let init_arena = if k.uses_arena {
                                Some(&arena[..arena_hi])
                            } else {
                                None
                            };
                            let st = par_exec::run_parallel_batch_jit(
                                k.buf.as_fn(),
                                k.batch_buf.as_ref().map(|b| b.as_batch_fn()),
                                &init_mem,
                                init_arena,
                                arg0,
                                threads,
                                total_calls,
                            );
                            let compute_ms = (st.elapsed_ns as f64) / 1_000_000.0;
                            let mops = if st.elapsed_ns > 0 {
                                (st.total_calls as f64) * 1000.0 / (st.elapsed_ns as f64)
                            } else {
                                0.0
                            };
                            writeln!(
                                out,
                                "PAR_OK threads={} calls={} compute_ms={compute_ms:.3} mops={mops:.3} last={} checksum={}",
                                st.threads, st.total_calls, st.last_result, st.checksum
                            )
                            .ok();
                        }
                    } else {
                        writeln!(out, "ERR unknown kernel '{name}'").ok();
                    }
                }
            }
            "RESET" => {
                if parts.len() < 2 {
                    writeln!(out, "ERR usage: RESET <name>").ok();
                } else if let Some(k) = cache.get_mut(parts[1]) {
                    k.mem.fill(0);
                    k.vm_mem.fill(0);
                    writeln!(out, "OK_RESET").ok();
                } else {
                    writeln!(out, "ERR unknown kernel '{}'", parts[1]).ok();
                }
            }
            other => {
                writeln!(out, "ERR unknown command '{other}'").ok();
            }
        }
        out.flush().ok();
    }
    Ok(())
}

fn cmd_codegen_stats() -> Result<(), String> {
    let forced_expr = parse_expr(r"\N0 ^ #10000000 #0 + a + & a #1 #3")?;
    let forced_opt = optimize(&forced_expr);
    let (f_bytes, f_spills) = jit_x64::jit_codegen_stats(&forced_opt)?;
    let (fs_bytes, fs_spills, fs_w32) = jit_x64_ssa::ssa_codegen_stats(&forced_opt)?;
    println!("CODEGEN_STATS kernel=forcedLoop10m tree_bytes={f_bytes} tree_spills={f_spills} ssa_bytes={fs_bytes} ssa_spills={fs_spills} w32_ops={fs_w32}");

    for (pack, kname) in [
        ("libs/k0_color.k0lib", "color_hsv_to_rgb"),
        ("libs/k0_shapes2d.k0lib", "shape2d_point_in_poly"),
        ("libs/k0_shapes3d.k0lib", "shape3d_transform"),
    ] {
        let lp = LibPack::load_from_file(Path::new(pack))?;
        let entry = lp
            .entries
            .iter()
            .find(|e| e.name == kname)
            .ok_or_else(|| format!("missing {kname} in {pack}"))?;
        let applied = Expr::App(
            Box::new(Expr::App(
                Box::new(Expr::App(
                    Box::new(entry.expr.clone()),
                    Box::new(Expr::Lit(100)),
                )),
                Box::new(Expr::Lit(200)),
            )),
            Box::new(Expr::Lit(128)),
        );
        let opt = optimize(&applied);
        let (bytes, spills) = jit_x64::jit_codegen_stats(&opt)?;
        let (s_bytes, s_spills, s_w32) = jit_x64_ssa::ssa_codegen_stats(&opt)?;
        println!("CODEGEN_STATS kernel={kname} tree_bytes={bytes} tree_spills={spills} ssa_bytes={s_bytes} ssa_spills={s_spills} w32_ops={s_w32}");
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let res = match args.get(1).map(|s| s.as_str()) {
        Some("--version") | Some("-V") => {
            println!("k0c {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("check") => args
            .get(2)
            .ok_or_else(|| "usage: k0c check <expr>".to_string())
            .and_then(|w| cmd_check(w)),
        Some("vm") => args
            .get(2)
            .ok_or_else(|| "usage: k0c vm <expr>".to_string())
            .and_then(|w| cmd_vm(w)),
        Some("jit") => {
            if args.get(2).map(|s| s.as_str()) == Some("--arch")
                && args.get(3).map(|s| s.as_str()) == Some("arm64")
            {
                if args.get(4).map(|s| s.as_str()) == Some("--dump") {
                    cmd_jit_arm64(true, args.get(5).map(|s| s.as_str()))
                } else {
                    cmd_jit_arm64(false, args.get(4).map(|s| s.as_str()))
                }
            } else if args.get(2).map(|s| s.as_str()) == Some("--dump") {
                cmd_jit(true, args.get(3).map(|s| s.as_str()))
            } else {
                cmd_jit(false, args.get(2).map(|s| s.as_str()))
            }
        }
        Some("test-golden") => cmd_test_golden(),
        Some("test-arm64") => cmd_test_arm64(),
        #[cfg(target_arch = "aarch64")]
        Some("test-arm64-native") => cmd_test_arm64_native(),
        Some("lib-build") => {
            let p = args.get(2).map(|s| s.as_str()).unwrap_or("libs/std_agents.k0lib");
            cmd_lib_build(p)
        }
        Some("build-stdlib") => stdlib::cmd_build_stdlib(),
        Some("daemon") => cmd_daemon(),
        Some("wire-stats") => cmd_wire_stats(),
        Some("graph") => {
            match args
                .get(2)
                .map(|s| s.parse::<u64>())
                .transpose()
                .map_err(|e| format!("invalid message count: {e}"))
            {
                Ok(opt_n) => cmd_graph(opt_n.unwrap_or(1_000_000)),
                Err(e) => Err(e),
            }
        }
        Some("fuse") => {
            match args
                .get(2)
                .map(|s| s.parse::<u64>())
                .transpose()
                .map_err(|e| format!("invalid message count: {e}"))
            {
                Ok(opt_n) => cmd_fuse(opt_n.unwrap_or(1_000_000)),
                Err(e) => Err(e),
            }
        }
        Some("pipe") => {
            match args
                .get(2)
                .map(|s| s.parse::<u64>())
                .transpose()
                .map_err(|e| format!("invalid message count: {e}"))
            {
                Ok(opt_n) => cmd_pipe(opt_n.unwrap_or(1_000_000)),
                Err(e) => Err(e),
            }
        }
        Some("bench") => {
            let mode = args.get(2).map(|s| s.as_str()).unwrap_or("--loop-10m");
            match args
                .get(3)
                .map(|s| s.parse::<u64>())
                .transpose()
                .map_err(|e| format!("invalid iteration count: {e}"))
            {
                Ok(opt_n) => cmd_bench(mode, opt_n.unwrap_or(10_000_000)),
                Err(e) => Err(e),
            }
        }
        Some("codegen-stats") => cmd_codegen_stats(),
        _ => Err("usage: k0c <check|vm|jit|test-golden|pipe|bench|codegen-stats> ...".to_string()),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
