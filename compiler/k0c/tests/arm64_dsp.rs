use std::path::Path;

use k0c::arm64_sim::run_arm64_sim_dsp;
use k0c::ast::{Eff, Expr, Ty};
use k0c::elf_arm64::{build_c_abi_arm64_words, emit_arm64_elf64_obj};
use k0c::jit_arm64::compile_to_arm64_words;
use k0c::jit_x64::run_jit_dsp;
use k0c::opt::optimize;
use k0c::source::load_k0_source_str;
use k0c::typecheck::typecheck;
use k0c::vm::{compile, run_with_dsp, Val, ARENA_LEN};
use k0c::wire::{decode_k0b, encode_k0b};

fn parse_and_check(src: &str) -> Expr {
    let prog = load_k0_source_str(src, Path::new("."), "<test>").expect("source load failed");
    assert!(!prog.is_dag);
    let expr = prog.nodes[0].clone();
    let (_eff, ty) = typecheck(&mut Vec::new(), &expr).expect("typecheck failed");
    assert_eq!(ty, Ty::Nat);
    // Verify K0B wire roundtrip on every test expression
    let wire = encode_k0b(&expr);
    let decoded = decode_k0b(&wire).expect("wire decode failed");
    assert_eq!(decoded, expr, "K0B wire roundtrip mismatch");
    optimize(&expr)
}

fn run_all_three(
    src: &str,
    weights: &[f32],
    in_buf: &[f32],
    out_len: usize,
) -> (u64, u64, u64, Vec<f32>, Vec<f32>, Vec<f32>) {
    let expr = parse_and_check(src);
    let w_bits: Vec<u32> = weights.iter().map(|f| f.to_bits()).collect();
    let in_bits: Vec<u32> = in_buf.iter().map(|f| f.to_bits()).collect();

    // 1. VM
    let code = compile(&expr);
    let mut mem_vm = [0u64; 256];
    let mut arena_vm = vec![0u64; ARENA_LEN];
    let mut out_vm = vec![0u32; out_len];
    let (val_vm, _) = run_with_dsp(
        1_000_000,
        &code,
        &|_| 0,
        &mut mem_vm,
        &mut arena_vm,
        &w_bits,
        &in_bits,
        &mut out_vm,
    )
    .expect("VM execution failed");
    let res_vm = match val_vm {
        Val::Nat(n) => n,
        _ => panic!("expected Nat"),
    };

    // 2. ARM64 Sim
    let arm_words = compile_to_arm64_words(&expr).expect("ARM64 compile failed");
    let mut mem_arm = [0u64; 256];
    let mut arena_arm = vec![0u64; ARENA_LEN];
    let mut out_arm = vec![0u32; out_len];
    let res_arm = run_arm64_sim_dsp(
        &arm_words,
        0,
        &mut mem_arm,
        &mut arena_arm,
        &w_bits,
        &in_bits,
        &mut out_arm,
    )
    .expect("ARM64 sim failed");

    // 3. x86-64 JIT
    let mut mem_x64 = [0u64; 256];
    let mut arena_x64 = vec![0u64; ARENA_LEN];
    let mut out_x64 = vec![0u32; out_len];
    let res_x64 = run_jit_dsp(
        &expr,
        0,
        &mut mem_x64,
        &mut arena_x64,
        &w_bits,
        &in_bits,
        &mut out_x64,
    )
    .expect("x86-64 JIT failed");

    (
        res_vm,
        res_arm,
        res_x64,
        out_vm.iter().map(|&b| f32::from_bits(b)).collect(),
        out_arm.iter().map(|&b| f32::from_bits(b)).collect(),
        out_x64.iter().map(|&b| f32::from_bits(b)).collect(),
    )
}

#[test]
fn fp32_scalar_ops_parity() {
    // ((1.5 + 2.5) * 3.0 - 2.0) / 2.0 = 5.0 -> sqrt(5.0 * 5.0) = 5.0 -> u64 = 5
    let src = r#"
        let a = fadd f32#1.5 f32#2.5;
        let b = fsub fmul a f32#3.0 f32#2.0;
        let c = fdiv b f32#2.0;
        let d = fsqrt fmul c c;
        let lt_true = flt f32#-1.25 f32#0.5;
        let lt_false = flt f32#2.0 f32#2.0;
        let neg_to_u = u64_from_f32 f32#-7.5;
        let conv = u64_from_f32 fadd d f32_from_u64 #10;
        + + + conv * lt_true #100 * lt_false #1000 neg_to_u
    "#;
    let (vm, arm, x64, _, _, _) = run_all_three(src, &[], &[], 0);
    assert_eq!(vm, 115);
    assert_eq!(arm, 115);
    assert_eq!(x64, 115);

    // Check effect inference: pure FP32 ops stay Eff::Pure
    let pure_prog = load_k0_source_str("fadd f32#1.0 f32#2.0", Path::new("."), "<test>").unwrap();
    assert_eq!(typecheck(&mut Vec::new(), &pure_prog.nodes[0]).unwrap(), (Eff::Pure, Ty::Nat));
}

#[test]
fn external_weights_and_io_buffers_parity() {
    // Read in[0..4], multiply by weights[100..104], store into arena[0..4], write to out[0..4]
    let src = r#"
        let _0 = store32 #0 fmul inload32 #0 wload32 #100;
        let _1 = store32 #1 fmul inload32 #1 wload32 #101;
        let _2 = store32 #2 fmul inload32 #2 wload32 #102;
        let _3 = store32 #3 fmul inload32 #3 wload32 #103;
        let _o0 = outstore32 #0 load32 #0;
        let _o1 = outstore32 #1 load32 #1;
        let _o2 = outstore32 #2 load32 #2;
        let _o3 = outstore32 #3 load32 #3;
        outstore32 #4 fadd fadd load32 #0 load32 #1 fadd load32 #2 load32 #3
    "#;
    let mut weights = vec![0.0f32; 128];
    weights[100] = 2.0;
    weights[101] = -0.5;
    weights[102] = 4.0;
    weights[103] = 0.25;
    let in_buf = [1.5f32, 6.0, -2.0, 8.0];

    let (vm, arm, x64, out_vm, out_arm, out_x64) = run_all_three(src, &weights, &in_buf, 5);
    let expected = [3.0f32, -3.0, -8.0, 2.0, -6.0];
    assert_eq!(vm, (-6.0f32).to_bits() as u64);
    assert_eq!(arm, vm);
    assert_eq!(x64, vm);
    assert_eq!(out_vm, expected);
    assert_eq!(out_arm, expected);
    assert_eq!(out_x64, expected);
}

#[test]
fn neon_f32dot_w_and_f32dot_a_parity() {
    // Test multiple lengths covering 0, scalar-only (1,3), exact 4-wide (4,8,32), and mixed (5,7,13)
    let weights: Vec<f32> = (0..40).map(|i| ((i as f32) - 10.0) * 0.25).collect();
    let in_buf: Vec<f32> = (0..40).map(|i| ((i as f32) * 0.5) - 3.0).collect();

    for &n in &[0usize, 1, 3, 4, 5, 7, 8, 13, 32] {
        // Copy in_buf[0..n] into arena[0..n] and arena[64..64+n], then run f32dot_w and f32dot_a
        let src = format!(
            r#"
            let _copy = ^ #{n} #0
                let i = @0;
                let _s1 = store32 i inload32 i;
                let _s2 = store32 + i #64 wload32 + i #4;
                + i #1;
            let dw = f32dot_w #{n} #4 #0;
            let da = f32dot_a #{n} #64 #0;
            let _o0 = outstore32 #0 dw;
            let _o1 = outstore32 #1 da;
            dw
            "#
        );
        let (vm, arm, x64, out_vm, out_arm, out_x64) = run_all_three(&src, &weights, &in_buf, 2);
        // 0-ULP bit-exact parity between VM and ARM64 NEON FMLA simulator
        assert_eq!(arm, vm, "ARM64 NEON FMLA mismatch at n={n}");
        assert_eq!(out_arm, out_vm, "ARM64 dot outputs mismatch at n={n}");
        assert_eq!(out_vm[0].to_bits(), out_vm[1].to_bits(), "f32dot_w != f32dot_a at n={n}");
        // x86-64 SSE2 exact on dyadic floats (all inputs are multiples of 0.25)
        assert_eq!(x64, vm, "x86-64 SSE2 mismatch at n={n}");
        assert_eq!(out_x64, out_vm);
    }
}

#[test]
fn mini_neural_audio_layer_gemv_sigmoid_rms_parity() {
    // 16-input -> 4-output GEMV + bias + fast rational sigmoid(x) = 0.5 + 0.5 * x / (1 + |x|)
    // + output RMS via f32dot_a + fsqrt, written to out[0..5]
    let src = r#"
        let _load_in = ^ #16 #0
            let i = @0;
            let _s = store32 i inload32 i;
            + i #1;
        let _gemv = ^ #4 #0
            let r = @0;
            let row_off = * r #16;
            let dot = f32dot_w #16 row_off #0;
            let bias = wload32 + #64 r;
            let x = fadd dot bias;
            let is_neg = flt x f32#0.0;
            let abs_x = ? is_neg x fsub f32#0.0 x;
            let denom = fadd f32#1.0 abs_x;
            let act = fadd f32#0.5 fmul f32#0.5 fdiv x denom;
            let _sa = store32 + #32 r act;
            let _so = outstore32 r act;
            + r #1;
        let energy = f32dot_a #4 #32 #32;
        let rms = fsqrt fdiv energy f32#4.0;
        outstore32 #4 rms
    "#;

    let mut weights = vec![0.0f32; 68];
    for r in 0..4 {
        for c in 0..16 {
            weights[r * 16 + c] = (((r * 7 + c * 3) as f32) - 20.0) * 0.03125;
        }
        weights[64 + r] = (r as f32 - 1.5) * 0.25;
    }
    let in_buf: Vec<f32> = (0..16).map(|i| ((i as f32) - 7.5) * 0.125).collect();

    let (vm, arm, x64, out_vm, out_arm, out_x64) = run_all_three(src, &weights, &in_buf, 5);
    // Bit-exact VM == ARM64 NEON Sim
    assert_eq!(arm, vm, "ARM64 mini-neural layer RMS bits mismatch");
    for i in 0..5 {
        assert_eq!(out_arm[i].to_bits(), out_vm[i].to_bits(), "out[{i}] VM vs ARM64 mismatch");
        assert!(
            (out_x64[i] - out_vm[i]).abs() <= 1e-6,
            "out[{i}] VM={} vs x64={}",
            out_vm[i],
            out_x64[i]
        );
    }
    assert!((f32::from_bits(x64 as u32) - f32::from_bits(vm as u32)).abs() <= 1e-6);
    // Sanity: sigmoid outputs in (0, 1) and RMS > 0
    for i in 0..4 {
        assert!(out_vm[i] > 0.0 && out_vm[i] < 1.0, "sigmoid out[{i}] = {}", out_vm[i]);
    }
    assert!(out_vm[4] > 0.1 && out_vm[4] < 1.0, "rms = {}", out_vm[4]);
}

#[test]
fn elf64_arm64_obj_format_and_symbol_export() {
    let expr = parse_and_check("outstore32 #0 fsqrt fadd inload32 #0 wload32 #0");
    let words = build_c_abi_arm64_words(&expr).expect("wrapper build failed");
    assert_eq!(words[0], 0xA9BF_7BFD, "expected STP x29, x30, [sp, #-16]!");
    assert_eq!(words[14], 0x9400_0004, "expected BL +4 into kernel");
    assert_eq!(words[17], 0xD65F_03C0, "expected RET in wrapper epilogue");

    let elf = emit_arm64_elf64_obj(&expr, "kern0_step").expect("ELF emit failed");
    assert_eq!(&elf[0..4], b"\x7FELF");
    assert_eq!(elf[4], 2, "ELFCLASS64");
    assert_eq!(elf[5], 1, "ELFDATA2LSB");
    assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 1, "ET_REL");
    assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 183, "EM_AARCH64");
    assert_eq!(u16::from_le_bytes([elf[60], elf[61]]), 6, "6 sections");
    assert_eq!(u16::from_le_bytes([elf[62], elf[63]]), 4, "shstrndx = 4");

    // Verify symbol name and .note.GNU-stack present in ELF bytes
    assert!(elf.windows(10).any(|w| w == b"kern0_step"));
    assert!(elf.windows(15).any(|w| w == b".note.GNU-stack"));

    // Verify custom symbol name
    let elf_custom = emit_arm64_elf64_obj(&expr, "erbdfnet_step").expect("custom symbol failed");
    assert!(elf_custom.windows(13).any(|w| w == b"erbdfnet_step"));

    // Reject invalid symbol names
    assert!(emit_arm64_elf64_obj(&expr, "").is_err());
    assert!(emit_arm64_elf64_obj(&expr, "bad-name").is_err());
}

#[test]
fn neon_i8dot_w_and_i8dot_a_parity() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
    let lengths = [0usize, 1, 7, 15, 16, 17, 32, 65];
    for &n in &lengths {
        // Pack signed i8 values covering -128..127 into u32 words (for weights) and arena bytes (for activations).
        let mut w_i8 = vec![0i8; (n + 15) & !15];
        let mut a_i8 = vec![0i8; (n + 15) & !15];
        for i in 0..n {
            w_i8[i] = match i % 5 {
                0 => -128i8,
                1 => 127i8,
                2 => -7i8,
                3 => 3i8,
                _ => ((i as i32 * 13) % 127) as i8,
            };
            a_i8[i] = match i % 4 {
                0 => 127i8,
                1 => -128i8,
                2 => 5i8,
                _ => -((i as i32 * 7) % 100) as i8,
            };
        }
        let expected: i64 = (0..n)
            .map(|i| (w_i8[i] as i32).wrapping_mul(a_i8[i] as i32))
            .fold(0i32, |acc, x| acc.wrapping_add(x)) as i64;
        let expected_u64 = expected as u64;

        let n_words = ((w_i8.len() + 3) / 4).max(1);
        let mut w_f32 = vec![0.0f32; n_words];
        for i in 0..n_words {
            let mut b = [0u8; 4];
            for k in 0..4 {
                if i * 4 + k < w_i8.len() {
                    b[k] = w_i8[i * 4 + k] as u8;
                }
            }
            w_f32[i] = f32::from_bits(u32::from_le_bytes(b));
        }

        // Write activation bytes into arena[0..n] and second copy at arena[128..128+n]
        let mut store_prefix = String::new();
        for i in 0..n {
            store_prefix.push_str(&format!("+ * #0 S #{} #{} ", i, a_i8[i] as u8));
            store_prefix.push_str(&format!("+ * #0 S #{} #{} ", 128 + i, w_i8[i] as u8));
        }
        let src_w = format!("{store_prefix}ID #{n} #0 #0");
        let src_a = format!("{store_prefix}IA #{n} #128 #0");

        let (v_vm, v_x64, v_arm, _, _, _) = run_all_three(&src_w, &w_f32, &[], 1);
        assert_eq!(v_vm, expected_u64, "i8dot_w VM mismatch for n={n}");
        assert_eq!(v_x64, expected_u64, "i8dot_w x86-64 mismatch for n={n}");
        assert_eq!(v_arm, expected_u64, "i8dot_w ARM64 Sim mismatch for n={n}");

        let (v_vm, v_x64, v_arm, _, _, _) = run_all_three(&src_a, &w_f32, &[], 1);
        assert_eq!(v_vm, expected_u64, "i8dot_a VM mismatch for n={n}");
        assert_eq!(v_x64, expected_u64, "i8dot_a x86-64 mismatch for n={n}");
        assert_eq!(v_arm, expected_u64, "i8dot_a ARM64 Sim mismatch for n={n}");
    }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn zero_libm_fp32_activations_and_softmax_parity() {
    // Pure zero-libm K0 activation library (Padé rationals / range-reduced polynomials)
    let lib_hdr = r#"
fn f_neg(x) = F- f32#0.0 x
fn f_clamp(x, lo, hi) = ? F< x lo ? F< hi x x hi lo
fn fast_tanh(x) = let xc = f_clamp(x, f32#-4.5, f32#4.5); let h = F* f32#0.5 xc; let h2 = F* h h; let h4 = F* h2 h2; let t = F/ F* h F+ f32#945.0 F+ F* f32#105.0 h2 h4 F+ f32#945.0 F+ F* f32#420.0 h2 F* f32#15.0 h4; F/ F* f32#2.0 t F+ f32#1.0 F* t t
fn fast_sigmoid(x) = F* f32#0.5 F+ f32#1.0 fast_tanh(F* f32#0.5 x)
fn fast_silu(x) = F* x fast_sigmoid(x)
fn fast_exp(x) = let xc = f_clamp(x, f32#-6.0, f32#6.0); let u = F* xc f32#0.125; let p1 = F+ f32#1.0 F+ u F* F* u u f32#0.5; let p2 = F* p1 p1; let p4 = F* p2 p2; F* p4 p4
fn fast_log1p(x) = let t = F/ x F+ f32#2.0 x; let t2 = F* t t; F* f32#2.0 F* t F+ f32#1.0 F* t2 F+ f32#0.33333334 F* t2 f32#0.2
"#;

    let inputs = [-4.0f32, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0];
    let mut out_max_err_tanh = 0.0f32;
    let mut out_max_err_sig = 0.0f32;
    let mut out_max_err_silu = 0.0f32;

    for &x in &inputs {
        let src = format!(
            "{lib_hdr}\n\
            let _0 = outstore32 #0 fast_tanh(inload32 #0);\n\
            let _1 = outstore32 #1 fast_sigmoid(inload32 #0);\n\
            let _2 = outstore32 #2 fast_silu(inload32 #0);\n\
            #0"
        );
        let (_, _, _, out_vm, out_x64, out_arm) = run_all_three(&src, &[], &[x], 3);
        for k in 0..3 {
            assert_eq!(out_vm[k].to_bits(), out_x64[k].to_bits(), "VM != x64 act[{k}] x={x}");
            assert_eq!(out_vm[k].to_bits(), out_arm[k].to_bits(), "VM != ARM64 act[{k}] x={x}");
        }
        let ref_tanh = x.tanh();
        let ref_sig = 1.0 / (1.0 + (-x).exp());
        let ref_silu = x * ref_sig;
        out_max_err_tanh = out_max_err_tanh.max((out_vm[0] - ref_tanh).abs());
        out_max_err_sig = out_max_err_sig.max((out_vm[1] - ref_sig).abs());
        out_max_err_silu = out_max_err_silu.max((out_vm[2] - ref_silu).abs());
    }
    assert!(out_max_err_tanh <= 2e-3, "tanh err too high: {out_max_err_tanh}");
    assert!(out_max_err_sig <= 2e-3, "sigmoid err too high: {out_max_err_sig}");
    assert!(out_max_err_silu <= 5e-3, "silu err too high: {out_max_err_silu}");

    // Verify fast_log1p on [-0.25, 0.0, 0.25, 0.5]
    for &x in &[-0.25f32, 0.0, 0.25, 0.5] {
        let src = format!("{lib_hdr}\nlet _0 = outstore32 #0 fast_log1p(inload32 #0); #0");
        let (_, _, _, out_vm, out_x64, out_arm) = run_all_three(&src, &[], &[x], 1);
        assert_eq!(out_vm[0].to_bits(), out_x64[0].to_bits());
        assert_eq!(out_vm[0].to_bits(), out_arm[0].to_bits());
        let err = (out_vm[0] - x.ln_1p()).abs();
        assert!(err <= 1e-3, "log1p({x}) err={err} got={} ref={}", out_vm[0], x.ln_1p());
    }

    // Verify softmax on 4-element FP32 input slice
    let logits = [0.2f32, 1.1, -0.4, 0.7];
    let sm_src = format!(
        "{lib_hdr}\n\
        let e0 = fast_exp(inload32 #0);\n\
        let e1 = fast_exp(inload32 #1);\n\
        let e2 = fast_exp(inload32 #2);\n\
        let e3 = fast_exp(inload32 #3);\n\
        let s = F+ F+ e0 e1 F+ e2 e3;\n\
        let _0 = outstore32 #0 F/ e0 s;\n\
        let _1 = outstore32 #1 F/ e1 s;\n\
        let _2 = outstore32 #2 F/ e2 s;\n\
        let _3 = outstore32 #3 F/ e3 s;\n\
        #0"
    );
    let (_, _, _, out_vm, out_x64, out_arm) = run_all_three(&sm_src, &[], &logits, 4);
    for k in 0..4 {
        assert_eq!(out_vm[k].to_bits(), out_x64[k].to_bits());
        assert_eq!(out_vm[k].to_bits(), out_arm[k].to_bits());
    }
    let sum: f32 = out_vm.iter().sum();
    assert!((sum - 1.0).abs() <= 1e-5, "softmax sum={sum}");
}

#[test]
fn elf64_combined_fp32_i8_activation_obj() {
    let src = r#"
fn fast_tanh(x) = let x2 = F* x x; F/ F* x F+ f32#27.0 x2 F+ f32#27.0 F* f32#9.0 x2
fn fast_sigmoid(x) = F* f32#0.5 F+ f32#1.0 fast_tanh(F* f32#0.5 x)
let fdot = f32dot_w #8 #0 #0;
let idot = i8dot_w #16 #0 #64;
let scaled = F+ fdot F* f32#0.001 FI idot;
let _o = outstore32 #0 fast_sigmoid(scaled);
#0
"#;
    let expr = parse_and_check(src);
    let elf = emit_arm64_elf64_obj(&expr, "kern0_step").expect("ELF emit failed");
    assert_eq!(&elf[0..4], b"\x7FELF");
    assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 183, "EM_AARCH64");
    assert!(elf.windows(10).any(|w| w == b"kern0_step"));
    assert!(elf.windows(15).any(|w| w == b".note.GNU-stack"));
}
