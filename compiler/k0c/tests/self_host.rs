use std::fs;
use std::path::PathBuf;
use std::process::Command;

use k0c::parser::parse_expr;
use k0c::vm::{compile as vm_compile, run as vm_run};

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is `<repo>/compiler/k0c`
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn validate_pe32_plus(pe: &[u8], expected_imports: &[&[u8]]) -> (usize, usize, u32) {
    assert!(pe.len() >= 1536, "PE too small: {} bytes", pe.len());
    assert_eq!(&pe[0..2], b"MZ", "missing MZ signature");
    let pe_off = u32::from_le_bytes(pe[0x3C..0x40].try_into().unwrap()) as usize;
    assert_eq!(&pe[pe_off..pe_off + 4], b"PE\0\0", "missing PE signature");
    let machine = u16::from_le_bytes(pe[pe_off + 4..pe_off + 6].try_into().unwrap());
    assert_eq!(machine, 0x8664, "expected AMD64 machine (0x8664)");
    let num_sec = u16::from_le_bytes(pe[pe_off + 6..pe_off + 8].try_into().unwrap());
    assert_eq!(num_sec, 2, "expected 2 sections (.text, .idata)");
    let opt_sz = u16::from_le_bytes(pe[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
    let opt_off = pe_off + 24;
    let magic = u16::from_le_bytes(pe[opt_off..opt_off + 2].try_into().unwrap());
    assert_eq!(magic, 0x020B, "expected PE32+ magic (0x020B)");

    let sec_off = opt_off + opt_sz;
    assert_eq!(&pe[sec_off..sec_off + 5], b".text");
    let text_vsize = u32::from_le_bytes(pe[sec_off + 8..sec_off + 12].try_into().unwrap()) as usize;
    let text_raw_ptr =
        u32::from_le_bytes(pe[sec_off + 20..sec_off + 24].try_into().unwrap()) as usize;

    let idata_sec = sec_off + 40;
    assert_eq!(&pe[idata_sec..idata_sec + 6], b".idata");
    let idata_rva = u32::from_le_bytes(pe[idata_sec + 12..idata_sec + 16].try_into().unwrap());

    assert!(
        pe.windows(b"kernel32.dll".len()).any(|w| w == b"kernel32.dll"),
        "missing kernel32.dll import"
    );
    for name in expected_imports {
        assert!(
            pe.windows(name.len()).any(|w| w == *name),
            "missing import {:?}",
            std::str::from_utf8(name)
        );
    }

    (text_raw_ptr, text_vsize, idata_rva)
}

#[cfg(target_arch = "x86_64")]
fn exec_emitted_jit_win64(pe: &[u8], text_raw_ptr: usize, text_vsize: usize) -> (u64, u64) {
    use k0c::jit_x64::{host_emit_count, host_recv_zero, HostVTable, JitBuffer};

    // Entry stub in k0c_self.k0 calls jit_code via `e8 <rel32>` at offset 0xA3 inside .text.
    let text = &pe[text_raw_ptr..text_raw_ptr + text_vsize];
    assert_eq!(text[0xA3], 0xE8, "expected call rel32 at .text+0xA3");
    let rel32 = i32::from_le_bytes(text[0xA4..0xA8].try_into().unwrap());
    let jit_off = (0xA8isize + rel32 as isize) as usize;
    let jit_code = &text[jit_off..];
    assert!(!jit_code.is_empty(), "empty jit_code");

    let buf = JitBuffer::from_bytes(jit_code).expect("JitBuffer::from_bytes failed");
    let f = buf.as_fn();

    let mut mem = [0u64; 256];
    let mut arena = vec![0u64; 1_048_576];
    let mut ctx_val = 0u64;
    let mut vtable = HostVTable {
        ctx: &mut ctx_val as *mut u64,
        mem: mem.as_mut_ptr(),
        emit_fn: host_emit_count,
        recv_fn: host_recv_zero,
        arena: arena.as_mut_ptr(),
    };
    let val = unsafe { f(0, &mut vtable as *mut HostVTable) };
    (val, mem[0])
}

#[test]
fn self_hosted_compiler_pe_and_native_x64_parity() {
    let k0_bin = env!("CARGO_BIN_EXE_k0");
    let compiler_path = repo_root().join("compiler/k0_self/k0c_self.k0");
    assert!(
        compiler_path.exists(),
        "missing self-hosted compiler at {}",
        compiler_path.display()
    );

    let tmp_dir = std::env::temp_dir().join(format!("kern0_self_host_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir).unwrap();

    let cases: &[(&str, &str, u64, u64)] = &[
        (
            "arith_div0_sat",
            "+ + + - #5 #10 / #10 #0 : #10 #0 + / #100 #7 : #100 #7",
            16,
            0,
        ),
        (
            "bitwise_shift_cmp",
            "+ + + & #255 #15 | #16 #32 + > #1024 #2 > #999 #64 + = #7 #7 = #7 #8",
            320,
            0,
        ),
        (
            "mem_arena_branch_true",
            "+ + * #0 ] #0 #10 * #0 } #0 #4660 ? - #18 B#1 + * #10 [ #0 B#0 #999",
            152,
            10,
        ),
        (
            "byte_store_branch_false",
            "+ * #0 S #100 #77 ? #1 #999 + B#100 * #3 #4",
            89,
            0,
        ),
        (
            "let_debruijn_vars",
            r"$\N0 $\N0 + + a b * @0 @1 #10 #20",
            230,
            0,
        ),
        (
            "loop_bounded_sum",
            r"^ #5 #0 + a #6",
            30,
            0,
        ),
        (
            "loop_nested_with_mem",
            r"] #0 ^ #4 #0 + a ^ #3 #0 + + a b #1",
            255,
            255,
        ),
        (
            "while_bounded_early_exit",
            r"W #100 #9223372036854775808 ? - #5 & a #1023 & a #1023 | + & a #1023 #1 #9223372036854775808",
            5,
            0,
        ),
    ];

    let expected_self_imports: &[&[u8]] = &[
        b"ExitProcess",
        b"GetStdHandle",
        b"WriteFile",
        b"ReadFile",
        b"CreateFileA",
        b"CloseHandle",
        b"GetCommandLineA",
        b"VirtualAlloc",
    ];

    for (name, src, expected_val, expected_mem0) in cases {
        // Cross-check expected value against Rust VM first.
        let expr = parse_expr(src).expect("parse_expr failed");
        let vm_code = vm_compile(&expr);
        let (vm_val_enum, _events, vm_mem0) = vm_run(10_000, &vm_code, &|_| 0).unwrap();
        let vm_val = match vm_val_enum { k0c::vm::Val::Nat(n) => n, other => panic!("expected Nat, got {other:?}") };
        assert_eq!(vm_val, *expected_val, "VM val mismatch on {name}");
        assert_eq!(vm_mem0, *expected_mem0, "VM mem[0] mismatch on {name}");

        let in_path = tmp_dir.join(format!("{name}.k0"));
        fs::write(&in_path, src).unwrap();

        let out_default = tmp_dir.join(format!("{name}_default.exe"));
        let status = Command::new(k0_bin)
            .args([
                "run",
                "--allow-fs",
                compiler_path.to_str().unwrap(),
                in_path.to_str().unwrap(),
                out_default.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute k0");
        assert!(
            status.status.success(),
            "k0c_self.k0 failed on {name}: stdout={} stderr={}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
        let stdout_s = String::from_utf8_lossy(&status.stdout);
        assert!(
            stdout_s.contains("K0C_SELF OK"),
            "missing K0C_SELF OK on {name}: {stdout_s}"
        );

        let pe = fs::read(&out_default).expect("missing emitted .exe");
        let (text_raw_ptr, text_vsize, _idata_rva) =
            validate_pe32_plus(&pe, expected_self_imports);

        #[cfg(target_arch = "x86_64")]
        {
            // Verify SSA == Tree bit-for-bit identical PE32+ output.
            let out_tree = tmp_dir.join(format!("{name}_tree.exe"));
            let tree_out = Command::new(k0_bin)
                .args([
                    "run",
                    "--backend=tree",
                    "--allow-fs",
                    compiler_path.to_str().unwrap(),
                    in_path.to_str().unwrap(),
                    out_tree.to_str().unwrap(),
                ])
                .output()
                .expect("failed to execute k0 --backend=tree");
            assert!(tree_out.status.success(), "tree backend failed on {name}");
            let pe_tree = fs::read(&out_tree).unwrap();
            assert_eq!(
                pe, pe_tree,
                "SSA vs Tree emitted different PE32+ bytes for {name}"
            );

            // Execute the machine code emitted by k0c_self.k0 natively on x86-64!
            let (nat_val, nat_mem0) = exec_emitted_jit_win64(&pe, text_raw_ptr, text_vsize);
            assert_eq!(
                nat_val, vm_val,
                "native x86-64 val mismatch for self-compiled {name}"
            );
            assert_eq!(
                nat_mem0, vm_mem0,
                "native x86-64 mem[0] mismatch for self-compiled {name}"
            );
        }
    }

    // Also verify `k0 emit-exe` builds standalone Windows stage1.exe cleanly.
    let stage1_exe = tmp_dir.join("stage1.exe");
    let emit_out = Command::new(k0_bin)
        .args([
            "emit-exe",
            compiler_path.to_str().unwrap(),
            "-o",
            stage1_exe.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute k0 emit-exe");
    assert!(
        emit_out.status.success(),
        "k0 emit-exe failed: {}",
        String::from_utf8_lossy(&emit_out.stderr)
    );
    let stage1_bytes = fs::read(&stage1_exe).unwrap();
    let (_ptr, _vsize, idata_rva) = validate_pe32_plus(
        &stage1_bytes,
        &[
            b"ExitProcess",
            b"GetStdHandle",
            b"WriteFile",
            b"VirtualAlloc",
            b"CreateFileA",
            b"ReadFile",
            b"CloseHandle",
            b"GetCommandLineA",
        ],
    );
    assert!(
        idata_rva >= 0x9000,
        "expected dynamic .idata RVA >= 0x9000 for stage1.exe, got 0x{idata_rva:X}"
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}
