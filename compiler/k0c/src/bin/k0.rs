use std::env;
use std::path::Path;
use std::time::Instant;

use k0c::dag::compile_dag_to_bytes;
use k0c::diag::{check_file, explain_code, fix_file};
use k0c::host_rt::{native_emit, native_recv, HostCapabilities, NativeHostRt};
use k0c::jit_arm64::compile_to_arm64_bytes;
use k0c::jit_x64::{
    compile_batch_x64, compile_to_bytes, compile_to_bytes_tree, HostVTable, JitBuffer,
};
use k0c::libpack::fnv1a64;
use k0c::mcp::run_mcp_server;
use k0c::opt::optimize;
use k0c::patch::apply_patch;
use k0c::elf_arm64::emit_arm64_elf64_obj;
use k0c::pe_x64::emit_pe32_plus_exe;
use k0c::source::{load_k0_source, load_any_program, save_k0b_program};
use k0c::win_ui::{run_ui_headless, run_ui_window};
use k0c::wire::encode_k0b;

fn format_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" ")
}

fn cmd_check(file: &str) -> Result<(), String> {
    let prog = load_any_program(Path::new(file))?;
    if prog.is_dag {
        let total_k0b: usize = prog.nodes.iter().map(|n| encode_k0b(n).len()).sum();
        println!(
            "OK [DAG] file={file} nodes={} mem_init={} k0b_bytes={total_k0b}",
            prog.nodes.len(),
            prog.init_mem.len()
        );
    } else {
        let k0b = encode_k0b(&prog.nodes[0]);
        let h = fnv1a64(&k0b);
        println!(
            "OK file={file} type=({:?}, {}) k0b_bytes={} hash=%{:08x} mem_init={}",
            prog.eff,
            prog.ty.to_compact(),
            k0b.len(),
            (h >> 32) as u32,
            prog.init_mem.len()
        );
    }
    Ok(())
}

fn cmd_build(file: &str, out: &str) -> Result<(), String> {
    let prog = load_k0_source(Path::new(file))?;
    let out_path = Path::new(out);
    save_k0b_program(&prog, out_path)?;
    let size = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "BUILT {file} -> {out} ({size} bytes, mode={}, nodes={})",
        if prog.is_dag { "dag" } else { "expr" },
        prog.nodes.len()
    );
    Ok(())
}

fn cmd_emit_exe(file: &str, out: &str) -> Result<(), String> {
    let prog = load_any_program(Path::new(file))?;
    if prog.is_dag {
        return Err("emit-exe currently supports single-expression pure/state .k0 programs".to_string());
    }
    let opt = optimize(&prog.nodes[0]);
    let jit_bytes = compile_to_bytes(&opt)?;
    let pe_bytes = emit_pe32_plus_exe(&jit_bytes, &prog.init_mem, Path::new(out))?;
    println!(
        "EMIT_EXE {file} -> {out} (pe_bytes={pe_bytes}, jit_bytes={}, init_mem={})",
        jit_bytes.len(),
        prog.init_mem.len()
    );
    Ok(())
}

fn cmd_emit_obj(file: &str, out: &str, symbol: &str) -> Result<(), String> {
    let prog = load_any_program(Path::new(file))?;
    if prog.is_dag {
        return Err("emit-obj currently supports single-expression pure/state .k0 programs".to_string());
    }
    let opt = optimize(&prog.nodes[0]);
    let elf_bytes = emit_arm64_elf64_obj(&opt, symbol)?;
    std::fs::write(out, &elf_bytes)
        .map_err(|e| format!("failed to write '{out}': {e}"))?;
    println!(
        "EMIT_OBJ {file} -> {out} (elf_bytes={}, arch=aarch64, symbol={symbol})",
        elf_bytes.len()
    );
    Ok(())
}

fn cmd_disasm(file: &str, arch: &str) -> Result<(), String> {
    let prog = load_any_program(Path::new(file))?;
    if prog.is_dag {
        let opt_nodes: Vec<_> = prog.nodes.iter().map(optimize).collect();
        let bytes = compile_dag_to_bytes(&opt_nodes)?;
        println!("DISASM [DAG, arch=x64] bytes={} hex={}", bytes.len(), format_hex(&bytes));
        return Ok(());
    }
    let k0b = encode_k0b(&prog.nodes[0]);
    let opt = optimize(&prog.nodes[0]);
    let machine = match arch {
        "arm64" => compile_to_arm64_bytes(&opt)?,
        _ => compile_to_bytes(&opt)?,
    };
    println!("Canonical: {}", prog.nodes[0].to_compact());
    println!("K0B ({} B): {}", k0b.len(), format_hex(&k0b));
    println!("{arch} ({} B): {}", machine.len(), format_hex(&machine));
    Ok(())
}

fn cmd_run(
    file: &str,
    arg0: u64,
    iters: u64,
    caps: HostCapabilities,
    use_tree_backend: bool,
) -> Result<(), String> {
    let prog = load_any_program(Path::new(file))?;
    let t_c0 = Instant::now();
    let (jit_bytes, n_slices) = if prog.is_dag {
        let opt_nodes: Vec<_> = prog.nodes.iter().map(optimize).collect();
        (compile_dag_to_bytes(&opt_nodes)?, prog.nodes.len())
    } else {
        let opt = optimize(&prog.nodes[0]);
        let bytes = if use_tree_backend {
            compile_to_bytes_tree(&opt)?
        } else {
            compile_to_bytes(&opt)?
        };
        (bytes, 1)
    };
    let buf = JitBuffer::from_bytes(&jit_bytes)?;
    let compile_us = t_c0.elapsed().as_nanos() as f64 / 1000.0;
    let f = buf.as_fn();

    let mut mem = vec![0u64; 256 * n_slices];
    for &(slot, val) in &prog.init_mem {
        if slot < mem.len() {
            mem[slot] = val;
        }
    }
    let mut arena = vec![0u64; k0c::vm::ARENA_LEN];
    let mut rt = NativeHostRt::new_with_caps(arg0, caps);
    rt.arena_ptr = arena.as_mut_ptr();
    rt.mem_ptr = mem.as_mut_ptr();
    let mut vt = HostVTable {
        ctx: (&mut rt as *mut NativeHostRt) as *mut u64,
        mem: mem.as_mut_ptr(),
        emit_fn: native_emit,
        recv_fn: native_recv,
        arena: arena.as_mut_ptr(),
    };

    let t_e0 = Instant::now();
    let mut last_val = 0u64;
    let mut sum_out = 0u64;
    for i in 0..iters {
        let cur_arg = if prog.is_dag && iters > 1 {
            let prio = i % 10;
            let payload = (i * 13) & 0xFFFF;
            (prio << 40) | payload
        } else {
            arg0
        };
        rt.ch0_val = cur_arg;
        last_val = unsafe { f(cur_arg, &mut vt as *mut HostVTable) };
        sum_out = sum_out.wrapping_add(last_val);
    }
    let elapsed = t_e0.elapsed();
    let ms = elapsed.as_secs_f64() * 1000.0;
    let ns_per = elapsed.as_nanos() as f64 / (iters as f64);

    if iters == 1 {
        println!(
            "RUN {file} | val={last_val} | mem[0]={} | events={} | kv={} | metrics={:?} | jit={}B | compile={compile_us:.1}us | exec={ms:.3}ms",
            mem[0],
            rt.events.len(),
            rt.kv.len(),
            rt.metrics,
            jit_bytes.len()
        );
    } else {
        let m_sec = (iters as f64) / elapsed.as_secs_f64() / 1_000_000.0;
        println!(
            "RUN {file} N={iters} | last_val={last_val} | sum_out={sum_out} | mem[0]={} | jit={}B | compile={compile_us:.1}us | exec={ms:.3}ms | {ns_per:.2}ns/iter | {m_sec:.2} M/s",
            mem[0],
            jit_bytes.len()
        );
    }
    Ok(())
}

fn main() {
    let builder = std::thread::Builder::new()
        .name("k0-main".into())
        .stack_size(32 * 1024 * 1024);
    match builder.spawn(run_main) {
        Ok(h) => {
            if let Err(e) = h.join() {
                std::panic::resume_unwind(e);
            }
        }
        Err(_) => run_main(),
    }
}

fn run_main() {
    let args: Vec<String> = env::args().collect();
    let res = match args.get(1).map(|s| s.as_str()) {
        Some("--version") | Some("-V") => {
            println!("k0 {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("check") => {
            let mut json_mode = false;
            let mut fix_mode = false;
            let mut file: Option<String> = None;
            for arg in args.iter().skip(2) {
                match arg.as_str() {
                    "--json" => json_mode = true,
                    "--fix" => fix_mode = true,
                    other if file.is_none() => file = Some(other.to_string()),
                    other => return_err(format!("unexpected argument '{other}'")),
                }
            }
            let Some(f) = file else {
                eprintln!("error: usage: k0 check [--json] [--fix] <file.k0|.k0b>");
                std::process::exit(1);
            };
            if fix_mode {
                match fix_file(Path::new(&f)) {
                    Ok((fixed, rep)) => {
                        if json_mode {
                            println!("{}", rep.to_json().encode());
                        } else if fixed {
                            println!("FIXED {f} (rev={})", rep.revision);
                        } else if rep.ok {
                            println!("OK {f} (no fix needed, rev={})", rep.revision);
                        } else {
                            for d in &rep.diagnostics {
                                eprintln!("{} [{}]: {}", d.code, d.class, d.message);
                            }
                        }
                        if rep.ok { Ok(()) } else { std::process::exit(1) }
                    }
                    Err(e) => Err(e),
                }
            } else if json_mode {
                match check_file(Path::new(&f)) {
                    Ok(rep) => {
                        println!("{}", rep.to_json().encode());
                        if rep.ok { Ok(()) } else { std::process::exit(1) }
                    }
                    Err(e) => Err(e),
                }
            } else {
                cmd_check(&f)
            }
        }
        Some("explain") => args
            .get(2)
            .ok_or_else(|| "usage: k0 explain <K0001..K0008>".to_string())
            .and_then(|code| explain_code(code).map(|msg| println!("{msg}"))),
        Some("patch") => {
            let mut file: Option<String> = None;
            let mut rev: Option<String> = None;
            let mut start: Option<usize> = None;
            let mut end: Option<usize> = None;
            let mut text: Option<String> = None;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--rev" => { rev = args.get(i + 1).cloned(); i += 2; }
                    "--start" => { start = args.get(i + 1).and_then(|s| s.parse().ok()); i += 2; }
                    "--end" => { end = args.get(i + 1).and_then(|s| s.parse().ok()); i += 2; }
                    "--text" => { text = args.get(i + 1).cloned(); i += 2; }
                    other if file.is_none() => { file = Some(other.to_string()); i += 1; }
                    other => {
                        eprintln!("error: unexpected argument '{other}'");
                        std::process::exit(1);
                    }
                }
            }
            match (file, rev, start, end, text) {
                (Some(f), Some(r), Some(s), Some(e), Some(t)) => {
                    match apply_patch(Path::new(&f), &r, s, e, &t) {
                        Ok(out) => {
                            println!("{}", out.encode());
                            let ok = matches!(out.get("ok"), Some(k0c::json::Json::Bool(true)));
                            if ok { Ok(()) } else { std::process::exit(1) }
                        }
                        Err(err) => Err(err),
                    }
                }
                _ => Err("usage: k0 patch <file.k0> --rev <hex16> --start <line> --end <line> --text <replacement>".to_string()),
            }
        }
        Some("mcp") => {
            let root = args.get(2).map(Path::new).unwrap_or_else(|| Path::new("."));
            run_mcp_server(root)
        }
        Some("init") => {
            let dir = args.get(2).map(Path::new).unwrap_or_else(|| Path::new("."));
            cmd_init(dir)
        }
        Some("build") => {
            let file = args.get(2).ok_or_else(|| "usage: k0 build <file.k0> -o <out.k0b>".to_string());
            let out = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                args.get(4).map(|s| s.as_str())
            } else {
                None
            };
            match (file, out) {
                (Ok(f), Some(o)) => cmd_build(f, o),
                _ => Err("usage: k0 build <file.k0> -o <out.k0b>".to_string()),
            }
        }
        Some("emit-exe") => {
            let file = args.get(2).ok_or_else(|| "usage: k0 emit-exe <file.k0> -o <out.exe>".to_string());
            let out = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                args.get(4).map(|s| s.as_str())
            } else {
                None
            };
            match (file, out) {
                (Ok(f), Some(o)) => cmd_emit_exe(f, o),
                _ => Err("usage: k0 emit-exe <file.k0> -o <out.exe>".to_string()),
            }
        }
        Some("emit-obj") => {
            let file = args.get(2).ok_or_else(|| "usage: k0 emit-obj <file.k0> -o <out.o> [--symbol <name>]".to_string());
            let mut out: Option<&str> = None;
            let mut symbol: &str = "kern0_step";
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" => {
                        out = args.get(i + 1).map(|s| s.as_str());
                        i += 2;
                    }
                    "--symbol" => {
                        if let Some(sym) = args.get(i + 1) {
                            symbol = sym.as_str();
                        }
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            match (file, out) {
                (Ok(f), Some(o)) => cmd_emit_obj(f, o, symbol),
                _ => Err("usage: k0 emit-obj <file.k0> -o <out.o> [--symbol <name>]".to_string()),
            }
        }
        Some("emit-core") => {
            let file = args.get(2).ok_or_else(|| "usage: k0 emit-core <file.k0> -o <out.core.k0>".to_string());
            let out = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                args.get(4).map(|s| s.as_str())
            } else {
                None
            };
            match (file, out) {
                (Ok(f), Some(o)) => load_k0_source(Path::new(f)).and_then(|prog| {
                    if prog.is_dag {
                        return Err("emit-core expects a single-expression .k0 file".to_string());
                    }
                    let core = prog.nodes[0].to_compact().replace('λ', "\\");
                    std::fs::write(o, core.as_bytes())
                        .map_err(|e| format!("write '{o}': {e}"))?;
                    println!("EMIT_CORE {f} -> {o} (bytes={})", core.len());
                    Ok(())
                }),
                _ => Err("usage: k0 emit-core <file.k0> -o <out.core.k0>".to_string()),
            }
        }
        Some("disasm") => {
            let file = args.get(2).ok_or_else(|| "usage: k0 disasm <file.k0|.k0b> [--arch x64|arm64]".to_string());
            let arch = if args.get(3).map(|s| s.as_str()) == Some("--arch") {
                args.get(4).map(|s| s.as_str()).unwrap_or("x64")
            } else {
                "x64"
            };
            file.and_then(|f| cmd_disasm(f, arch))
        }
        Some("run") => {
            let mut ui_mode = false;
            let mut hd = false;
            let mut caps = HostCapabilities::default();
            let mut headless_frames: Option<u64> = None;
            let mut click_at: Option<(u64, u64)> = None;
            let mut type_text: Option<String> = None;
            let mut ppm_out: Option<String> = None;
            let mut file: Option<String> = None;
            let mut arg0 = 0u64;
            let mut iters = 1u64;
            let mut use_tree_backend = false;

            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--ui" => {
                        ui_mode = true;
                        i += 1;
                    }
                    "--hd" | "--ui-hd" => {
                        hd = true;
                        i += 1;
                    }
                    "--allow-fs" => {
                        caps.allow_fs = true;
                        i += 1;
                    }
                    "--allow-net" => {
                        caps.allow_net = true;
                        i += 1;
                    }
                    "--allow-clip" => {
                        caps.allow_clip = true;
                        i += 1;
                    }
                    "--allow-audio" => {
                        caps.allow_audio = true;
                        i += 1;
                    }
                    "--ui-headless" => {
                        if let Some(Ok(v)) = args.get(i + 1).map(|s| s.parse::<u64>()) {
                            headless_frames = Some(v);
                            i += 2;
                        } else {
                            headless_frames = Some(60);
                            i += 1;
                        }
                    }
                    "--click-at" => {
                        let Some(xy) = args.get(i + 1) else {
                            eprintln!("error: --click-at requires x,y");
                            std::process::exit(1);
                        };
                        let parts: Vec<&str> = xy.split(',').collect();
                        if parts.len() != 2 {
                            eprintln!("error: --click-at requires x,y");
                            std::process::exit(1);
                        }
                        let cx = parts[0].parse::<u64>().unwrap_or(0);
                        let cy = parts[1].parse::<u64>().unwrap_or(0);
                        click_at = Some((cx, cy));
                        i += 2;
                    }
                    "--ppm" => {
                        let Some(p) = args.get(i + 1) else {
                            eprintln!("error: --ppm requires <path>");
                            std::process::exit(1);
                        };
                        ppm_out = Some(p.clone());
                        i += 2;
                    }
                    "--type-text" => {
                        let Some(s) = args.get(i + 1) else {
                            eprintln!("error: --type-text requires <STR>");
                            std::process::exit(1);
                        };
                        let unescaped = s.replace("\\r", "\r").replace("\\n", "\n");
                        type_text = Some(unescaped);
                        i += 2;
                    }
                    "--iters" => {
                        let Some(n_str) = args.get(i + 1) else {
                            eprintln!("error: --iters requires <N>");
                            std::process::exit(1);
                        };
                        match n_str.parse::<u64>() {
                            Ok(v) => iters = v,
                            Err(e) => {
                                eprintln!("error: invalid --iters: {e}");
                                std::process::exit(1);
                            }
                        }
                        i += 2;
                    }
                    "--backend=ssa" => {
                        use_tree_backend = false;
                        i += 1;
                    }
                    "--backend=tree" => {
                        use_tree_backend = true;
                        i += 1;
                    }
                    "--backend" => {
                        let Some(b) = args.get(i + 1) else {
                            eprintln!("error: --backend requires ssa|tree");
                            std::process::exit(1);
                        };
                        match b.as_str() {
                            "ssa" => use_tree_backend = false,
                            "tree" => use_tree_backend = true,
                            other => {
                                eprintln!("error: unknown --backend '{other}' (expected ssa|tree)");
                                std::process::exit(1);
                            }
                        }
                        i += 2;
                    }
                    other => {
                        if file.is_none() {
                            file = Some(other.to_string());
                        } else if let Ok(v) = other.parse::<u64>() {
                            arg0 = v;
                        }
                        i += 1;
                    }
                }
            }

            match file {
                None => Err("usage: k0 run [--ui | --ui-headless N] <file.k0|.k0b> [arg0] [--iters N]".to_string()),
                Some(f) if ui_mode || headless_frames.is_some() => {
                    load_any_program(Path::new(&f)).and_then(|prog| {
                        if prog.is_dag {
                            return Err("UI mode currently expects a single-agent .k0 program".to_string());
                        }
                        let opt = optimize(&prog.nodes[0]);
                        let jit_bytes = if use_tree_backend {
                            compile_to_bytes_tree(&opt)?
                        } else {
                            compile_to_bytes(&opt)?
                        };
                        let buf = JitBuffer::from_bytes(&jit_bytes)?;
                        if let Some(frames) = headless_frames {
                            run_ui_headless(
                                buf.as_fn(),
                                &prog.init_mem,
                                frames,
                                click_at,
                                ppm_out.as_deref().map(Path::new),
                                hd,
                                caps,
                                type_text.as_deref(),
                            )
                        } else {
                            run_ui_window(buf.as_fn(), &prog.init_mem, &format!("K0-UI: {f}"), hd, caps)
                        }
                    })
                }
                Some(f) => cmd_run(&f, arg0, iters, caps, use_tree_backend),
            }
        }
        Some("bench-par") => {
            let mut threads = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
                .max(1);
            let mut iters = 1_000_000u64;
            let mut arg0 = 0u64;
            let mut file: Option<String> = None;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--threads" => {
                        threads = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(threads);
                        i += 2;
                    }
                    "--iters" => {
                        iters = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(iters);
                        i += 2;
                    }
                    "--arg" => {
                        arg0 = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(arg0);
                        i += 2;
                    }
                    other => {
                        if file.is_none() {
                            file = Some(other.to_string());
                        }
                        i += 1;
                    }
                }
            }
            match file {
                None => Err("usage: k0 bench-par <file.k0|.k0b> [--threads N] [--iters K] [--arg A]".to_string()),
                Some(f) => load_any_program(Path::new(&f)).and_then(|prog| {
                    if prog.is_dag {
                        return Err("bench-par expects a single Pure/State .k0 program".to_string());
                    }
                    if prog.eff == k0c::ast::Eff::Agent {
                        return Err("par_requires_no_io".to_string());
                    }
                    let opt = optimize(&prog.nodes[0]);
                    let bytes = compile_to_bytes(&opt)?;
                    let buf = JitBuffer::from_bytes(&bytes)?;
                    let batch_buf = compile_batch_x64(&opt)
                        .ok()
                        .and_then(|b| JitBuffer::from_bytes(&b).ok());
                    let mut init_mem = [0u64; 256];
                    for &(slot, val) in &prog.init_mem {
                        if slot < 256 {
                            init_mem[slot] = val;
                        }
                    }
                    let arena = vec![0u64; k0c::vm::ARENA_LEN];
                    let st = k0c::par_exec::run_parallel_batch_jit(
                        buf.as_fn(),
                        batch_buf.as_ref().map(|b| b.as_batch_fn()),
                        &init_mem,
                        Some(&arena),
                        arg0,
                        threads,
                        iters,
                    );
                    let compute_ms = (st.elapsed_ns as f64) / 1_000_000.0;
                    let mops = if st.elapsed_ns > 0 {
                        (st.total_calls as f64) * 1000.0 / (st.elapsed_ns as f64)
                    } else {
                        0.0
                    };
                    println!(
                        "PAR_OK threads={} calls={} compute_ms={compute_ms:.3} mops={mops:.3} last={} checksum={}",
                        st.threads, st.total_calls, st.last_result, st.checksum
                    );
                    Ok(())
                }),
            }
        }
        _ => Err("usage: k0 <run|check|explain|patch|mcp|init|build|emit-exe|disasm|bench-par> ...".to_string()),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn return_err(msg: String) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

fn cmd_init(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create dir '{}': {e}", dir.display()))?;
    let mcp_path = dir.join(".mcp.json");
    if !mcp_path.exists() {
        let mcp_json = "{\n  \"mcpServers\": {\n    \"kern0\": {\n      \"command\": \"k0\",\n      \"args\": [\"mcp\", \".\"]\n    }\n  }\n}\n";
        std::fs::write(&mcp_path, mcp_json)
            .map_err(|e| format!("write '{}': {e}", mcp_path.display()))?;
    }
    let agents_path = dir.join("AGENTS.md");
    let kern0_section = "# Kern0 (`K0`) Agent Workflow\n\n- Use `k0_open`, `k0_search_stdlib`, `k0_check`, `k0_patch`, `k0_run`, `k0_bench_par`, and `k0_emit_exe` via the `kern0` MCP server.\n- Syntax: Polish prefix (`\\N0 + a #1`, `a..d` = `@0..@3`), `use libs/<pack>.k0lib`, `@kernel_name`.\n- Always run `k0_check` / `k0_patch` with the latest 16-hex `revision` from `k0_open`.\n";
    if !agents_path.exists() {
        std::fs::write(&agents_path, kern0_section)
            .map_err(|e| format!("write '{}': {e}", agents_path.display()))?;
    } else {
        let existing = std::fs::read_to_string(&agents_path).unwrap_or_default();
        if !existing.contains("Kern0") {
            let mut combined = existing;
            if !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push('\n');
            combined.push_str(kern0_section);
            std::fs::write(&agents_path, combined)
                .map_err(|e| format!("update '{}': {e}", agents_path.display()))?;
        }
    }
    println!("INIT_OK dir={} (.mcp.json + AGENTS.md)", dir.display());
    Ok(())
}
