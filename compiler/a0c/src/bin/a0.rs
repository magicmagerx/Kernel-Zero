use std::env;
use std::path::Path;
use std::time::Instant;

use a0c::dag::compile_dag_to_bytes;
use a0c::host_rt::{native_emit, native_recv, HostCapabilities, NativeHostRt};
use a0c::jit_arm64::compile_to_arm64_bytes;
use a0c::jit_x64::{compile_to_bytes, HostVTable, JitBuffer};
use a0c::libpack::fnv1a64;
use a0c::opt::optimize;
use a0c::pe_x64::emit_pe32_plus_exe;
use a0c::source::{load_a0_source, load_any_program, save_a0b_program};
use a0c::win_ui::{run_ui_headless, run_ui_window};
use a0c::wire::encode_a0b;

fn format_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" ")
}

fn cmd_check(file: &str) -> Result<(), String> {
    let prog = load_any_program(Path::new(file))?;
    if prog.is_dag {
        let total_a0b: usize = prog.nodes.iter().map(|n| encode_a0b(n).len()).sum();
        println!(
            "OK [DAG] file={file} nodes={} mem_init={} a0b_bytes={total_a0b}",
            prog.nodes.len(),
            prog.init_mem.len()
        );
    } else {
        let a0b = encode_a0b(&prog.nodes[0]);
        let h = fnv1a64(&a0b);
        println!(
            "OK file={file} type=({:?}, {}) a0b_bytes={} hash=%{:08x} mem_init={}",
            prog.eff,
            prog.ty.to_compact(),
            a0b.len(),
            (h >> 32) as u32,
            prog.init_mem.len()
        );
    }
    Ok(())
}

fn cmd_build(file: &str, out: &str) -> Result<(), String> {
    let prog = load_a0_source(Path::new(file))?;
    let out_path = Path::new(out);
    save_a0b_program(&prog, out_path)?;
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
        return Err("emit-exe currently supports single-expression pure/state .a0 programs".to_string());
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

fn cmd_disasm(file: &str, arch: &str) -> Result<(), String> {
    let prog = load_any_program(Path::new(file))?;
    if prog.is_dag {
        let opt_nodes: Vec<_> = prog.nodes.iter().map(optimize).collect();
        let bytes = compile_dag_to_bytes(&opt_nodes)?;
        println!("DISASM [DAG, arch=x64] bytes={} hex={}", bytes.len(), format_hex(&bytes));
        return Ok(());
    }
    let a0b = encode_a0b(&prog.nodes[0]);
    let opt = optimize(&prog.nodes[0]);
    let machine = match arch {
        "arm64" => compile_to_arm64_bytes(&opt)?,
        _ => compile_to_bytes(&opt)?,
    };
    println!("Canonical: {}", prog.nodes[0].to_compact());
    println!("A0B ({} B): {}", a0b.len(), format_hex(&a0b));
    println!("{arch} ({} B): {}", machine.len(), format_hex(&machine));
    Ok(())
}

fn cmd_run(file: &str, arg0: u64, iters: u64, caps: HostCapabilities) -> Result<(), String> {
    let prog = load_any_program(Path::new(file))?;
    let t_c0 = Instant::now();
    let (jit_bytes, n_slices) = if prog.is_dag {
        let opt_nodes: Vec<_> = prog.nodes.iter().map(optimize).collect();
        (compile_dag_to_bytes(&opt_nodes)?, prog.nodes.len())
    } else {
        let opt = optimize(&prog.nodes[0]);
        (compile_to_bytes(&opt)?, 1)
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
    let mut arena = vec![0u64; a0c::vm::ARENA_LEN];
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
    let args: Vec<String> = env::args().collect();
    let res = match args.get(1).map(|s| s.as_str()) {
        Some("check") => args
            .get(2)
            .ok_or_else(|| "usage: a0 check <file.a0|.a0b>".to_string())
            .and_then(|f| cmd_check(f)),
        Some("build") => {
            let file = args.get(2).ok_or_else(|| "usage: a0 build <file.a0> -o <out.a0b>".to_string());
            let out = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                args.get(4).map(|s| s.as_str())
            } else {
                None
            };
            match (file, out) {
                (Ok(f), Some(o)) => cmd_build(f, o),
                _ => Err("usage: a0 build <file.a0> -o <out.a0b>".to_string()),
            }
        }
        Some("emit-exe") => {
            let file = args.get(2).ok_or_else(|| "usage: a0 emit-exe <file.a0> -o <out.exe>".to_string());
            let out = if args.get(3).map(|s| s.as_str()) == Some("-o") {
                args.get(4).map(|s| s.as_str())
            } else {
                None
            };
            match (file, out) {
                (Ok(f), Some(o)) => cmd_emit_exe(f, o),
                _ => Err("usage: a0 emit-exe <file.a0> -o <out.exe>".to_string()),
            }
        }
        Some("disasm") => {
            let file = args.get(2).ok_or_else(|| "usage: a0 disasm <file.a0|.a0b> [--arch x64|arm64]".to_string());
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
                None => Err("usage: a0 run [--ui | --ui-headless N] <file.a0|.a0b> [arg0] [--iters N]".to_string()),
                Some(f) if ui_mode || headless_frames.is_some() => {
                    load_any_program(Path::new(&f)).and_then(|prog| {
                        if prog.is_dag {
                            return Err("UI mode currently expects a single-agent .a0 program".to_string());
                        }
                        let opt = optimize(&prog.nodes[0]);
                        let jit_bytes = compile_to_bytes(&opt)?;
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
                            run_ui_window(buf.as_fn(), &prog.init_mem, &format!("A0-UI: {f}"), hd, caps)
                        }
                    })
                }
                Some(f) => cmd_run(&f, arg0, iters, caps),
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
                None => Err("usage: a0 bench-par <file.a0|.a0b> [--threads N] [--iters K] [--arg A]".to_string()),
                Some(f) => load_any_program(Path::new(&f)).and_then(|prog| {
                    if prog.is_dag {
                        return Err("bench-par expects a single Pure/State .a0 program".to_string());
                    }
                    if prog.eff == a0c::ast::Eff::Agent {
                        return Err("par_requires_no_io".to_string());
                    }
                    let opt = optimize(&prog.nodes[0]);
                    let bytes = compile_to_bytes(&opt)?;
                    let buf = JitBuffer::from_bytes(&bytes)?;
                    let mut init_mem = [0u64; 256];
                    for &(slot, val) in &prog.init_mem {
                        if slot < 256 {
                            init_mem[slot] = val;
                        }
                    }
                    let arena = vec![0u64; a0c::vm::ARENA_LEN];
                    let st = a0c::par_exec::run_parallel_jit(
                        buf.as_fn(),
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
        _ => Err("usage: a0 <run|check|build|emit-exe|disasm|bench-par> ...".to_string()),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
