use std::fs;
use std::io::{BufRead, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use crate::ast::Eff;
use crate::diag::{check_file, check_source_str, rev_hex16};
use crate::host_rt::{native_emit, native_recv, NativeHostRt};
use crate::jit_x64::{compile_batch_x64, compile_to_bytes, HostVTable, JitBuffer};
use crate::json::{parse_json, Json};
use crate::opt::optimize;
use crate::par_exec::run_parallel_batch_jit;
use crate::patch::apply_patch;
use crate::pe_x64::emit_pe32_plus_exe;
use crate::source::load_any_program;
use crate::stdlib::stdlib_catalog;
use crate::wire::encode_k0b;

fn resolve_confined_path(root: &Path, raw: &str) -> Result<PathBuf, Json> {
    let candidate = Path::new(raw);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root.join(candidate)
    };

    // Normalize `.` and `..` lexically first to reject obvious escapes before disk access
    let mut norm = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !norm.pop() {
                    return Err(sandbox_err(raw));
                }
            }
            other => norm.push(other.as_os_str()),
        }
    }

    let resolved = if norm.exists() {
        fs::canonicalize(&norm).map_err(|_| sandbox_err(raw))?
    } else {
        let parent = norm.parent().ok_or_else(|| sandbox_err(raw))?;
        let file_name = norm.file_name().ok_or_else(|| sandbox_err(raw))?;
        let canon_parent = fs::canonicalize(parent).map_err(|_| sandbox_err(raw))?;
        canon_parent.join(file_name)
    };

    if !resolved.starts_with(root) {
        return Err(sandbox_err(raw));
    }
    Ok(resolved)
}

fn sandbox_err(raw: &str) -> Json {
    Json::obj(vec![
        ("ok", Json::Bool(false)),
        (
            "diagnostics",
            Json::Arr(vec![Json::obj(vec![
                ("code", Json::Str("K0008".to_string())),
                ("class", Json::Str("sandbox".to_string())),
                ("path", Json::Str(raw.to_string())),
                (
                    "message",
                    Json::Str(format!("Path '{raw}' escapes sandbox root")),
                ),
            ])]),
        ),
    ])
}

fn tool_schema_list() -> Json {
    Json::Arr(vec![
        tool_def(
            "k0_open",
            "Read a .k0 file with line numbers and its 16-hex revision hash.",
            vec![
                ("path", "string", "Relative path inside workspace root"),
                ("start_line", "integer", "Optional 1-based start line"),
                ("end_line", "integer", "Optional 1-based end line"),
            ],
            vec!["path"],
        ),
        tool_def(
            "k0_check",
            "Parse, resolve stdlib, typecheck, and effect-check a .k0 file or inline source.",
            vec![
                ("path", "string", "Relative path to .k0 file"),
                ("source", "string", "Optional inline Kern0 source"),
            ],
            vec![],
        ),
        tool_def(
            "k0_patch",
            "Atomically patch lines [start_line..=end_line] only if revision matches and k0 check passes.",
            vec![
                ("path", "string", "Relative path to .k0 file"),
                ("revision", "string", "16-hex revision hash from k0_open"),
                ("start_line", "integer", "1-based start line"),
                ("end_line", "integer", "1-based end line"),
                ("replacement", "string", "Replacement text"),
            ],
            vec!["path", "revision", "start_line", "end_line", "replacement"],
        ),
        tool_def(
            "k0_run",
            "Execute a verified .k0 program on Kern0's native x86-64 JIT (capabilities denied by default).",
            vec![
                ("path", "string", "Relative path to .k0 or .k0b"),
                ("arg", "integer", "Optional u64 argument (default 0)"),
            ],
            vec!["path"],
        ),
        tool_def(
            "k0_bench_par",
            "Run a Pure/State .k0 kernel on Kern0's 16-core persistent worker pool (PAR_RUN).",
            vec![
                ("path", "string", "Relative path to .k0 or .k0b"),
                ("calls", "integer", "Total kernel calls"),
                ("arg", "integer", "Optional u64 argument (default 0)"),
            ],
            vec!["path", "calls"],
        ),
        tool_def(
            "k0_search_stdlib",
            "Search all 45 .k0lib packs / 281 verified kernels by name, pack, or semantics.",
            vec![
                ("query", "string", "Search keyword"),
                ("limit", "integer", "Max results (default 10)"),
            ],
            vec!["query"],
        ),
        tool_def(
            "k0_emit_exe",
            "Compile a verified .k0 program directly into a standalone Windows PE32+ .exe.",
            vec![
                ("path", "string", "Relative path to .k0 source"),
                ("out_path", "string", "Relative output .exe path"),
            ],
            vec!["path", "out_path"],
        ),
    ])
}

fn tool_def(
    name: &str,
    description: &str,
    props: Vec<(&str, &str, &str)>,
    required: Vec<&str>,
) -> Json {
    let prop_objs = props
        .into_iter()
        .map(|(k, ty, desc)| {
            (
                k.to_string(),
                Json::obj(vec![
                    ("type", Json::Str(ty.to_string())),
                    ("description", Json::Str(desc.to_string())),
                ]),
            )
        })
        .collect();
    Json::obj(vec![
        ("name", Json::Str(name.to_string())),
        ("description", Json::Str(description.to_string())),
        (
            "inputSchema",
            Json::obj(vec![
                ("type", Json::Str("object".to_string())),
                ("properties", Json::Obj(prop_objs)),
                (
                    "required",
                    Json::Arr(required.into_iter().map(|r| Json::Str(r.to_string())).collect()),
                ),
            ]),
        ),
    ])
}

fn ok_text_result(payload: Json, is_error: bool) -> Json {
    Json::obj(vec![
        (
            "content",
            Json::Arr(vec![Json::obj(vec![
                ("type", Json::Str("text".to_string())),
                ("text", Json::Str(payload.encode())),
            ])]),
        ),
        ("isError", Json::Bool(is_error)),
    ])
}

fn handle_tool_call(root: &Path, name: &str, args: &Json) -> Result<Json, String> {
    match name {
        "k0_open" => {
            let raw = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("missing 'path'")?;
            let path = match resolve_confined_path(root, raw) {
                Ok(p) => p,
                Err(err_json) => return Ok(ok_text_result(err_json, true)),
            };
            let bytes = fs::read(&path).map_err(|e| format!("read '{}': {e}", path.display()))?;
            let rev = rev_hex16(&bytes);
            let text = String::from_utf8(bytes).map_err(|e| format!("utf8: {e}"))?;
            let lines: Vec<&str> = text.lines().collect();
            let start = args.get("start_line").and_then(|v| v.as_usize()).unwrap_or(1).max(1);
            let end = args
                .get("end_line")
                .and_then(|v| v.as_usize())
                .unwrap_or(lines.len())
                .min(lines.len());
            let mut numbered = Vec::new();
            if start <= end && !lines.is_empty() {
                for (i, line) in lines[start - 1..end].iter().enumerate() {
                    numbered.push(format!("{:>4}: {}", start + i, line));
                }
            }
            Ok(ok_text_result(
                Json::obj(vec![
                    ("ok", Json::Bool(true)),
                    ("path", Json::Str(raw.to_string())),
                    ("revision", Json::Str(rev)),
                    ("total_lines", Json::Int(lines.len() as i64)),
                    ("content", Json::Str(numbered.join("\n"))),
                ]),
                false,
            ))
        }
        "k0_check" => {
            if let Some(src) = args.get("source").and_then(|v| v.as_str()) {
                let rep = check_source_str(src, root, "<inline>");
                let is_err = !rep.ok;
                return Ok(ok_text_result(rep.to_json(), is_err));
            }
            let raw = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("missing 'path' or 'source'")?;
            let path = match resolve_confined_path(root, raw) {
                Ok(p) => p,
                Err(err_json) => return Ok(ok_text_result(err_json, true)),
            };
            let rep = check_file(&path)?;
            let is_err = !rep.ok;
            Ok(ok_text_result(rep.to_json(), is_err))
        }
        "k0_patch" => {
            let raw = args.get("path").and_then(|v| v.as_str()).ok_or("missing 'path'")?;
            let rev = args.get("revision").and_then(|v| v.as_str()).ok_or("missing 'revision'")?;
            let start = args.get("start_line").and_then(|v| v.as_usize()).ok_or("missing 'start_line'")?;
            let end = args.get("end_line").and_then(|v| v.as_usize()).ok_or("missing 'end_line'")?;
            let repl = args.get("replacement").and_then(|v| v.as_str()).ok_or("missing 'replacement'")?;
            let path = match resolve_confined_path(root, raw) {
                Ok(p) => p,
                Err(err_json) => return Ok(ok_text_result(err_json, true)),
            };
            let out = apply_patch(&path, rev, start, end, repl)?;
            let is_err = !out.get("ok").and_then(|v| match v { Json::Bool(b) => Some(*b), _ => None }).unwrap_or(false);
            Ok(ok_text_result(out, is_err))
        }
        "k0_run" => {
            let raw = args.get("path").and_then(|v| v.as_str()).ok_or("missing 'path'")?;
            let arg = args.get("arg").and_then(|v| v.as_u64()).unwrap_or(0);
            let path = match resolve_confined_path(root, raw) {
                Ok(p) => p,
                Err(err_json) => return Ok(ok_text_result(err_json, true)),
            };
            let prog = load_any_program(&path)?;
            if prog.is_dag {
                return Err("k0_run expects a single-expression .k0 program".to_string());
            }
            let opt = optimize(&prog.nodes[0]);
            let bytes = compile_to_bytes(&opt)?;
            let buf = JitBuffer::from_bytes(&bytes)?;
            let f = buf.as_fn();
            let mut mem = [0u64; 256];
            for &(slot, val) in &prog.init_mem {
                if slot < 256 {
                    mem[slot] = val;
                }
            }
            let mut arena = vec![0u64; crate::vm::ARENA_LEN];
            let mut rt = NativeHostRt::new(arg);
            let mut vt = HostVTable {
                ctx: (&mut rt as *mut NativeHostRt) as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: native_emit,
                recv_fn: native_recv,
                arena: arena.as_mut_ptr(),
            };
            let t0 = Instant::now();
            let res = unsafe { f(arg, &mut vt as *mut HostVTable) };
            let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            Ok(ok_text_result(
                Json::obj(vec![
                    ("ok", Json::Bool(true)),
                    ("result", Json::Int(res as i64)),
                    ("mem0", Json::Int(mem[0] as i64)),
                    ("elapsed_us", Json::Float((elapsed_us * 100.0).round() / 100.0)),
                ]),
                false,
            ))
        }
        "k0_bench_par" => {
            let raw = args.get("path").and_then(|v| v.as_str()).ok_or("missing 'path'")?;
            let calls = args.get("calls").and_then(|v| v.as_u64()).ok_or("missing 'calls'")?;
            let arg = args.get("arg").and_then(|v| v.as_u64()).unwrap_or(0);
            let path = match resolve_confined_path(root, raw) {
                Ok(p) => p,
                Err(err_json) => return Ok(ok_text_result(err_json, true)),
            };
            let prog = load_any_program(&path)?;
            if prog.is_dag || prog.eff == Eff::Agent {
                return Ok(ok_text_result(
                    Json::obj(vec![
                        ("ok", Json::Bool(false)),
                        ("error", Json::Str("par_requires_no_io".to_string())),
                    ]),
                    true,
                ));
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
            let threads = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
                .max(1);
            let st = run_parallel_batch_jit(
                buf.as_fn(),
                batch_buf.as_ref().map(|b| b.as_batch_fn()),
                &init_mem,
                None,
                arg,
                threads,
                calls,
            );
            let elapsed_ms = (st.elapsed_ns as f64) / 1_000_000.0;
            let mops = if st.elapsed_ns > 0 {
                (st.total_calls as f64) * 1000.0 / (st.elapsed_ns as f64)
            } else {
                0.0
            };
            Ok(ok_text_result(
                Json::obj(vec![
                    ("ok", Json::Bool(true)),
                    ("threads", Json::Int(st.threads as i64)),
                    ("calls", Json::Int(st.total_calls as i64)),
                    ("elapsed_ms", Json::Float((elapsed_ms * 1000.0).round() / 1000.0)),
                    ("mops_per_sec", Json::Float((mops * 100.0).round() / 100.0)),
                    ("last", Json::Int(st.last_result as i64)),
                    ("checksum", Json::Int(st.checksum as i64)),
                ]),
                false,
            ))
        }
        "k0_search_stdlib" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("").to_ascii_lowercase();
            let limit = args.get("limit").and_then(|v| v.as_usize()).unwrap_or(10).clamp(1, 50);
            let matches: Vec<Json> = stdlib_catalog()
                .into_iter()
                .filter(|e| {
                    query.is_empty()
                        || e.name.to_ascii_lowercase().contains(&query)
                        || (!e.alias.is_empty() && e.alias.to_ascii_lowercase().contains(&query))
                        || e.pack.to_ascii_lowercase().contains(&query)
                        || e.semantics.to_ascii_lowercase().contains(&query)
                })
                .take(limit)
                .map(|e| {
                    let mut fields = vec![
                        ("name", Json::Str(format!("@{}", e.name))),
                        ("pack", Json::Str(e.pack.to_string())),
                        ("eff", Json::Str(format!("{:?}", e.eff))),
                        ("semantics", Json::Str(e.semantics.to_string())),
                    ];
                    if !e.alias.is_empty() {
                        fields.push(("alias", Json::Str(format!("@{}", e.alias))));
                    }
                    Json::obj(fields)
                })
                .collect();
            Ok(ok_text_result(
                Json::obj(vec![
                    ("ok", Json::Bool(true)),
                    ("count", Json::Int(matches.len() as i64)),
                    ("kernels", Json::Arr(matches)),
                ]),
                false,
            ))
        }
        "k0_emit_exe" => {
            let raw = args.get("path").and_then(|v| v.as_str()).ok_or("missing 'path'")?;
            let out_raw = args.get("out_path").and_then(|v| v.as_str()).ok_or("missing 'out_path'")?;
            let path = match resolve_confined_path(root, raw) {
                Ok(p) => p,
                Err(err_json) => return Ok(ok_text_result(err_json, true)),
            };
            let out_path = match resolve_confined_path(root, out_raw) {
                Ok(p) => p,
                Err(err_json) => return Ok(ok_text_result(err_json, true)),
            };
            let prog = load_any_program(&path)?;
            if prog.is_dag {
                return Err("k0_emit_exe expects a single-expression .k0 program".to_string());
            }
            let opt = optimize(&prog.nodes[0]);
            let k0b = encode_k0b(&opt);
            let jit_bytes = compile_to_bytes(&opt)?;
            let exe_bytes = emit_pe32_plus_exe(&jit_bytes, &prog.init_mem, &out_path)?;
            Ok(ok_text_result(
                Json::obj(vec![
                    ("ok", Json::Bool(true)),
                    ("out_path", Json::Str(out_raw.to_string())),
                    ("exe_bytes", Json::Int(exe_bytes as i64)),
                    ("k0b_bytes", Json::Int(k0b.len() as i64)),
                ]),
                false,
            ))
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

pub fn run_mcp_server(root_dir: &Path) -> Result<(), String> {
    let canon_root = fs::canonicalize(root_dir)
        .map_err(|e| format!("failed to canonicalize MCP root '{}': {e}", root_dir.display()))?;
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read failed: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = match parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = Json::obj(vec![
                    ("jsonrpc", Json::Str("2.0".to_string())),
                    ("id", Json::Null),
                    (
                        "error",
                        Json::obj(vec![
                            ("code", Json::Int(-32700)),
                            ("message", Json::Str(format!("Parse error: {e}"))),
                        ]),
                    ),
                ]);
                writeln!(out, "{}", err_resp.encode()).ok();
                out.flush().ok();
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        if id.is_none() || method == "notifications/initialized" {
            continue;
        }
        let req_id = id.unwrap();

        let resp = match method {
            "initialize" => Json::obj(vec![
                ("jsonrpc", Json::Str("2.0".to_string())),
                ("id", req_id),
                (
                    "result",
                    Json::obj(vec![
                        ("protocolVersion", Json::Str("2024-11-05".to_string())),
                        (
                            "capabilities",
                            Json::obj(vec![("tools", Json::Obj(Vec::new()))]),
                        ),
                        (
                            "serverInfo",
                            Json::obj(vec![
                                ("name", Json::Str("kern0-mcp".to_string())),
                                ("version", Json::Str("3.4.0".to_string())),
                            ]),
                        ),
                    ]),
                ),
            ]),
            "ping" => Json::obj(vec![
                ("jsonrpc", Json::Str("2.0".to_string())),
                ("id", req_id),
                ("result", Json::Obj(Vec::new())),
            ]),
            "tools/list" => Json::obj(vec![
                ("jsonrpc", Json::Str("2.0".to_string())),
                ("id", req_id),
                (
                    "result",
                    Json::obj(vec![("tools", tool_schema_list())]),
                ),
            ]),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(Json::Obj(Vec::new()));
                let tname = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let targs = params.get("arguments").cloned().unwrap_or(Json::Obj(Vec::new()));
                match handle_tool_call(&canon_root, tname, &targs) {
                    Ok(res) => Json::obj(vec![
                        ("jsonrpc", Json::Str("2.0".to_string())),
                        ("id", req_id),
                        ("result", res),
                    ]),
                    Err(e) => Json::obj(vec![
                        ("jsonrpc", Json::Str("2.0".to_string())),
                        ("id", req_id),
                        (
                            "error",
                            Json::obj(vec![
                                ("code", Json::Int(-32602)),
                                ("message", Json::Str(e)),
                            ]),
                        ),
                    ]),
                }
            }
            other => Json::obj(vec![
                ("jsonrpc", Json::Str("2.0".to_string())),
                ("id", req_id),
                (
                    "error",
                    Json::obj(vec![
                        ("code", Json::Int(-32601)),
                        ("message", Json::Str(format!("Method not found: {other}"))),
                    ]),
                ),
            ]),
        };

        writeln!(out, "{}", resp.encode()).map_err(|e| format!("stdout write failed: {e}"))?;
        out.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    }
    Ok(())
}
