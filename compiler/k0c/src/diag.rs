use std::fs;
use std::path::Path;

use crate::json::Json;
use crate::libpack::fnv1a64;
use crate::source::load_k0_source_str;
use crate::stdlib::stdlib_catalog;

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub code: &'static str,
    pub class: &'static str,
    pub line: usize,
    pub col: usize,
    pub message: String,
    pub suggestion: Option<String>,
    pub fix_hint: Option<String>,
    pub auto_fixable: bool,
    pub fix_kind: Option<FixKind>,
}

#[derive(Debug, Clone)]
pub enum FixKind {
    ReplaceText { old: String, new: String },
    PrependLine { line: String },
}

#[derive(Debug, Clone)]
pub struct CheckReport {
    pub ok: bool,
    pub file: String,
    pub revision: String,
    pub diagnostics: Vec<Diagnostic>,
}

pub fn rev_hex16(bytes: &[u8]) -> String {
    format!("{:016x}", fnv1a64(bytes))
}

impl Diagnostic {
    pub fn to_json(&self) -> Json {
        let mut fields = vec![
            ("code", Json::Str(self.code.to_string())),
            ("class", Json::Str(self.class.to_string())),
            ("line", Json::Int(self.line as i64)),
            ("col", Json::Int(self.col as i64)),
            ("message", Json::Str(self.message.clone())),
        ];
        if let Some(ref s) = self.suggestion {
            fields.push(("suggestion", Json::Str(s.clone())));
        }
        if let Some(ref h) = self.fix_hint {
            fields.push(("fix_hint", Json::Str(h.clone())));
        }
        fields.push(("auto_fixable", Json::Bool(self.auto_fixable)));
        Json::obj(fields)
    }
}

impl CheckReport {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("ok", Json::Bool(self.ok)),
            ("file", Json::Str(self.file.clone())),
            ("revision", Json::Str(self.revision.clone())),
            (
                "diagnostics",
                Json::Arr(self.diagnostics.iter().map(|d| d.to_json()).collect()),
            ),
        ])
    }
}

pub fn levenshtein(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut cur = vec![0usize; bb.len() + 1];
    for i in 1..=ab.len() {
        cur[0] = i;
        for j in 1..=bb.len() {
            let cost = usize::from(ab[i - 1] != bb[j - 1]);
            cur[j] = (cur[j - 1] + 1).min(prev[j] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[bb.len()]
}

fn find_token_pos(src: &str, needle: &str) -> (usize, usize) {
    for (idx, line) in src.lines().enumerate() {
        if let Some(pos) = line.find(needle) {
            return (idx + 1, pos + 1);
        }
    }
    (1, 1)
}

pub fn classify_error(src: &str, err: &str) -> Diagnostic {
    // 1. Unknown kernel alias `@name` -> K0002 with Levenshtein or missing `use <pack>`
    if let Some(rest) = err.strip_prefix("unknown kernel alias '@") {
        let name = rest.split('\'').next().unwrap_or("");
        let (line, col) = find_token_pos(src, &format!("@{name}"));
        let catalog = stdlib_catalog();
        if let Some(exact) = catalog.iter().find(|e| e.name == name || (!e.alias.is_empty() && e.alias == name)) {
            let use_line = format!("use {}", exact.pack);
            return Diagnostic {
                code: "K0002",
                class: "import",
                line,
                col,
                message: format!("Kernel @{name} is in {}, which is not imported", exact.pack),
                suggestion: Some(use_line.clone()),
                fix_hint: Some(format!("Add '{use_line}' at the top of the file")),
                auto_fixable: true,
                fix_kind: Some(FixKind::PrependLine { line: use_line }),
            };
        }
        let mut matches: Vec<(usize, &'static str, &'static str)> = catalog
            .iter()
            .filter_map(|e| {
                let d_name = levenshtein(name, e.name);
                let d_alias = if e.alias.is_empty() {
                    usize::MAX
                } else {
                    levenshtein(name, e.alias)
                };
                let (d, best_sym) = if d_alias < d_name {
                    (d_alias, e.alias)
                } else {
                    (d_name, e.name)
                };
                if d <= 3 {
                    Some((d, best_sym, e.pack))
                } else if name.len() >= 5 && e.name.starts_with(name) {
                    Some((4, e.name, e.pack))
                } else if name.len() >= 6 && e.name.contains(name) {
                    Some((5, e.name, e.pack))
                } else {
                    None
                }
            })
            .collect();
        matches.sort_by_key(|m| m.0);
        if let Some(&(_, best_name, best_pack)) = matches.first() {
            let single_best = matches.len() == 1 || matches[1].0 > matches[0].0;
            let has_use = src.contains(best_pack);
            let fix_hint = if has_use {
                format!("Replace @{name} with @{best_name}")
            } else {
                format!("Replace @{name} with @{best_name} (and import {best_pack})")
            };
            return Diagnostic {
                code: "K0002",
                class: "import",
                line,
                col,
                message: format!("Unknown kernel @{name}"),
                suggestion: Some(format!("@{best_name}")),
                fix_hint: Some(fix_hint),
                auto_fixable: single_best && has_use,
                fix_kind: if single_best && has_use {
                    Some(FixKind::ReplaceText {
                        old: format!("@{name}"),
                        new: format!("@{best_name}"),
                    })
                } else {
                    None
                },
            };
        }
        return Diagnostic {
            code: "K0002",
            class: "import",
            line,
            col,
            message: format!("Unknown kernel @{name}"),
            suggestion: None,
            fix_hint: Some("Use k0_search_stdlib to find the exact @kernel_name".to_string()),
            auto_fixable: false,
            fix_kind: None,
        };
    }

    if err.contains("read .k0lib failed") || err.contains("invalid .k0lib") {
        return Diagnostic {
            code: "K0002",
            class: "import",
            line: 1,
            col: 1,
            message: err.to_string(),
            suggestion: None,
            fix_hint: Some("Check the 'use libs/<pack>.k0lib' path".to_string()),
            auto_fixable: false,
            fix_kind: None,
        };
    }

    if err.contains("effect") || err.contains("par_requires_no_io") || err.contains("Pure") && err.contains("Agent") {
        return Diagnostic {
            code: "K0004",
            class: "effect",
            line: 1,
            col: 1,
            message: err.to_string(),
            suggestion: None,
            fix_hint: Some("Use effect tier 0 (Pure), 1 (State), or 2 (Agent) matching the body".to_string()),
            auto_fixable: false,
            fix_kind: None,
        };
    }

    if err.contains("typecheck failed") || err.contains("type mismatch") || err.contains("expected type") {
        return Diagnostic {
            code: "K0003",
            class: "type",
            line: 1,
            col: 1,
            message: err.to_string(),
            suggestion: None,
            fix_hint: Some("Verify lambda argument/return types and effect tier".to_string()),
            auto_fixable: false,
            fix_kind: None,
        };
    }

    if err.contains("unbound") || err.contains("undefined") {
        return Diagnostic {
            code: "K0005",
            class: "bind",
            line: 1,
            col: 1,
            message: err.to_string(),
            suggestion: None,
            fix_hint: Some("Verify De Bruijn indices (@0/a, @1/b, ...) or let bindings".to_string()),
            auto_fixable: false,
            fix_kind: None,
        };
    }

    if err.contains("bounds") || err.contains("too large") || err.contains("overflow") || err.contains("limit") || err.contains("arena") || err.contains("duplicate buf") {
        return Diagnostic {
            code: "K0006",
            class: "limit",
            line: 1,
            col: 1,
            message: err.to_string(),
            suggestion: None,
            fix_hint: Some("Check 256-slot scratchpad, 1M-word arena, or integer limits".to_string()),
            auto_fixable: false,
            fix_kind: None,
        };
    }

    Diagnostic {
        code: "K0001",
        class: "parse",
        line: 1,
        col: 1,
        message: err.to_string(),
        suggestion: None,
        fix_hint: Some("Run `k0 explain K0001` or check Kern0 Polish prefix syntax".to_string()),
        auto_fixable: false,
        fix_kind: None,
    }
}

pub fn check_source_str(src: &str, base_dir: &Path, display_name: &str) -> CheckReport {
    let revision = rev_hex16(src.as_bytes());
    match load_k0_source_str(src, base_dir, display_name) {
        Ok(_) => CheckReport {
            ok: true,
            file: display_name.to_string(),
            revision,
            diagnostics: Vec::new(),
        },
        Err(e) => CheckReport {
            ok: false,
            file: display_name.to_string(),
            revision,
            diagnostics: vec![classify_error(src, &e)],
        },
    }
}

pub fn check_file(path: &Path) -> Result<CheckReport, String> {
    let src = fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    Ok(check_source_str(&src, base_dir, &path.display().to_string()))
}

pub fn fix_file(path: &Path) -> Result<(bool, CheckReport), String> {
    let orig = fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let display = path.display().to_string();
    let mut candidate = orig.clone();
    let mut applied = false;

    for _ in 0..4 {
        let rep = check_source_str(&candidate, base_dir, &display);
        if rep.ok {
            if applied {
                fs::write(path, &candidate)
                    .map_err(|e| format!("failed to write '{}': {e}", path.display()))?;
                return Ok((true, check_source_str(&candidate, base_dir, &display)));
            }
            return Ok((false, rep));
        }
        let Some(diag) = rep.diagnostics.first() else {
            return Ok((false, rep));
        };
        if !diag.auto_fixable {
            return Ok((false, rep));
        }
        match &diag.fix_kind {
            Some(FixKind::ReplaceText { old, new }) => {
                if !candidate.contains(old) {
                    return Ok((false, rep));
                }
                candidate = candidate.replacen(old, new, 1);
                applied = true;
            }
            Some(FixKind::PrependLine { line }) => {
                candidate = format!("{line}\n{candidate}");
                applied = true;
            }
            None => return Ok((false, rep)),
        }
    }
    let final_rep = check_source_str(&candidate, base_dir, &display);
    if final_rep.ok && applied {
        fs::write(path, &candidate)
            .map_err(|e| format!("failed to write '{}': {e}", path.display()))?;
        return Ok((true, final_rep));
    }
    Ok((false, check_source_str(&orig, base_dir, &display)))
}

pub fn explain_code(code: &str) -> Result<String, String> {
    let norm = code.trim().to_ascii_uppercase();
    let msg = match norm.as_str() {
        "K0001" => "K0001 (parse): Syntax error, unexpected token, or missing operand.\n  Failing: \\N0 + a\n  Fixed:   \\N0 + a #1",
        "K0002" => "K0002 (import): Unknown @kernel_name or missing `use libs/<pack>.k0lib`.\n  Failing: \\N0 $$$@color_hsv a #220 #255\n  Fixed:   use libs/k0_color.k0lib\n           \\N0 $$$@color_hsv_to_rgb a #220 #255",
        "K0003" => "K0003 (type): Static type mismatch in expression or application.\n  Failing: $\\N0 + a #1 \\N0 a\n  Fixed:   $\\N0 + a #1 #41",
        "K0004" => "K0004 (effect): Effect isolation violation (e.g. Agent I/O `!`/`~` inside Pure `0` or State `1`).\n  Failing: \\N0 !1 #42\n  Fixed:   \\N2 !1 #42",
        "K0005" => "K0005 (bind): Unbound De Bruijn index (`a`/`@0`, `b`/`@1`, ...) or undefined `let` name.\n  Failing: \\N0 + a b\n  Fixed:   \\N0\\N0 + a b",
        "K0006" => "K0006 (limit): Exceeds scratchpad/arena bounds or integer/depth limits.",
        "K0007" => "K0007 (revision): `k0 patch` revision hash mismatch; re-open the file with `k0_open` to get the latest `revision`.",
        "K0008" => "K0008 (sandbox): Path traversal outside workspace root or denied host capability.",
        _ => return Err(format!("unknown diagnostic code '{code}' (expected K0001..K0008)")),
    };
    Ok(msg.to_string())
}
