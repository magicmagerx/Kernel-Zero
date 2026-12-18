use std::fs;
use std::path::Path;

use crate::diag::{check_source_str, rev_hex16};
use crate::json::Json;

pub fn apply_patch(
    path: &Path,
    expected_rev: &str,
    start_line: usize,
    end_line: usize,
    replacement: &str,
) -> Result<Json, String> {
    let orig_bytes = fs::read(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let actual_rev = rev_hex16(&orig_bytes);
    if !actual_rev.eq_ignore_ascii_case(expected_rev.trim()) {
        return Ok(Json::obj(vec![
            ("ok", Json::Bool(false)),
            ("committed", Json::Bool(false)),
            ("file", Json::Str(path.display().to_string())),
            ("revision", Json::Str(actual_rev.clone())),
            (
                "diagnostics",
                Json::Arr(vec![Json::obj(vec![
                    ("code", Json::Str("K0007".to_string())),
                    ("class", Json::Str("revision".to_string())),
                    ("line", Json::Int(1)),
                    ("col", Json::Int(1)),
                    (
                        "message",
                        Json::Str(format!(
                            "Revision mismatch: expected {expected_rev}, actual {actual_rev}"
                        )),
                    ),
                    ("expected_rev", Json::Str(expected_rev.to_string())),
                    ("actual_rev", Json::Str(actual_rev)),
                    (
                        "fix_hint",
                        Json::Str("Re-open the file with k0_open to obtain the latest revision".to_string()),
                    ),
                    ("auto_fixable", Json::Bool(false)),
                ])]),
            ),
        ]));
    }

    let orig = String::from_utf8(orig_bytes)
        .map_err(|e| format!("non-UTF8 file '{}': {e}", path.display()))?;
    let lines: Vec<&str> = orig.lines().collect();
    if start_line == 0 || end_line + 1 < start_line || start_line > lines.len() + 1 {
        return Err(format!(
            "invalid line range {start_line}..={end_line} for {}-line file",
            lines.len()
        ));
    }
    let clamped_end = end_line.min(lines.len());
    let mut new_lines: Vec<String> = Vec::with_capacity(lines.len() + 16);
    for l in &lines[..start_line - 1] {
        new_lines.push((*l).to_string());
    }
    if !replacement.is_empty() {
        for rl in replacement.lines() {
            new_lines.push(rl.to_string());
        }
    }
    if clamped_end < lines.len() {
        for l in &lines[clamped_end..] {
            new_lines.push((*l).to_string());
        }
    }
    let mut candidate = new_lines.join("\n");
    if orig.ends_with('\n') || !candidate.is_empty() {
        candidate.push('\n');
    }

    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let rep = check_source_str(&candidate, base_dir, &path.display().to_string());
    if !rep.ok {
        return Ok(Json::obj(vec![
            ("ok", Json::Bool(false)),
            ("committed", Json::Bool(false)),
            ("file", Json::Str(rep.file)),
            ("revision", Json::Str(actual_rev)),
            (
                "diagnostics",
                Json::Arr(rep.diagnostics.iter().map(|d| d.to_json()).collect()),
            ),
        ]));
    }

    let tmp_path = path.with_extension("k0.tmp");
    fs::write(&tmp_path, &candidate)
        .map_err(|e| format!("failed to write temp file: {e}"))?;
    if let Err(e) = fs::rename(&tmp_path, path) {
        // Fallback overwrite on Windows if rename target exists
        let res = fs::write(path, &candidate);
        let _ = fs::remove_file(&tmp_path);
        res.map_err(|werr| format!("failed to commit patch ({e}; {werr})"))?;
    }

    Ok(Json::obj(vec![
        ("ok", Json::Bool(true)),
        ("committed", Json::Bool(true)),
        ("file", Json::Str(rep.file)),
        ("revision", Json::Str(rep.revision)),
        ("diagnostics", Json::Arr(Vec::new())),
    ]))
}
