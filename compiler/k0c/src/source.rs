use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{Eff, Expr, Ty};
use crate::libpack::LibPack;
use crate::parser::parse_expr_with_lib;
use crate::stdlib::short_alias;
use crate::typecheck::typecheck;
use crate::vm::ARENA_LEN;
use crate::wire::{decode_k0b, encode_k0b};

const K0BP_MAGIC: &[u8; 4] = b"K0BP";
const K0BP_VERSION: u8 = 1;

#[derive(Debug, Clone)]
pub struct K0Program {
    pub is_dag: bool,
    pub init_mem: Vec<(usize, u64)>,
    pub nodes: Vec<Expr>,
    pub eff: Eff,
    pub ty: Ty,
}

fn resolve_lib_path(base_dir: &Path, lib_arg: &str) -> PathBuf {
    let rel = base_dir.join(lib_arg);
    if rel.exists() {
        return rel;
    }
    let cwd_rel = PathBuf::from(lib_arg);
    if cwd_rel.exists() {
        return cwd_rel;
    }
    if let Ok(home) = std::env::var("KERN0_HOME") {
        let h = PathBuf::from(home).join(lib_arg);
        if h.exists() {
            return h;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(dir) = cur {
                let cand = dir.join(lib_arg);
                if cand.exists() {
                    return cand;
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    cwd_rel
}

fn expand_named_aliases(src: &str, aliases: &HashMap<String, String>) -> Result<String, String> {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let rest = &src[i + 1..];
            if let Some(first) = rest.chars().next() {
                if first.is_ascii_alphabetic() || first == '_' {
                    let mut end = i + 1;
                    while end < bytes.len()
                        && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                    {
                        end += 1;
                    }
                    let name = &src[i + 1..end];
                    let hash = aliases
                        .get(name)
                        .ok_or_else(|| format!("unknown kernel alias '@{name}' (did you forget 'use <pack.k0lib>'?)"))?;
                    out.push_str(hash);
                    i = end;
                    continue;
                }
            }
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

fn parse_escaped_string(s: &str) -> Result<Vec<u8>, String> {
    let trimmed = s.trim();
    if !trimmed.starts_with('"') || !trimmed.ends_with('"') || trimmed.len() < 2 {
        return Err(format!("expected double-quoted string literal, got '{trimmed}'"));
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut out = Vec::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push(b'\n'),
                Some('r') => out.push(b'\r'),
                Some('t') => out.push(b'\t'),
                Some('0') => out.push(0),
                Some('\\') => out.push(b'\\'),
                Some('"') => out.push(b'"'),
                Some(other) => return Err(format!("unknown escape '\\{other}' in str_def")),
                None => return Err("trailing '\\' in str_def".to_string()),
            }
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
    }
    Ok(out)
}

fn pack_cstr_words(arena_idx: usize, bytes: &[u8]) -> Vec<(usize, u64)> {
    let mut nul_terminated = Vec::with_capacity(bytes.len() + 1);
    nul_terminated.extend_from_slice(bytes);
    nul_terminated.push(0);
    let words = (nul_terminated.len() + 7) / 8;
    let mut out = Vec::with_capacity(words);
    for w in 0..words {
        let mut word = 0u64;
        for b in 0..8 {
            let idx = w * 8 + b;
            if idx < nul_terminated.len() {
                word |= (nul_terminated[idx] as u64) << (b * 8);
            }
        }
        out.push((arena_idx + w, word));
    }
    out
}

fn build_init_strings_expr(stores: &[(usize, u64)]) -> String {
    if stores.is_empty() {
        return "#0".to_string();
    }
    let mut iter = stores.iter().rev();
    let (last_idx, last_val) = iter.next().unwrap();
    let mut acc = format!("$\\N0 #0 }} #{last_idx} #{last_val}");
    for (idx, val) in iter {
        acc = format!("$\\N1 {acc} }} #{idx} #{val}");
    }
    acc
}

fn eval_macro_arg(arg: &str, consts: &HashMap<String, u64>) -> Result<u64, String> {
    let t = arg.trim();
    if let Some((lhs, rhs)) = t.split_once('+') {
        return Ok(eval_macro_arg(lhs, consts)?.wrapping_add(eval_macro_arg(rhs, consts)?));
    }
    if let Some((lhs, rhs)) = t.split_once('-') {
        return Ok(eval_macro_arg(lhs, consts)?.saturating_sub(eval_macro_arg(rhs, consts)?));
    }
    if let Some((lhs, rhs)) = t.split_once('*') {
        return Ok(eval_macro_arg(lhs, consts)?.wrapping_mul(eval_macro_arg(rhs, consts)?));
    }
    if let Some(rest) = t.strip_prefix('#') {
        return rest
            .trim()
            .parse::<u64>()
            .map_err(|e| format!("invalid integer literal '{t}': {e}"));
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u64::from_str_radix(hex.trim(), 16)
            .map_err(|e| format!("invalid hex literal '{t}': {e}"));
    }
    if let Some(&v) = consts.get(t) {
        return Ok(v);
    }
    if let Ok(v) = t.parse::<u64>() {
        return Ok(v);
    }
    Err(format!("unknown macro argument '{t}'"))
}

fn rename_ident_in_expr(src: &str, map: &HashMap<String, String>) -> String {
    let mut out = String::with_capacity(src.len() + 32);
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let prev_is_prefix = i > 0 && matches!(bytes[i - 1], b'\\' | b'@' | b'%' | b'#' | b'~' | b'!');
            let mut end = i + 1;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            let ident = &src[i..end];
            if !prev_is_prefix {
                if let Some(repl) = map.get(ident) {
                    out.push_str(repl);
                    i = end;
                    continue;
                }
            }
            out.push_str(ident);
            i = end;
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn split_balanced_args(s: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                args.push(s[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        args.push(tail.to_string());
    }
    args
}

fn expand_local_fns(
    src: &str,
    fns: &HashMap<String, (Vec<String>, String)>,
) -> Result<String, String> {
    if fns.is_empty() {
        return Ok(src.to_string());
    }
    let mut cur = src.to_string();
    let mut call_id = 0usize;
    for _pass in 0..16 {
        let mut changed = false;
        let mut out = String::with_capacity(cur.len());
        let bytes = cur.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let prev_is_prefix = i > 0 && matches!(bytes[i - 1], b'\\' | b'@' | b'%' | b'#' | b'~' | b'!');
                let mut end = i + 1;
                while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                    end += 1;
                }
                let ident = &cur[i..end];
                if !prev_is_prefix {
                    if let Some((params, body)) = fns.get(ident) {
                        let mut ws = end;
                        while ws < bytes.len() && bytes[ws].is_ascii_whitespace() {
                            ws += 1;
                        }
                        if ws < bytes.len() && bytes[ws] == b'(' {
                            let mut depth = 1usize;
                            let mut j = ws + 1;
                            while j < bytes.len() && depth > 0 {
                                if bytes[j] == b'(' {
                                    depth += 1;
                                } else if bytes[j] == b')' {
                                    depth -= 1;
                                }
                                j += 1;
                            }
                            if depth != 0 {
                                return Err(format!("unclosed call to local fn '{ident}('"));
                            }
                            let arg_str = &cur[ws + 1..j - 1];
                            let args = split_balanced_args(arg_str);
                            if args.len() != params.len() {
                                return Err(format!(
                                    "fn '{ident}' expects {} args, got {}",
                                    params.len(),
                                    args.len()
                                ));
                            }
                            call_id += 1;
                            let mut rename = HashMap::new();
                            let mut expanded_call = String::new();
                            for (p, a) in params.iter().zip(args.iter()) {
                                let fresh = format!("__k0fn_{call_id}_{p}");
                                expanded_call.push_str(&format!("let {fresh} = {a}; "));
                                rename.insert(p.clone(), fresh);
                            }
                            expanded_call.push_str(&rename_ident_in_expr(body, &rename));
                            out.push_str(&expanded_call);
                            i = j;
                            changed = true;
                            continue;
                        }
                    }
                }
                out.push_str(ident);
                i = end;
                continue;
            }
            let ch = cur[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        cur = out;
        if !changed {
            break;
        }
    }
    Ok(cur)
}

fn expand_macros_and_consts(src: &str, consts: &HashMap<String, u64>) -> Result<String, String> {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            // Do not touch single-letter K0-Dense De Bruijn shorthands (a,b,c,d) or type 'N'
            // when they are not followed by alphanumeric/_ or '('.
            let prev_is_prefix = i > 0 && matches!(bytes[i - 1], b'\\' | b'@' | b'%' | b'#' | b'~' | b'!');
            let mut end = i + 1;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            let ident = &src[i..end];
            if !prev_is_prefix {
                // Check for pack_* macro call: ident(...)
                let mut ws_end = end;
                while ws_end < bytes.len() && bytes[ws_end].is_ascii_whitespace() {
                    ws_end += 1;
                }
                if ws_end < bytes.len() && bytes[ws_end] == b'(' && ident.starts_with("pack_") {
                    let close = src[ws_end + 1..]
                        .find(')')
                        .ok_or_else(|| format!("unclosed '{ident}('"))?;
                    let args_str = &src[ws_end + 1..ws_end + 1 + close];
                    let args: Vec<u64> = args_str
                        .split(',')
                        .map(|a| eval_macro_arg(a, consts))
                        .collect::<Result<Vec<_>, _>>()?;
                    let packed = match ident {
                        "pack_box" => {
                            if args.len() != 4 {
                                return Err("pack_box expects 4 args (x, y, w, h)".to_string());
                            }
                            (args[0] & 0xFFF)
                                | ((args[1] & 0xFFF) << 12)
                                | ((args[2] & 0xFFF) << 24)
                                | ((args[3] & 0xFFF) << 36)
                        }
                        "pack_box_c" => {
                            if args.len() != 6 {
                                return Err("pack_box_c expects 6 args (x, y, w, h, c_idle, c_hover)".to_string());
                            }
                            (args[0] & 0xFFF)
                                | ((args[1] & 0xFFF) << 12)
                                | ((args[2] & 0xFFF) << 24)
                                | ((args[3] & 0xFFF) << 36)
                                | ((args[4] & 0xFF) << 48)
                                | ((args[5] & 0xFF) << 56)
                        }
                        "pack_xy_c" => {
                            if args.len() != 3 {
                                return Err("pack_xy_c expects 3 args (x, y, c)".to_string());
                            }
                            (args[0] & 0xFFF) | ((args[1] & 0xFFF) << 12) | ((args[2] & 0xFF) << 24)
                        }
                        "pack_rc" => {
                            if args.len() != 2 {
                                return Err("pack_rc expects 2 args (r, c)".to_string());
                            }
                            (args[0] & 0x3F) | ((args[1] & 0xFF) << 6)
                        }
                        "pack_xy_arena" => {
                            if args.len() != 3 {
                                return Err("pack_xy_arena expects 3 args (x, y, idx)".to_string());
                            }
                            (args[0] & 0xFFF) | ((args[1] & 0xFFF) << 12) | (args[2] << 24)
                        }
                        "pack_text_cfg" => {
                            if args.len() != 3 {
                                return Err("pack_text_cfg expects 3 args (len, scale, c)".to_string());
                            }
                            (args[0] & 0x3F) | ((args[1] & 0x3) << 6) | ((args[2] & 0xFF) << 8)
                        }
                        _ => return Err(format!("unknown macro '{ident}'")),
                    };
                    out.push('#');
                    out.push_str(&packed.to_string());
                    i = ws_end + 1 + close + 1;
                    continue;
                }
                if let Some(&val) = consts.get(ident) {
                    out.push('#');
                    out.push_str(&val.to_string());
                    i = end;
                    continue;
                }
            }
            out.push_str(ident);
            i = end;
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

struct SugarDesugarer<'a> {
    src: &'a str,
    pos: usize,
    scope: Vec<Option<String>>,
    lib: &'a LibPack,
}

impl<'a> SugarDesugarer<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn read_ident(&mut self) -> Result<String, String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected identifier at byte {}", self.pos));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn read_digits(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected integer at byte {}", self.pos));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn read_ty(&mut self) -> Result<String, String> {
        if self.rest().starts_with("->") {
            self.pos += 2;
            let a = self.read_ty()?;
            let eff = self.read_eff_char()?;
            let b = self.read_ty()?;
            return Ok(format!("->{a}{eff}{b}"));
        }
        let ch = self
            .rest()
            .chars()
            .next()
            .ok_or_else(|| "unexpected EOF in type".to_string())?;
        self.pos += ch.len_utf8();
        match ch {
            'N' => Ok("N".to_string()),
            '→' => {
                let a = self.read_ty()?;
                let eff = self.read_eff_char()?;
                let b = self.read_ty()?;
                Ok(format!("→{a}{eff}{b}"))
            }
            _ => Err(format!("expected type 'N' or '→', got '{ch}'")),
        }
    }

    fn read_eff_char(&mut self) -> Result<char, String> {
        let ch = self
            .rest()
            .chars()
            .next()
            .ok_or_else(|| "unexpected EOF in effect".to_string())?;
        self.pos += ch.len_utf8();
        if matches!(ch, '0' | '1' | '2') {
            Ok(ch)
        } else {
            Err(format!("expected effect '0', '1', or '2', got '{ch}'"))
        }
    }

    fn lookup_var(&self, name: &str) -> Option<usize> {
        for (depth, slot) in self.scope.iter().rev().enumerate() {
            if let Some(bound) = slot {
                if bound == name {
                    return Some(depth);
                }
            }
        }
        None
    }

    fn desugar_expr(&mut self) -> Result<(String, Eff), String> {
        self.skip_ws();
        // Check for `let <ident> = <expr>; <body>`
        if self.rest().starts_with("let") {
            let after_kw = self.src.as_bytes().get(self.pos + 3).copied();
            if after_kw.is_some_and(|b| b.is_ascii_whitespace()) {
                self.pos += 3;
                let var_name = self.read_ident()?;
                self.skip_ws();
                if !self.rest().starts_with('=') {
                    return Err(format!("expected '=' after 'let {var_name}'"));
                }
                self.pos += 1;
                let (val_src, val_eff) = self.desugar_expr()?;
                self.skip_ws();
                if !self.rest().starts_with(';') {
                    return Err(format!("expected ';' after 'let {var_name} = ...'"));
                }
                self.pos += 1;
                self.scope.push(Some(var_name));
                let (body_src, body_eff) = self.desugar_expr()?;
                self.scope.pop();
                let eff_digit = match body_eff {
                    Eff::Pure => '0',
                    Eff::State => '1',
                    Eff::Agent => '2',
                };
                let combined_eff = val_eff.join(body_eff);
                return Ok((format!("$\\N{eff_digit} {body_src} {val_src}"), combined_eff));
            }
        }

        let ch = self
            .rest()
            .chars()
            .next()
            .ok_or_else(|| "unexpected end of expression".to_string())?;

        // Ergonomic `load8 <idx>` / `store8 <idx> <val>` aliases for `B` / `S`
        if self.rest().starts_with("load8") {
            let after = self.src.as_bytes().get(self.pos + 5).copied();
            if after.is_some_and(|b| b.is_ascii_whitespace()) {
                self.pos += 5;
                let (a, e1) = self.desugar_expr()?;
                return Ok((format!("B {a}"), Eff::State.join(e1)));
            }
        }
        if self.rest().starts_with("store8") {
            let after = self.src.as_bytes().get(self.pos + 6).copied();
            if after.is_some_and(|b| b.is_ascii_whitespace()) {
                self.pos += 6;
                let (a, e1) = self.desugar_expr()?;
                let (b, e2) = self.desugar_expr()?;
                return Ok((format!("S {a} {b}"), Eff::State.join(e1).join(e2)));
            }
        }

        // FP32 literal sugar: `f32#<float>` -> `#<u32_ieee754_bits>`
        if self.rest().starts_with("f32#") {
            self.pos += 4;
            let start = self.pos;
            let bytes = self.src.as_bytes();
            while self.pos < bytes.len()
                && !bytes[self.pos].is_ascii_whitespace()
                && bytes[self.pos] != b';'
                && bytes[self.pos] != b')'
            {
                self.pos += 1;
            }
            let raw = &self.src[start..self.pos];
            let val: f32 = raw
                .parse()
                .map_err(|_| format!("invalid f32 literal 'f32#{raw}'"))?;
            return Ok((format!("#{}", val.to_bits()), Eff::Pure));
        }

        // Ergonomic FP32 / NEON / DSP aliases
        let fp_aliases_1: &[(&str, &str, Eff)] = &[
            ("fsqrt", "FQ", Eff::Pure),
            ("f32_from_u64", "FI", Eff::Pure),
            ("u64_from_f32", "FU", Eff::Pure),
            ("load32", "FL", Eff::State),
            ("wload32", "FW", Eff::State),
            ("inload32", "FN", Eff::State),
        ];
        for &(kw, core_op, base_eff) in fp_aliases_1 {
            if self.rest().starts_with(kw) {
                let after = self.src.as_bytes().get(self.pos + kw.len()).copied();
                if after.is_some_and(|b| b.is_ascii_whitespace()) {
                    self.pos += kw.len();
                    let (a, e1) = self.desugar_expr()?;
                    return Ok((format!("{core_op} {a}"), base_eff.join(e1)));
                }
            }
        }
        let fp_aliases_2: &[(&str, &str, Eff)] = &[
            ("fadd", "F+", Eff::Pure),
            ("fsub", "F-", Eff::Pure),
            ("fmul", "F*", Eff::Pure),
            ("fdiv", "F/", Eff::Pure),
            ("flt", "F<", Eff::Pure),
            ("store32", "FS", Eff::State),
            ("outstore32", "FO", Eff::State),
        ];
        for &(kw, core_op, base_eff) in fp_aliases_2 {
            if self.rest().starts_with(kw) {
                let after = self.src.as_bytes().get(self.pos + kw.len()).copied();
                if after.is_some_and(|b| b.is_ascii_whitespace()) {
                    self.pos += kw.len();
                    let (a, e1) = self.desugar_expr()?;
                    let (b, e2) = self.desugar_expr()?;
                    return Ok((format!("{core_op} {a} {b}"), base_eff.join(e1).join(e2)));
                }
            }
        }
        let fp_aliases_3: &[(&str, &str, Eff)] = &[
            ("f32dot_w", "FD", Eff::State),
            ("f32dot_a", "FA", Eff::State),
            ("i8dot_w", "ID", Eff::State),
            ("i8dot_a", "IA", Eff::State),
        ];
        for &(kw, core_op, base_eff) in fp_aliases_3 {
            if self.rest().starts_with(kw) {
                let after = self.src.as_bytes().get(self.pos + kw.len()).copied();
                if after.is_some_and(|b| b.is_ascii_whitespace()) {
                    self.pos += kw.len();
                    let (a, e1) = self.desugar_expr()?;
                    let (b, e2) = self.desugar_expr()?;
                    let (c, e3) = self.desugar_expr()?;
                    return Ok((
                        format!("{core_op} {a} {b} {c}"),
                        base_eff.join(e1).join(e2).join(e3),
                    ));
                }
            }
        }

        // Named variable reference from `let` scope
        if ch.is_ascii_alphabetic() || ch == '_' {
            let mut end = self.pos + ch.len_utf8();
            let bytes = self.src.as_bytes();
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            let ident = &self.src[self.pos..end];
            if let Some(db_idx) = self.lookup_var(ident) {
                self.pos = end;
                return Ok((format!("@{db_idx}"), Eff::Pure));
            }
        }

        self.pos += ch.len_utf8();
        match ch {
            '@' => {
                let n = self.read_digits()?;
                Ok((format!("@{n}"), Eff::Pure))
            }
            'a' | 'b' | 'c' | 'd' => Ok((ch.to_string(), Eff::Pure)),
            '#' => {
                let n = self.read_digits()?;
                Ok((format!("#{n}"), Eff::Pure))
            }
            '~' => {
                let n = self.read_digits()?;
                Ok((format!("~{n}"), Eff::Agent))
            }
            '!' => {
                let ch_num = self.read_digits()?;
                let (e, _) = self.desugar_expr()?;
                Ok((format!("!{ch_num} {e}"), Eff::Agent))
            }
            '%' => {
                let start = self.pos;
                while let Some(c) = self.rest().chars().next() {
                    if c.is_ascii_hexdigit() {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let prefix = &self.src[start..self.pos];
                let eff = self
                    .lib
                    .resolve_prefix(prefix)
                    .map(|e| e.eff)
                    .unwrap_or(Eff::Agent);
                Ok((format!("%{prefix}"), eff))
            }
            'λ' | '\\' => {
                let ty = self.read_ty()?;
                let eff_ch = self.read_eff_char()?;
                self.scope.push(None);
                let (body, _) = self.desugar_expr()?;
                self.scope.pop();
                Ok((format!("{ch}{ty}{eff_ch} {body}"), Eff::Pure))
            }
            '$' => {
                let (f, e1) = self.desugar_expr()?;
                let (a, e2) = self.desugar_expr()?;
                // Note: if f is a lambda, its body effect is already inside f;
                // conservative join with Agent if f is a kernel call or lambda app.
                let eff = if f.starts_with("\\") || f.starts_with("λ") {
                    // Extract the lambda's declared effect digit after the type
                    let lam_eff = if f.contains("2 ") {
                        Eff::Agent
                    } else if f.contains("1 ") {
                        Eff::State
                    } else {
                        Eff::Pure
                    };
                    e1.join(e2).join(lam_eff)
                } else {
                    e1.join(e2)
                };
                Ok((format!("$ {f} {a}"), eff))
            }
            '+' | '-' | '*' | '=' | '&' | '|' | '>' | '/' | ':' | ']' | '}' | 'A' | 'S' => {
                let (a, e1) = self.desugar_expr()?;
                let (b, e2) = self.desugar_expr()?;
                let base = if matches!(ch, ']' | '}' | 'A' | 'S') {
                    Eff::State
                } else {
                    Eff::Pure
                };
                Ok((format!("{ch} {a} {b}"), base.join(e1).join(e2)))
            }
            '[' | '{' | 'B' => {
                let (a, e1) = self.desugar_expr()?;
                Ok((format!("{ch} {a}"), Eff::State.join(e1)))
            }
            '?' | '^' | 'C' | 'K' | 'M' | 'W' => {
                let (a, e1) = self.desugar_expr()?;
                let (b, e2) = self.desugar_expr()?;
                let (c, e3) = self.desugar_expr()?;
                let base = if matches!(ch, 'K' | 'M') {
                    Eff::State
                } else {
                    Eff::Pure
                };
                Ok((format!("{ch} {a} {b} {c}"), base.join(e1).join(e2).join(e3)))
            }
            'G' => {
                let (a, e1) = self.desugar_expr()?;
                let (b, e2) = self.desugar_expr()?;
                let (c, e3) = self.desugar_expr()?;
                let (d, e4) = self.desugar_expr()?;
                Ok((format!("G {a} {b} {c} {d}"), e1.join(e2).join(e3).join(e4)))
            }
            'F' => {
                let sub = self
                    .rest()
                    .chars()
                    .next()
                    .ok_or_else(|| "unexpected end after 'F' opcode".to_string())?;
                self.pos += sub.len_utf8();
                match sub {
                    'Q' | 'I' | 'U' => {
                        let (a, e1) = self.desugar_expr()?;
                        Ok((format!("F{sub} {a}"), e1))
                    }
                    'L' | 'W' | 'N' => {
                        let (a, e1) = self.desugar_expr()?;
                        Ok((format!("F{sub} {a}"), Eff::State.join(e1)))
                    }
                    '+' | '-' | '*' | '/' | '<' => {
                        let (a, e1) = self.desugar_expr()?;
                        let (b, e2) = self.desugar_expr()?;
                        Ok((format!("F{sub} {a} {b}"), e1.join(e2)))
                    }
                    'S' | 'O' => {
                        let (a, e1) = self.desugar_expr()?;
                        let (b, e2) = self.desugar_expr()?;
                        Ok((format!("F{sub} {a} {b}"), Eff::State.join(e1).join(e2)))
                    }
                    'D' | 'A' => {
                        let (a, e1) = self.desugar_expr()?;
                        let (b, e2) = self.desugar_expr()?;
                        let (c, e3) = self.desugar_expr()?;
                        Ok((format!("F{sub} {a} {b} {c}"), Eff::State.join(e1).join(e2).join(e3)))
                    }
                    _ => Err(format!("unknown 'F{sub}' opcode during sugar desugaring")),
                }
            }
            other => Err(format!("unexpected token '{other}' during sugar desugaring")),
        }
    }
}

fn desugar_surface_sugar(src: &str, lib: &LibPack) -> Result<String, String> {
    if !src.contains("let ")
        && !src.contains("let\t")
        && !src.contains("let\n")
        && !src.contains("load8 ")
        && !src.contains("store8 ")
        && !src.contains("f32#")
        && !src.contains("fadd ")
        && !src.contains("fsub ")
        && !src.contains("fmul ")
        && !src.contains("fdiv ")
        && !src.contains("fsqrt ")
        && !src.contains("flt ")
        && !src.contains("f32_from_u64 ")
        && !src.contains("u64_from_f32 ")
        && !src.contains("load32 ")
        && !src.contains("store32 ")
        && !src.contains("wload32 ")
        && !src.contains("inload32 ")
        && !src.contains("outstore32 ")
        && !src.contains("f32dot_w ")
        && !src.contains("f32dot_a ")
        && !src.contains("i8dot_w ")
        && !src.contains("i8dot_a ")
    {
        return Ok(src.to_string());
    }
    let mut d = SugarDesugarer {
        src,
        pos: 0,
        scope: Vec::new(),
        lib,
    };
    let (out, _) = d.desugar_expr()?;
    d.skip_ws();
    if d.pos != src.len() {
        return Err(format!("trailing input after sugar desugaring: '{}'", d.rest()));
    }
    Ok(out)
}

fn strip_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if in_str {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = false;
            }
            i += 1;
        } else {
            if bytes[i] == b'"' {
                in_str = true;
                i += 1;
            } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                return &line[..i];
            } else {
                i += 1;
            }
        }
    }
    line
}

pub fn load_k0_source(path: &Path) -> Result<K0Program, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    load_k0_source_str(&text, base_dir, &path.display().to_string())
}

fn resolve_lib_arg(lib_arg: &str) -> String {
    let t = lib_arg.trim();
    if !t.contains('/') && !t.contains('\\') && !t.ends_with(".k0lib") {
        format!("libs/{t}.k0lib")
    } else {
        t.to_string()
    }
}

fn alloc_bump_span(size: usize, reserved: &mut Vec<(usize, usize)>, cursor: &mut usize) -> Result<usize, String> {
    if size > ARENA_LEN {
        return Err(format!("arena allocation overflow: {size} words exceeds {ARENA_LEN} limit"));
    }
    let mut pos = *cursor;
    loop {
        let end = pos.checked_add(size).ok_or_else(|| "arena allocation overflow".to_string())?;
        if end > ARENA_LEN {
            return Err(format!("arena allocation overflow: offset {pos} + {size} exceeds {ARENA_LEN} limit"));
        }
        let mut bumped = false;
        for &(r_start, r_end) in reserved.iter() {
            if pos < r_end && end > r_start {
                pos = r_end;
                bumped = true;
                break;
            }
        }
        if !bumped {
            reserved.push((pos, end));
            *cursor = end;
            return Ok(pos);
        }
    }
}

pub fn load_k0_source_str(text: &str, base_dir: &Path, display_name: &str) -> Result<K0Program, String> {
    let mut lib = LibPack::default();
    let mut aliases: HashMap<String, String> = HashMap::new();
    let mut init_mem: Vec<(usize, u64)> = Vec::new();
    let mut is_dag = false;
    let mut body_lines: Vec<String> = Vec::new();
    let mut consts: HashMap<String, u64> = HashMap::new();
    let mut str_stores: Vec<(usize, u64)> = Vec::new();
    let mut reserved_spans: Vec<(usize, usize)> = Vec::new();
    let mut auto_bufs: Vec<(String, usize)> = Vec::new();
    let mut auto_strs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut seen_bufs: HashSet<String> = HashSet::new();
    let mut local_fns: HashMap<String, (Vec<String>, String)> = HashMap::new();

    for (lineno, raw_line) in text.lines().enumerate() {
        let line_no_comment = strip_line_comment(raw_line);
        let trimmed = line_no_comment.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("@lib ").or_else(|| trimmed.strip_prefix("use ")) {
            let spec = rest.trim().trim_end_matches(';').trim();
            if let Some((pack_part, list_part)) = spec.split_once("::{") {
                let items_str = list_part
                    .strip_suffix('}')
                    .ok_or_else(|| format!("{display_name}:{}: missing '}}' in selective use", lineno + 1))?;
                let pack_file = resolve_lib_arg(pack_part);
                let p = resolve_lib_path(base_dir, &pack_file);
                let pack = LibPack::load_from_file(&p)
                    .map_err(|e| format!("{display_name}:{}: {e}", lineno + 1))?;
                for item in items_str.split(',') {
                    let it = item.trim();
                    if it.is_empty() {
                        continue;
                    }
                    let (orig, local) = if let Some((a, b)) = it.split_once(" as ") {
                        (a.trim(), b.trim())
                    } else {
                        (it, it)
                    };
                    let entry = pack
                        .entries
                        .iter()
                        .find(|e| e.name == orig || short_alias(&e.name) == orig)
                        .ok_or_else(|| format!("unknown kernel alias '@{orig}' (not in '{pack_file}')"))?;
                    aliases.insert(local.to_string(), format!("%{:08x}", (entry.hash >> 32) as u32));
                }
                lib.entries.extend(pack.entries);
            } else {
                let pack_file = resolve_lib_arg(spec);
                let p = resolve_lib_path(base_dir, &pack_file);
                let pack = LibPack::load_from_file(&p)
                    .map_err(|e| format!("{display_name}:{}: {e}", lineno + 1))?;
                for e in &pack.entries {
                    let h = format!("%{:08x}", (e.hash >> 32) as u32);
                    aliases.insert(e.name.clone(), h.clone());
                    let sa = short_alias(&e.name);
                    if !sa.is_empty() {
                        aliases.insert(sa.to_string(), h);
                    }
                }
                lib.entries.extend(pack.entries);
            }
        } else if let Some(rest) = trimmed.strip_prefix("buf ") {
            let no_semi = rest.trim().trim_end_matches(';').trim();
            let (name_part, size_part) = no_semi
                .split_once('[')
                .ok_or_else(|| format!("{display_name}:{}: usage buf <name>[<size>]", lineno + 1))?;
            let size_str = size_part
                .strip_suffix(']')
                .ok_or_else(|| format!("{display_name}:{}: missing ']' in buf", lineno + 1))?;
            let name = name_part.trim();
            if name.is_empty() {
                return Err(format!("{display_name}:{}: empty buf name", lineno + 1));
            }
            if !seen_bufs.insert(name.to_string()) {
                return Err(format!("duplicate buf '{name}'"));
            }
            let size = eval_macro_arg(size_str.trim(), &consts)
                .map_err(|e| format!("{display_name}:{}: invalid buf size: {e}", lineno + 1))?
                as usize;
            auto_bufs.push((name.to_string(), size));
        } else if let Some(rest) = trimmed.strip_prefix("const ") {
            let no_semi = rest.trim().trim_end_matches(';').trim();
            let (name_part, val_part) = no_semi
                .split_once('=')
                .ok_or_else(|| format!("{display_name}:{}: usage const <NAME> = <expr>", lineno + 1))?;
            let name = name_part.trim();
            if name.is_empty() {
                return Err(format!("{display_name}:{}: empty const name", lineno + 1));
            }
            let val = eval_macro_arg(val_part.trim(), &consts)
                .map_err(|e| format!("{display_name}:{}: invalid const value: {e}", lineno + 1))?;
            consts.insert(name.to_string(), val);
        } else if let Some(rest) = trimmed.strip_prefix("struct ") {
            let no_semi = rest.trim().trim_end_matches(';').trim();
            let (name_part, fields_part) = no_semi
                .split_once('{')
                .ok_or_else(|| format!("{display_name}:{}: usage struct <Name> {{ f0, f1, ... }}", lineno + 1))?;
            let inner = fields_part
                .strip_suffix('}')
                .ok_or_else(|| format!("{display_name}:{}: missing '}}' in struct", lineno + 1))?;
            let sname = name_part.trim();
            if sname.is_empty() {
                return Err(format!("{display_name}:{}: empty struct name", lineno + 1));
            }
            let mut count = 0u64;
            for f in inner.split(',') {
                let fname = f.trim();
                if fname.is_empty() {
                    continue;
                }
                consts.insert(format!("{sname}_{fname}"), count);
                count += 1;
            }
            consts.insert(format!("{sname}_SIZE"), count);
        } else if let Some(rest) = trimmed.strip_prefix("fn ") {
            let no_semi = rest.trim().trim_end_matches(';').trim();
            let (sig, body) = no_semi
                .split_once('=')
                .ok_or_else(|| format!("{display_name}:{}: usage fn <name>(p1, p2) = <expr>", lineno + 1))?;
            let (fname_part, params_part) = sig
                .trim()
                .split_once('(')
                .ok_or_else(|| format!("{display_name}:{}: missing '(' in fn signature", lineno + 1))?;
            let params_inner = params_part
                .trim()
                .strip_suffix(')')
                .ok_or_else(|| format!("{display_name}:{}: missing ')' in fn signature", lineno + 1))?;
            let fname = fname_part.trim();
            if fname.is_empty() {
                return Err(format!("{display_name}:{}: empty fn name", lineno + 1));
            }
            let params: Vec<String> = params_inner
                .split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect();
            local_fns.insert(fname.to_string(), (params, body.trim().to_string()));
        } else if let Some(rest) = trimmed.strip_prefix("@mem ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() != 2 {
                return Err(format!("{display_name}:{}: usage @mem <slot> <val>", lineno + 1));
            }
            let slot = parts[0]
                .parse::<usize>()
                .map_err(|e| format!("{display_name}:{}: invalid slot: {e}", lineno + 1))?;
            let val = parts[1]
                .parse::<u64>()
                .map_err(|e| format!("{display_name}:{}: invalid val: {e}", lineno + 1))?;
            init_mem.push((slot, val));
        } else if let Some(rest) = trimmed.strip_prefix("str_def ") {
            let no_semi = rest.trim_end_matches(';').trim();
            if let Some((lhs, rhs)) = no_semi.split_once('=') {
                let bytes = parse_escaped_string(rhs)
                    .map_err(|e| format!("{display_name}:{}: {e}", lineno + 1))?;
                if let Some((name_part, idx_part)) = lhs.split_once('@') {
                    let name = name_part.trim();
                    let arena_idx = idx_part
                        .trim()
                        .parse::<usize>()
                        .map_err(|e| format!("{display_name}:{}: invalid arena index: {e}", lineno + 1))?;
                    let words = pack_cstr_words(arena_idx, &bytes);
                    reserved_spans.push((arena_idx, arena_idx + words.len()));
                    consts.insert(format!("{name}_IDX"), arena_idx as u64);
                    consts.insert(format!("{name}_LEN"), bytes.len() as u64);
                    str_stores.extend(words);
                } else {
                    let name = lhs.trim();
                    auto_strs.push((name.to_string(), bytes));
                }
            } else {
                // Support `str_def NAME "TEXT"` and `str_def NAME <idx> "TEXT"`
                let q_pos = no_semi
                    .find('"')
                    .ok_or_else(|| format!("{display_name}:{}: missing string literal in str_def", lineno + 1))?;
                let head = no_semi[..q_pos].trim();
                let rhs = &no_semi[q_pos..];
                let bytes = parse_escaped_string(rhs)
                    .map_err(|e| format!("{display_name}:{}: {e}", lineno + 1))?;
                let hparts: Vec<&str> = head.split_whitespace().collect();
                match hparts.as_slice() {
                    [name] => auto_strs.push(((*name).to_string(), bytes)),
                    [name, idx_s] => {
                        let arena_idx = idx_s
                            .parse::<usize>()
                            .map_err(|e| format!("{display_name}:{}: invalid arena index: {e}", lineno + 1))?;
                        let words = pack_cstr_words(arena_idx, &bytes);
                        reserved_spans.push((arena_idx, arena_idx + words.len()));
                        consts.insert(format!("{name}_IDX"), arena_idx as u64);
                        consts.insert(format!("{name}_LEN"), bytes.len() as u64);
                        str_stores.extend(words);
                    }
                    _ => return Err(format!("{display_name}:{}: invalid str_def syntax", lineno + 1)),
                }
            }
        } else if trimmed == "@mode dag" {
            is_dag = true;
        } else {
            body_lines.push(trimmed.to_string());
        }
    }

    let mut arena_cursor = 0usize;
    for (name, size) in auto_bufs {
        let off = alloc_bump_span(size, &mut reserved_spans, &mut arena_cursor)?;
        consts.insert(name.clone(), off as u64);
        consts.insert(format!("{name}_len"), size as u64);
    }
    for (name, bytes) in auto_strs {
        let words_needed = 1 + bytes.len().div_ceil(8);
        let off = alloc_bump_span(words_needed, &mut reserved_spans, &mut arena_cursor)?;
        let words = pack_cstr_words(off, &bytes);
        consts.insert(format!("{name}_IDX"), off as u64);
        consts.insert(format!("{name}_LEN"), bytes.len() as u64);
        consts.entry(name).or_insert(off as u64);
        str_stores.extend(words);
    }

    let raw_body = body_lines.join(" ");
    if raw_body.trim().is_empty() {
        return Err(format!("{display_name}: empty program body"));
    }
    aliases.insert("init_strings".to_string(), build_init_strings_expr(&str_stores));
    let with_fns = expand_local_fns(&raw_body, &local_fns)?;
    let aliased = expand_named_aliases(&with_fns, &aliases)?;
    let expanded = expand_macros_and_consts(&aliased, &consts)?;

    let mut gamma = Vec::new();
    if is_dag {
        let mut nodes = Vec::new();
        for raw_node in expanded.split(";;") {
            let nsrc = raw_node.trim();
            if nsrc.is_empty() {
                continue;
            }
            let desugared = desugar_surface_sugar(nsrc, &lib)?;
            let expr = parse_expr_with_lib(&desugared, Some(&lib))?;
            typecheck(&mut gamma, &expr)
                .ok_or_else(|| format!("typecheck failed on DAG node: {nsrc}"))?;
            nodes.push(expr);
        }
        if nodes.is_empty() {
            return Err("empty DAG body".to_string());
        }
        Ok(K0Program {
            is_dag: true,
            init_mem,
            nodes,
            eff: Eff::Agent,
            ty: Ty::Nat,
        })
    } else {
        let desugared = desugar_surface_sugar(&expanded, &lib)?;
        let expr = parse_expr_with_lib(&desugared, Some(&lib))?;
        let (eff, ty) = typecheck(&mut gamma, &expr)
            .ok_or_else(|| "typecheck failed (effect escape or type mismatch)".to_string())?;
        Ok(K0Program {
            is_dag: false,
            init_mem,
            nodes: vec![expr],
            eff,
            ty,
        })
    }
}

pub fn save_k0b_program(prog: &K0Program, path: &Path) -> Result<(), String> {
    let mut out = Vec::new();
    out.extend_from_slice(K0BP_MAGIC);
    out.push(K0BP_VERSION);
    out.push(if prog.is_dag { 1 } else { 0 });

    let mem_cnt: u16 = prog
        .init_mem
        .len()
        .try_into()
        .map_err(|_| "too many @mem slots".to_string())?;
    out.extend_from_slice(&mem_cnt.to_le_bytes());
    for &(slot, val) in &prog.init_mem {
        let s: u16 = slot.try_into().map_err(|_| "mem slot > u16::MAX".to_string())?;
        out.extend_from_slice(&s.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }

    let node_cnt: u16 = prog
        .nodes
        .len()
        .try_into()
        .map_err(|_| "too many nodes".to_string())?;
    out.extend_from_slice(&node_cnt.to_le_bytes());
    for n in &prog.nodes {
        let k0b = encode_k0b(n);
        let len: u32 = k0b.len().try_into().map_err(|_| "k0b too large".to_string())?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&k0b);
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
    }
    fs::write(path, &out).map_err(|e| format!("write '{}' failed: {e}", path.display()))
}

pub fn load_k0b_program(path: &Path) -> Result<K0Program, String> {
    let data = fs::read(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    if data.len() < 10 || &data[0..4] != K0BP_MAGIC {
        return Err(format!("'{}' is not a valid .k0b program", path.display()));
    }
    if data[4] != K0BP_VERSION {
        return Err(format!("unsupported .k0b version {}", data[4]));
    }
    let is_dag = data[5] != 0;
    let mem_cnt = u16::from_le_bytes([data[6], data[7]]) as usize;
    let mut pos = 8usize;
    let mut init_mem = Vec::with_capacity(mem_cnt);
    for _ in 0..mem_cnt {
        if pos + 10 > data.len() {
            return Err("truncated .k0b @mem table".to_string());
        }
        let slot = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        let val = u64::from_le_bytes(data[pos + 2..pos + 10].try_into().unwrap());
        init_mem.push((slot, val));
        pos += 10;
    }

    if pos + 2 > data.len() {
        return Err("truncated .k0b node count".to_string());
    }
    let node_cnt = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
    pos += 2;
    let mut nodes = Vec::with_capacity(node_cnt);
    let mut gamma = Vec::new();
    let mut last_eff = Eff::Pure;
    let mut last_ty = Ty::Nat;

    for _ in 0..node_cnt {
        if pos + 4 > data.len() {
            return Err("truncated .k0b node length".to_string());
        }
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > data.len() {
            return Err("truncated .k0b node payload".to_string());
        }
        let expr = decode_k0b(&data[pos..pos + len])?;
        pos += len;
        let (eff, ty) = typecheck(&mut gamma, &expr)
            .ok_or_else(|| "typecheck failed on .k0b payload".to_string())?;
        last_eff = eff;
        last_ty = ty;
        nodes.push(expr);
    }

    if pos != data.len() {
        return Err("trailing bytes in .k0b".to_string());
    }

    Ok(K0Program {
        is_dag,
        init_mem,
        nodes,
        eff: if is_dag { Eff::Agent } else { last_eff },
        ty: if is_dag { Ty::Nat } else { last_ty },
    })
}

pub fn load_any_program(path: &Path) -> Result<K0Program, String> {
    if path.extension().and_then(|s| s.to_str()) == Some("k0b") {
        load_k0b_program(path)
    } else {
        load_k0_source(path)
    }
}


#[cfg(test)]
mod v35_tests {
    use super::*;
    use crate::vm::{compile, run, Val};

    #[test]
    fn transpile_const_struct_fn_buf_and_byte_ops() {
        let code = r#"
            const BASE_VAL = 0x10 + 4
            const SLOTS = 2 * 2
            struct Rec { a, b, c }
            buf scratch[SLOTS]
            buf rec[Rec_SIZE]
            fn byte_at(w, off) = + * w #8 off
            fn add2(x, y) = + x y
            let _s0 = store8 byte_at(scratch, #0) #321;
            let _s1 = store8 byte_at(scratch, #1) BASE_VAL;
            let _w = } + rec Rec_b add2(load8 byte_at(scratch, #0), load8 byte_at(scratch, #1));
            { + rec Rec_b
        "#;
        let prog = load_k0_source_str(code, Path::new("."), "v35_test.k0").expect("transpile should succeed");
        let expr = prog.nodes.last().expect("expected root expr");
        let bc = compile(expr);
        let (val, _evs, _m0) = run(100_000, &bc, &|_| 0).expect("vm eval failed");
        // (321 & 0xFF) + (0x10 + 4) = 65 + 20 = 85
        assert_eq!(val, Val::Nat(85));
    }
}
