use std::fs;
use std::path::Path;

use crate::ast::{Eff, Expr};
use crate::wire::{decode_k0b, encode_k0b};

const MAGIC: &[u8; 4] = b"K0LB";
const VERSION: u8 = 1;

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[derive(Debug, Clone)]
pub struct LibEntry {
    pub hash: u64,
    pub eff: Eff,
    pub name: String,
    pub k0b: Vec<u8>,
    pub expr: Expr,
}

#[derive(Debug, Default, Clone)]
pub struct LibPack {
    pub entries: Vec<LibEntry>,
}

impl LibPack {
    pub fn add_kernel(&mut self, name: &str, eff: Eff, expr: Expr) {
        let k0b = encode_k0b(&expr);
        let hash = fnv1a64(&k0b);
        self.entries.push(LibEntry {
            hash,
            eff,
            name: name.to_string(),
            k0b,
            expr,
        });
    }

    pub fn resolve_prefix(&self, hex_prefix: &str) -> Result<&LibEntry, String> {
        if hex_prefix.len() < 4 || hex_prefix.len() > 16 {
            return Err(format!("hash prefix '%{hex_prefix}' must be 4..16 hex chars"));
        }
        let target = hex_prefix.to_ascii_lowercase();
        let mut matched: Option<&LibEntry> = None;
        for entry in &self.entries {
            let full = format!("{:016x}", entry.hash);
            if full.starts_with(&target) {
                if let Some(prev) = matched {
                    if prev.hash != entry.hash {
                        return Err(format!("ambiguous hash prefix '%{hex_prefix}'"));
                    }
                } else {
                    matched = Some(entry);
                }
            }
        }
        matched.ok_or_else(|| format!("unknown hash '%{hex_prefix}'"))
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        let count: u16 = self
            .entries
            .len()
            .try_into()
            .map_err(|_| "too many entries".to_string())?;
        out.extend_from_slice(&count.to_le_bytes());

        for e in &self.entries {
            out.extend_from_slice(&e.hash.to_le_bytes());
            let eff_byte = match e.eff {
                Eff::Pure => 0u8,
                Eff::State => 1u8,
                Eff::Agent => 2u8,
            };
            out.push(eff_byte);
            let name_bytes = e.name.as_bytes();
            let name_len: u8 = name_bytes
                .len()
                .try_into()
                .map_err(|_| "kernel name too long".to_string())?;
            out.push(name_len);
            out.extend_from_slice(name_bytes);
            let k0b_len: u16 = e
                .k0b
                .len()
                .try_into()
                .map_err(|_| "k0b too large".to_string())?;
            out.extend_from_slice(&k0b_len.to_le_bytes());
            out.extend_from_slice(&e.k0b);
        }
        Ok(out)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 7 || &data[0..4] != MAGIC {
            return Err("invalid .k0lib magic".to_string());
        }
        if data[4] != VERSION {
            return Err(format!("unsupported .k0lib version {}", data[4]));
        }
        let count = u16::from_le_bytes([data[5], data[6]]) as usize;
        let mut pos = 7usize;
        let mut entries = Vec::with_capacity(count);

        for _ in 0..count {
            if pos + 10 > data.len() {
                return Err("truncated .k0lib entry header".to_string());
            }
            let hash = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
            pos += 8;
            let eff = match data[pos] {
                0 => Eff::Pure,
                1 => Eff::State,
                2 => Eff::Agent,
                b => return Err(format!("invalid eff byte {b} in .k0lib")),
            };
            pos += 1;
            let name_len = data[pos] as usize;
            pos += 1;
            if pos + name_len + 2 > data.len() {
                return Err("truncated .k0lib entry name".to_string());
            }
            let name = String::from_utf8(data[pos..pos + name_len].to_vec())
                .map_err(|e| format!("invalid utf8 name: {e}"))?;
            pos += name_len;
            let k0b_len = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2;
            if pos + k0b_len > data.len() {
                return Err("truncated .k0lib entry k0b".to_string());
            }
            let k0b = data[pos..pos + k0b_len].to_vec();
            pos += k0b_len;
            let actual_hash = fnv1a64(&k0b);
            if actual_hash != hash {
                return Err(format!("corrupted .k0lib hash for '{name}'"));
            }
            let expr = decode_k0b(&k0b)?;
            entries.push(LibEntry {
                hash,
                eff,
                name,
                k0b,
                expr,
            });
        }

        if pos != data.len() {
            return Err("trailing bytes in .k0lib".to_string());
        }
        Ok(Self { entries })
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
        let bytes = self.to_bytes()?;
        fs::write(path, bytes).map_err(|e| format!("write .k0lib failed: {e}"))
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read .k0lib failed: {e}"))?;
        Self::from_bytes(&bytes)
    }
}
