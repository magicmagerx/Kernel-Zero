use crate::ast::{Eff, Expr, Ty};

pub fn encode_uleb128(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

pub fn decode_uleb128(bytes: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        if *pos >= bytes.len() {
            return Err("unexpected EOF in LEB128".to_string());
        }
        let byte = bytes[*pos];
        *pos += 1;
        if shift == 63 && byte > 1 {
            return Err("LEB128 overflow".to_string());
        }
        if shift >= 64 {
            return Err("LEB128 overflow".to_string());
        }
        result |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

#[cfg(test)]
mod tests {
    use super::decode_uleb128;

    #[test]
    fn rejects_invalid_tenth_uleb128_byte() {
        for final_byte in [0x02, 0x7F, 0x80, 0x81] {
            let mut bytes = vec![0x80; 9];
            bytes.push(final_byte);
            assert!(decode_uleb128(&bytes, &mut 0).is_err(), "{final_byte:#04x}");
        }
    }

    #[test]
    fn decodes_maximum_uleb128_u64() {
        let mut bytes = vec![0xFF; 9];
        bytes.push(0x01);
        assert_eq!(decode_uleb128(&bytes, &mut 0), Ok(u64::MAX));
    }
}

fn encode_eff(eff: Eff) -> u8 {
    match eff {
        Eff::Pure => 0,
        Eff::State => 1,
        Eff::Agent => 2,
    }
}

fn decode_eff(bytes: &[u8], pos: &mut usize) -> Result<Eff, String> {
    match decode_uleb128(bytes, pos)? {
        0 => Ok(Eff::Pure),
        1 => Ok(Eff::State),
        2 => Ok(Eff::Agent),
        v => Err(format!("invalid eff tag {v}")),
    }
}

fn encode_ty(ty: &Ty, out: &mut Vec<u8>) {
    match ty {
        Ty::Nat => out.push(0),
        Ty::Fn(a, eff, b) => {
            out.push(1);
            encode_ty(a, out);
            out.push(encode_eff(*eff));
            encode_ty(b, out);
        }
    }
}

fn decode_ty(bytes: &[u8], pos: &mut usize) -> Result<Ty, String> {
    match decode_uleb128(bytes, pos)? {
        0 => Ok(Ty::Nat),
        1 => {
            let a = decode_ty(bytes, pos)?;
            let eff = decode_eff(bytes, pos)?;
            let b = decode_ty(bytes, pos)?;
            Ok(Ty::Fn(Box::new(a), eff, Box::new(b)))
        }
        v => Err(format!("invalid ty tag {v}")),
    }
}

fn encode_expr_into(expr: &Expr, out: &mut Vec<u8>) {
    match expr {
        Expr::Var(i) => {
            out.push(0);
            encode_uleb128(*i, out);
        }
        Expr::Lit(n) => {
            out.push(1);
            encode_uleb128(*n, out);
        }
        Expr::Add(a, b) => {
            out.push(2);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::Sub(a, b) => {
            out.push(3);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::Mul(a, b) => {
            out.push(4);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::Ifz(c, t, f) => {
            out.push(5);
            encode_expr_into(c, out);
            encode_expr_into(t, out);
            encode_expr_into(f, out);
        }
        Expr::Lam(a, eff, b) => {
            out.push(6);
            encode_ty(a, out);
            out.push(encode_eff(*eff));
            encode_expr_into(b, out);
        }
        Expr::App(f, a) => {
            out.push(7);
            encode_expr_into(f, out);
            encode_expr_into(a, out);
        }
        Expr::Emit(ch, e) => {
            out.push(8);
            encode_uleb128(*ch, out);
            encode_expr_into(e, out);
        }
        Expr::Recv(ch) => {
            out.push(9);
            encode_uleb128(*ch, out);
        }
        Expr::Loop(n, i, b) => {
            out.push(10);
            encode_expr_into(n, out);
            encode_expr_into(i, out);
            encode_expr_into(b, out);
        }
        Expr::Load(idx) => {
            out.push(11);
            encode_expr_into(idx, out);
        }
        Expr::Store(i, v) => {
            out.push(12);
            encode_expr_into(i, out);
            encode_expr_into(v, out);
        }
        Expr::Eq(a, b) => {
            out.push(13);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::Band(a, b) => {
            out.push(14);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::Bor(a, b) => {
            out.push(15);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::Shr(a, b) => {
            out.push(16);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::Div(a, b) => {
            out.push(21);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::Mod(a, b) => {
            out.push(22);
            encode_expr_into(a, out);
            encode_expr_into(b, out);
        }
        Expr::ArenaLoad(idx) => {
            out.push(17);
            encode_expr_into(idx, out);
        }
        Expr::ArenaStore(idx, val) => {
            out.push(18);
            encode_expr_into(idx, out);
            encode_expr_into(val, out);
        }
        Expr::ArenaLoad8(idx) => {
            out.push(23);
            encode_expr_into(idx, out);
        }
        Expr::ArenaStore8(idx, val) => {
            out.push(24);
            encode_expr_into(idx, out);
            encode_expr_into(val, out);
        }
        Expr::ArenaDot(n, wb, xb) => {
            out.push(19);
            encode_expr_into(n, out);
            encode_expr_into(wb, out);
            encode_expr_into(xb, out);
        }
        Expr::WhileBounded(n, init, body) => {
            out.push(20);
            encode_expr_into(n, out);
            encode_expr_into(init, out);
            encode_expr_into(body, out);
        }
        Expr::FAdd(a, b) => { out.push(25); encode_expr_into(a, out); encode_expr_into(b, out); }
        Expr::FSub(a, b) => { out.push(26); encode_expr_into(a, out); encode_expr_into(b, out); }
        Expr::FMul(a, b) => { out.push(27); encode_expr_into(a, out); encode_expr_into(b, out); }
        Expr::FDiv(a, b) => { out.push(28); encode_expr_into(a, out); encode_expr_into(b, out); }
        Expr::FSqrt(a) => { out.push(29); encode_expr_into(a, out); }
        Expr::FLt(a, b) => { out.push(30); encode_expr_into(a, out); encode_expr_into(b, out); }
        Expr::FFromI(a) => { out.push(31); encode_expr_into(a, out); }
        Expr::FToI(a) => { out.push(32); encode_expr_into(a, out); }
        Expr::ArenaLoad32(i) => { out.push(33); encode_expr_into(i, out); }
        Expr::ArenaStore32(i, v) => { out.push(34); encode_expr_into(i, out); encode_expr_into(v, out); }
        Expr::WeightLoad32(i) => { out.push(35); encode_expr_into(i, out); }
        Expr::InLoad32(i) => { out.push(36); encode_expr_into(i, out); }
        Expr::OutStore32(i, v) => { out.push(37); encode_expr_into(i, out); encode_expr_into(v, out); }
        Expr::F32DotW(n, wi, ai) => {
            out.push(38);
            encode_expr_into(n, out);
            encode_expr_into(wi, out);
            encode_expr_into(ai, out);
        }
        Expr::F32DotA(n, a1, a2) => {
            out.push(39);
            encode_expr_into(n, out);
            encode_expr_into(a1, out);
            encode_expr_into(a2, out);
        }
        Expr::I8DotW(n, wi, ai) => {
            out.push(40);
            encode_expr_into(n, out);
            encode_expr_into(wi, out);
            encode_expr_into(ai, out);
        }
        Expr::I8DotA(n, a1, a2) => {
            out.push(41);
            encode_expr_into(n, out);
            encode_expr_into(a1, out);
            encode_expr_into(a2, out);
        }
    }
}

pub fn encode_k0b(expr: &Expr) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    encode_expr_into(expr, &mut out);
    out
}

fn decode_expr_at(bytes: &[u8], pos: &mut usize) -> Result<Expr, String> {
    match decode_uleb128(bytes, pos)? {
        0 => Ok(Expr::Var(decode_uleb128(bytes, pos)?)),
        1 => Ok(Expr::Lit(decode_uleb128(bytes, pos)?)),
        2 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Add(Box::new(a), Box::new(b)))
        }
        3 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Sub(Box::new(a), Box::new(b)))
        }
        4 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Mul(Box::new(a), Box::new(b)))
        }
        5 => {
            let c = decode_expr_at(bytes, pos)?;
            let t = decode_expr_at(bytes, pos)?;
            let f = decode_expr_at(bytes, pos)?;
            Ok(Expr::Ifz(Box::new(c), Box::new(t), Box::new(f)))
        }
        6 => {
            let a = decode_ty(bytes, pos)?;
            let eff = decode_eff(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Lam(a, eff, Box::new(b)))
        }
        7 => {
            let f = decode_expr_at(bytes, pos)?;
            let a = decode_expr_at(bytes, pos)?;
            Ok(Expr::App(Box::new(f), Box::new(a)))
        }
        8 => {
            let ch = decode_uleb128(bytes, pos)?;
            let e = decode_expr_at(bytes, pos)?;
            Ok(Expr::Emit(ch, Box::new(e)))
        }
        9 => Ok(Expr::Recv(decode_uleb128(bytes, pos)?)),
        10 => {
            let n = decode_expr_at(bytes, pos)?;
            let i = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Loop(Box::new(n), Box::new(i), Box::new(b)))
        }
        11 => {
            let idx = decode_expr_at(bytes, pos)?;
            Ok(Expr::Load(Box::new(idx)))
        }
        12 => {
            let i = decode_expr_at(bytes, pos)?;
            let v = decode_expr_at(bytes, pos)?;
            Ok(Expr::Store(Box::new(i), Box::new(v)))
        }
        13 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Eq(Box::new(a), Box::new(b)))
        }
        14 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Band(Box::new(a), Box::new(b)))
        }
        15 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Bor(Box::new(a), Box::new(b)))
        }
        16 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Shr(Box::new(a), Box::new(b)))
        }
        17 => {
            let idx = decode_expr_at(bytes, pos)?;
            Ok(Expr::ArenaLoad(Box::new(idx)))
        }
        18 => {
            let i = decode_expr_at(bytes, pos)?;
            let v = decode_expr_at(bytes, pos)?;
            Ok(Expr::ArenaStore(Box::new(i), Box::new(v)))
        }
        23 => {
            let idx = decode_expr_at(bytes, pos)?;
            Ok(Expr::ArenaLoad8(Box::new(idx)))
        }
        24 => {
            let i = decode_expr_at(bytes, pos)?;
            let v = decode_expr_at(bytes, pos)?;
            Ok(Expr::ArenaStore8(Box::new(i), Box::new(v)))
        }
        25 => { let a = decode_expr_at(bytes, pos)?; let b = decode_expr_at(bytes, pos)?; Ok(Expr::FAdd(Box::new(a), Box::new(b))) }
        26 => { let a = decode_expr_at(bytes, pos)?; let b = decode_expr_at(bytes, pos)?; Ok(Expr::FSub(Box::new(a), Box::new(b))) }
        27 => { let a = decode_expr_at(bytes, pos)?; let b = decode_expr_at(bytes, pos)?; Ok(Expr::FMul(Box::new(a), Box::new(b))) }
        28 => { let a = decode_expr_at(bytes, pos)?; let b = decode_expr_at(bytes, pos)?; Ok(Expr::FDiv(Box::new(a), Box::new(b))) }
        29 => { let a = decode_expr_at(bytes, pos)?; Ok(Expr::FSqrt(Box::new(a))) }
        30 => { let a = decode_expr_at(bytes, pos)?; let b = decode_expr_at(bytes, pos)?; Ok(Expr::FLt(Box::new(a), Box::new(b))) }
        31 => { let a = decode_expr_at(bytes, pos)?; Ok(Expr::FFromI(Box::new(a))) }
        32 => { let a = decode_expr_at(bytes, pos)?; Ok(Expr::FToI(Box::new(a))) }
        33 => { let i = decode_expr_at(bytes, pos)?; Ok(Expr::ArenaLoad32(Box::new(i))) }
        34 => { let i = decode_expr_at(bytes, pos)?; let v = decode_expr_at(bytes, pos)?; Ok(Expr::ArenaStore32(Box::new(i), Box::new(v))) }
        35 => { let i = decode_expr_at(bytes, pos)?; Ok(Expr::WeightLoad32(Box::new(i))) }
        36 => { let i = decode_expr_at(bytes, pos)?; Ok(Expr::InLoad32(Box::new(i))) }
        37 => { let i = decode_expr_at(bytes, pos)?; let v = decode_expr_at(bytes, pos)?; Ok(Expr::OutStore32(Box::new(i), Box::new(v))) }
        38 => {
            let n = decode_expr_at(bytes, pos)?;
            let wi = decode_expr_at(bytes, pos)?;
            let ai = decode_expr_at(bytes, pos)?;
            Ok(Expr::F32DotW(Box::new(n), Box::new(wi), Box::new(ai)))
        }
        39 => {
            let n = decode_expr_at(bytes, pos)?;
            let a1 = decode_expr_at(bytes, pos)?;
            let a2 = decode_expr_at(bytes, pos)?;
            Ok(Expr::F32DotA(Box::new(n), Box::new(a1), Box::new(a2)))
        }
        40 => {
            let n = decode_expr_at(bytes, pos)?;
            let wi = decode_expr_at(bytes, pos)?;
            let ai = decode_expr_at(bytes, pos)?;
            Ok(Expr::I8DotW(Box::new(n), Box::new(wi), Box::new(ai)))
        }
        41 => {
            let n = decode_expr_at(bytes, pos)?;
            let a1 = decode_expr_at(bytes, pos)?;
            let a2 = decode_expr_at(bytes, pos)?;
            Ok(Expr::I8DotA(Box::new(n), Box::new(a1), Box::new(a2)))
        }
        19 => {
            let n = decode_expr_at(bytes, pos)?;
            let wb = decode_expr_at(bytes, pos)?;
            let xb = decode_expr_at(bytes, pos)?;
            Ok(Expr::ArenaDot(Box::new(n), Box::new(wb), Box::new(xb)))
        }
        20 => {
            let n = decode_expr_at(bytes, pos)?;
            let i = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::WhileBounded(Box::new(n), Box::new(i), Box::new(b)))
        }
        21 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Div(Box::new(a), Box::new(b)))
        }
        22 => {
            let a = decode_expr_at(bytes, pos)?;
            let b = decode_expr_at(bytes, pos)?;
            Ok(Expr::Mod(Box::new(a), Box::new(b)))
        }
        tag => Err(format!("invalid AST tag {tag}")),
    }
}

pub fn decode_k0b(bytes: &[u8]) -> Result<Expr, String> {
    let mut pos = 0;
    let expr = decode_expr_at(bytes, &mut pos)?;
    if pos != bytes.len() {
        return Err(format!("trailing bytes in K0B stream at {pos}/{}", bytes.len()));
    }
    Ok(expr)
}
