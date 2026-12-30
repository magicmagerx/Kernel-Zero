use crate::ast::{Event, Expr};

pub const ARENA_LEN: usize = 1 << 20;
pub const ARENA_MASK: usize = ARENA_LEN - 1;
pub const ARENA_BYTE_MASK: usize = (ARENA_LEN * 8) - 1;
pub const ARENA_U32_MASK: usize = (ARENA_LEN * 2) - 1;

#[derive(Debug, Clone)]
pub enum Instr {
    Access(usize),
    Lit(u64),
    Add,
    Sub,
    Mul,
    Branch(Vec<Instr>, Vec<Instr>),
    Closure(Vec<Instr>),
    Call,
    Emit(u64),
    Recv(u64),
    Loop(Vec<Instr>),
    Load,
    Store,
    Eq,
    Band,
    Bor,
    Shr,
    Div,
    Mod,
    ArenaLoad,
    ArenaStore,
    ArenaLoad8,
    ArenaStore8,
    ArenaDot,
    WhileBounded(Vec<Instr>),
    FAdd,
    FSub,
    FMul,
    FDiv,
    FSqrt,
    FLt,
    FFromI,
    FToI,
    ArenaLoad32,
    ArenaStore32,
    WeightLoad32,
    InLoad32,
    OutStore32,
    F32DotW,
    F32DotA,
    I8DotW,
    I8DotA,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Val {
    Nat(u64),
    Clos(Vec<Val>, Vec<Instr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmError {
    FuelExhausted,
    InvalidProgram,
}

impl PartialEq for Instr {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Instr::Access(a), Instr::Access(b)) => a == b,
            (Instr::Lit(a), Instr::Lit(b)) => a == b,
            (Instr::Add, Instr::Add) => true,
            (Instr::Sub, Instr::Sub) => true,
            (Instr::Mul, Instr::Mul) => true,
            (Instr::Branch(t1, f1), Instr::Branch(t2, f2)) => t1 == t2 && f1 == f2,
            (Instr::Closure(b1), Instr::Closure(b2)) => b1 == b2,
            (Instr::Call, Instr::Call) => true,
            (Instr::Emit(a), Instr::Emit(b)) => a == b,
            (Instr::Recv(a), Instr::Recv(b)) => a == b,
            (Instr::Loop(b1), Instr::Loop(b2)) => b1 == b2,
            (Instr::Load, Instr::Load) => true,
            (Instr::Store, Instr::Store) => true,
            (Instr::Eq, Instr::Eq) => true,
            (Instr::Band, Instr::Band) => true,
            (Instr::Bor, Instr::Bor) => true,
            (Instr::Shr, Instr::Shr) => true,
            (Instr::Div, Instr::Div) => true,
            (Instr::Mod, Instr::Mod) => true,
            (Instr::ArenaLoad, Instr::ArenaLoad) => true,
            (Instr::ArenaStore, Instr::ArenaStore) => true,
            (Instr::ArenaLoad8, Instr::ArenaLoad8) => true,
            (Instr::ArenaStore8, Instr::ArenaStore8) => true,
            (Instr::ArenaDot, Instr::ArenaDot) => true,
            (Instr::WhileBounded(b1), Instr::WhileBounded(b2)) => b1 == b2,
            (Instr::FAdd, Instr::FAdd) => true,
            (Instr::FSub, Instr::FSub) => true,
            (Instr::FMul, Instr::FMul) => true,
            (Instr::FDiv, Instr::FDiv) => true,
            (Instr::FSqrt, Instr::FSqrt) => true,
            (Instr::FLt, Instr::FLt) => true,
            (Instr::FFromI, Instr::FFromI) => true,
            (Instr::FToI, Instr::FToI) => true,
            (Instr::ArenaLoad32, Instr::ArenaLoad32) => true,
            (Instr::ArenaStore32, Instr::ArenaStore32) => true,
            (Instr::WeightLoad32, Instr::WeightLoad32) => true,
            (Instr::InLoad32, Instr::InLoad32) => true,
            (Instr::OutStore32, Instr::OutStore32) => true,
            (Instr::F32DotW, Instr::F32DotW) => true,
            (Instr::F32DotA, Instr::F32DotA) => true,
            (Instr::I8DotW, Instr::I8DotW) => true,
            (Instr::I8DotA, Instr::I8DotA) => true,
            _ => false,
        }
    }
}

impl Eq for Instr {}

pub fn compile(expr: &Expr) -> Vec<Instr> {
    match expr {
        Expr::Var(i) => vec![Instr::Access(*i as usize)],
        Expr::Lit(n) => vec![Instr::Lit(*n)],
        Expr::Add(e1, e2) => {
            let mut out = compile(e1);
            out.extend(compile(e2));
            out.push(Instr::Add);
            out
        }
        Expr::Sub(e1, e2) => {
            let mut out = compile(e1);
            out.extend(compile(e2));
            out.push(Instr::Sub);
            out
        }
        Expr::Mul(e1, e2) => {
            let mut out = compile(e1);
            out.extend(compile(e2));
            out.push(Instr::Mul);
            out
        }
        Expr::Ifz(c, t, f) => {
            let mut out = compile(c);
            out.push(Instr::Branch(compile(t), compile(f)));
            out
        }
        Expr::Lam(_, _, body) => vec![Instr::Closure(compile(body))],
        Expr::App(f, a) => {
            let mut out = compile(f);
            out.extend(compile(a));
            out.push(Instr::Call);
            out
        }
        Expr::Emit(ch, e) => {
            let mut out = compile(e);
            out.push(Instr::Emit(*ch));
            out
        }
        Expr::Recv(ch) => vec![Instr::Recv(*ch)],
        Expr::Loop(n, init, body) => {
            let mut out = compile(n);
            out.extend(compile(init));
            out.push(Instr::Loop(compile(body)));
            out
        }
        Expr::Load(idx) => {
            let mut out = compile(idx);
            out.push(Instr::Load);
            out
        }
        Expr::Store(idx, val) => {
            let mut out = compile(idx);
            out.extend(compile(val));
            out.push(Instr::Store);
            out
        }
        Expr::Eq(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::Eq);
            out
        }
        Expr::Band(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::Band);
            out
        }
        Expr::Bor(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::Bor);
            out
        }
        Expr::Shr(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::Shr);
            out
        }
        Expr::Div(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::Div);
            out
        }
        Expr::Mod(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::Mod);
            out
        }
        Expr::ArenaLoad(idx) => {
            let mut out = compile(idx);
            out.push(Instr::ArenaLoad);
            out
        }
        Expr::ArenaStore(i, v) => {
            let mut out = compile(i);
            out.extend(compile(v));
            out.push(Instr::ArenaStore);
            out
        }
        Expr::ArenaLoad8(idx) => {
            let mut out = compile(idx);
            out.push(Instr::ArenaLoad8);
            out
        }
        Expr::ArenaStore8(i, v) => {
            let mut out = compile(i);
            out.extend(compile(v));
            out.push(Instr::ArenaStore8);
            out
        }
        Expr::ArenaDot(n, wb, xb) => {
            let mut out = compile(n);
            out.extend(compile(wb));
            out.extend(compile(xb));
            out.push(Instr::ArenaDot);
            out
        }
        Expr::WhileBounded(n, init, body) => {
            let mut out = compile(n);
            out.extend(compile(init));
            out.push(Instr::WhileBounded(compile(body)));
            out
        }
        Expr::FAdd(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::FAdd);
            out
        }
        Expr::FSub(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::FSub);
            out
        }
        Expr::FMul(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::FMul);
            out
        }
        Expr::FDiv(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::FDiv);
            out
        }
        Expr::FSqrt(a) => {
            let mut out = compile(a);
            out.push(Instr::FSqrt);
            out
        }
        Expr::FLt(a, b) => {
            let mut out = compile(a);
            out.extend(compile(b));
            out.push(Instr::FLt);
            out
        }
        Expr::FFromI(a) => {
            let mut out = compile(a);
            out.push(Instr::FFromI);
            out
        }
        Expr::FToI(a) => {
            let mut out = compile(a);
            out.push(Instr::FToI);
            out
        }
        Expr::ArenaLoad32(i) => {
            let mut out = compile(i);
            out.push(Instr::ArenaLoad32);
            out
        }
        Expr::ArenaStore32(i, v) => {
            let mut out = compile(i);
            out.extend(compile(v));
            out.push(Instr::ArenaStore32);
            out
        }
        Expr::WeightLoad32(i) => {
            let mut out = compile(i);
            out.push(Instr::WeightLoad32);
            out
        }
        Expr::InLoad32(i) => {
            let mut out = compile(i);
            out.push(Instr::InLoad32);
            out
        }
        Expr::OutStore32(i, v) => {
            let mut out = compile(i);
            out.extend(compile(v));
            out.push(Instr::OutStore32);
            out
        }
        Expr::F32DotW(n, wi, ai) => {
            let mut out = compile(n);
            out.extend(compile(wi));
            out.extend(compile(ai));
            out.push(Instr::F32DotW);
            out
        }
        Expr::F32DotA(n, a1, a2) => {
            let mut out = compile(n);
            out.extend(compile(a1));
            out.extend(compile(a2));
            out.push(Instr::F32DotA);
            out
        }
        Expr::I8DotW(n, wi, ai) => {
            let mut out = compile(n);
            out.extend(compile(wi));
            out.extend(compile(ai));
            out.push(Instr::I8DotW);
            out
        }
        Expr::I8DotA(n, a1, a2) => {
            let mut out = compile(n);
            out.extend(compile(a1));
            out.extend(compile(a2));
            out.push(Instr::I8DotA);
            out
        }
    }
}

pub fn code_size(code: &[Instr]) -> usize {
    let mut count = 0;
    for instr in code {
        count += 1;
        match instr {
            Instr::Branch(t, f) => count += code_size(t) + code_size(f),
            Instr::Closure(b) | Instr::Loop(b) | Instr::WhileBounded(b) => count += code_size(b),
            _ => {}
        }
    }
    count
}

#[inline]
fn arena_read_f32_bits(arena: &[u64], idx: usize) -> u32 {
    let i = idx & ARENA_U32_MASK;
    let w = i >> 1;
    let sh = (i & 1) * 32;
    if w < arena.len() {
        ((arena[w] >> sh) & 0xFFFF_FFFF) as u32
    } else {
        0
    }
}

#[inline]
fn arena_write_f32_bits(arena: &mut [u64], idx: usize, val: u32) {
    let i = idx & ARENA_U32_MASK;
    let w = i >> 1;
    let sh = (i & 1) * 32;
    if w < arena.len() {
        arena[w] = (arena[w] & !(0xFFFF_FFFFu64 << sh)) | ((val as u64) << sh);
    }
}

fn vm_exec(
    oracle: &dyn Fn(u64) -> u64,
    fuel: &mut u64,
    fuel_exhausted: &mut bool,
    env: &[Val],
    code: &[Instr],
    stk: &mut Vec<Val>,
    mem: &mut [u64; 256],
    arena: &mut [u64],
    weights: &[u32],
    in_buf: &[u32],
    out_buf: &mut [u32],
    log: &mut Vec<Event>,
) -> Option<()> {
    if *fuel == 0 {
        *fuel_exhausted = true;
        return None;
    }
    let mut pc = 0;
    let mut active_code: Vec<Instr> = code.to_vec();

    while pc < active_code.len() {
        if *fuel == 0 {
            *fuel_exhausted = true;
            return None;
        }
        *fuel -= 1;
        match &active_code[pc] {
            Instr::Access(i) => {
                let idx = env.len().checked_sub(1 + *i)?;
                stk.push(env[idx].clone());
                pc += 1;
            }
            Instr::Lit(n) => {
                stk.push(Val::Nat(*n));
                pc += 1;
            }
            Instr::Add => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(n.wrapping_add(m)));
                pc += 1;
            }
            Instr::Sub => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(n.saturating_sub(m)));
                pc += 1;
            }
            Instr::Mul => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(n.wrapping_mul(m)));
                pc += 1;
            }
            Instr::Branch(t_code, f_code) => {
                let cond = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                let chosen = if cond == 0 { t_code.clone() } else { f_code.clone() };
                let rest = active_code[pc + 1..].to_vec();
                active_code = chosen;
                active_code.extend(rest);
                pc = 0;
            }
            Instr::Closure(body) => {
                stk.push(Val::Clos(env.to_vec(), body.clone()));
                pc += 1;
            }
            Instr::Call => {
                let arg = stk.pop()?;
                let (mut cenv, body) = match stk.pop()? {
                    Val::Clos(e, b) => (e, b),
                    _ => return None,
                };
                cenv.push(arg);
                let mut sub_stk = Vec::with_capacity(4);
                vm_exec(oracle, fuel, fuel_exhausted, &cenv, &body, &mut sub_stk, mem, arena, weights, in_buf, out_buf, log)?;
                if sub_stk.len() != 1 {
                    return None;
                }
                stk.push(sub_stk.pop()?);
                pc += 1;
            }
            Instr::Emit(ch) => {
                let n = match stk.last()? {
                    Val::Nat(n) => *n,
                    _ => return None,
                };
                log.push(Event::Emit {
                    channel: *ch,
                    payload: n,
                });
                pc += 1;
            }
            Instr::Recv(ch) => {
                let v = oracle(*ch);
                stk.push(Val::Nat(v));
                log.push(Event::Recv {
                    channel: *ch,
                    val: v,
                });
                pc += 1;
            }
            Instr::Loop(body) => {
                let mut acc = match stk.pop()? {
                    Val::Nat(a) => a,
                    _ => return None,
                };
                let count = match stk.pop()? {
                    Val::Nat(k) => k,
                    _ => return None,
                };
                let mut sub_env = env.to_vec();
                sub_env.push(Val::Nat(acc));
                let mut sub_stk = Vec::with_capacity(4);
                for _ in 0..count {
                    if *fuel == 0 {
                        *fuel_exhausted = true;
                        return None;
                    }
                    *fuel -= 1;
                    *sub_env.last_mut()? = Val::Nat(acc);
                    sub_stk.clear();
                    vm_exec(oracle, fuel, fuel_exhausted, &sub_env, body, &mut sub_stk, mem, arena, weights, in_buf, out_buf, log)?;
                    acc = match sub_stk.as_slice() {
                        [Val::Nat(next_acc)] => *next_acc,
                        _ => return None,
                    };
                }
                stk.push(Val::Nat(acc));
                pc += 1;
            }
            Instr::Load => {
                let idx = match stk.pop()? {
                    Val::Nat(i) => (i as usize) & 255,
                    _ => return None,
                };
                stk.push(Val::Nat(mem[idx]));
                pc += 1;
            }
            Instr::Store => {
                let val = match stk.pop()? {
                    Val::Nat(v) => v,
                    _ => return None,
                };
                let idx = match stk.pop()? {
                    Val::Nat(i) => (i as usize) & 255,
                    _ => return None,
                };
                mem[idx] = val;
                stk.push(Val::Nat(val));
                pc += 1;
            }
            Instr::Eq => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(if n == m { 1 } else { 0 }));
                pc += 1;
            }
            Instr::Band => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(n & m));
                pc += 1;
            }
            Instr::Bor => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(n | m));
                pc += 1;
            }
            Instr::Shr => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(if m >= 64 { 0 } else { n >> m }));
                pc += 1;
            }
            Instr::Div => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(if m == 0 { 0 } else { n / m }));
                pc += 1;
            }
            Instr::Mod => {
                let m = match stk.pop()? {
                    Val::Nat(m) => m,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(n) => n,
                    _ => return None,
                };
                stk.push(Val::Nat(if m == 0 { 0 } else { n % m }));
                pc += 1;
            }
            Instr::ArenaLoad => {
                let idx = match stk.pop()? {
                    Val::Nat(i) => (i as usize) & ARENA_MASK,
                    _ => return None,
                };
                let v = if idx < arena.len() { arena[idx] } else { 0 };
                stk.push(Val::Nat(v));
                pc += 1;
            }
            Instr::ArenaStore => {
                let val = match stk.pop()? {
                    Val::Nat(v) => v,
                    _ => return None,
                };
                let idx = match stk.pop()? {
                    Val::Nat(i) => (i as usize) & ARENA_MASK,
                    _ => return None,
                };
                if idx < arena.len() {
                    arena[idx] = val;
                }
                stk.push(Val::Nat(val));
                pc += 1;
            }
            Instr::ArenaLoad8 => {
                let bidx = match stk.pop()? {
                    Val::Nat(i) => (i as usize) & ARENA_BYTE_MASK,
                    _ => return None,
                };
                let widx = bidx >> 3;
                let sh = (bidx & 7) * 8;
                let v = if widx < arena.len() { (arena[widx] >> sh) & 0xFF } else { 0 };
                stk.push(Val::Nat(v));
                pc += 1;
            }
            Instr::ArenaStore8 => {
                let val = match stk.pop()? {
                    Val::Nat(v) => v & 0xFF,
                    _ => return None,
                };
                let bidx = match stk.pop()? {
                    Val::Nat(i) => (i as usize) & ARENA_BYTE_MASK,
                    _ => return None,
                };
                let widx = bidx >> 3;
                let sh = (bidx & 7) * 8;
                if widx < arena.len() {
                    arena[widx] = (arena[widx] & !(0xFFu64 << sh)) | (val << sh);
                }
                stk.push(Val::Nat(val));
                pc += 1;
            }
            Instr::ArenaDot => {
                let xb = match stk.pop()? {
                    Val::Nat(x) => x as usize,
                    _ => return None,
                };
                let wb = match stk.pop()? {
                    Val::Nat(w) => w as usize,
                    _ => return None,
                };
                let n = match stk.pop()? {
                    Val::Nat(k) => k as usize,
                    _ => return None,
                };
                let cost = n.max(1) as u64;
                *fuel = match fuel.checked_sub(cost) {
                    Some(remaining) => remaining,
                    None => {
                        *fuel_exhausted = true;
                        return None;
                    }
                };
                let mut acc = 0u64;
                for i in 0..n {
                    let wv = arena.get((wb.wrapping_add(i)) & ARENA_MASK).copied().unwrap_or(0);
                    let xv = arena.get((xb.wrapping_add(i)) & ARENA_MASK).copied().unwrap_or(0);
                    acc = acc.wrapping_add(wv.wrapping_mul(xv));
                }
                stk.push(Val::Nat(acc));
                pc += 1;
            }
            Instr::WhileBounded(body) => {
                let mut acc = match stk.pop()? {
                    Val::Nat(a) => a,
                    _ => return None,
                };
                let count = match stk.pop()? {
                    Val::Nat(k) => k,
                    _ => return None,
                };
                let mut sub_env = env.to_vec();
                sub_env.push(Val::Nat(acc));
                let mut sub_stk = Vec::with_capacity(4);
                for _ in 0..count {
                    if (acc >> 63) == 0 {
                        break;
                    }
                    if *fuel == 0 {
                        *fuel_exhausted = true;
                        return None;
                    }
                    *fuel -= 1;
                    *sub_env.last_mut()? = Val::Nat(acc);
                    sub_stk.clear();
                    vm_exec(oracle, fuel, fuel_exhausted, &sub_env, body, &mut sub_stk, mem, arena, weights, in_buf, out_buf, log)?;
                    acc = match sub_stk.as_slice() {
                        [Val::Nat(next_acc)] => *next_acc,
                        _ => return None,
                    };
                }
                stk.push(Val::Nat(acc));
                pc += 1;
            }
            Instr::FAdd => {
                let b = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                let a = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                stk.push(Val::Nat((a + b).to_bits() as u64));
                pc += 1;
            }
            Instr::FSub => {
                let b = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                let a = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                stk.push(Val::Nat((a - b).to_bits() as u64));
                pc += 1;
            }
            Instr::FMul => {
                let b = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                let a = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                stk.push(Val::Nat((a * b).to_bits() as u64));
                pc += 1;
            }
            Instr::FDiv => {
                let b = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                let a = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                stk.push(Val::Nat((a / b).to_bits() as u64));
                pc += 1;
            }
            Instr::FSqrt => {
                let a = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                stk.push(Val::Nat(a.sqrt().to_bits() as u64));
                pc += 1;
            }
            Instr::FLt => {
                let b = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                let a = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                stk.push(Val::Nat(if a < b { 1 } else { 0 }));
                pc += 1;
            }
            Instr::FFromI => {
                let a = match stk.pop()? { Val::Nat(v) => v, _ => return None };
                stk.push(Val::Nat((a as f32).to_bits() as u64));
                pc += 1;
            }
            Instr::FToI => {
                let f = match stk.pop()? { Val::Nat(v) => f32::from_bits(v as u32), _ => return None };
                let out = if f.is_nan() || f <= 0.0 {
                    0u64
                } else if f >= (u64::MAX as f32) {
                    u64::MAX
                } else {
                    f as u64
                };
                stk.push(Val::Nat(out));
                pc += 1;
            }
            Instr::ArenaLoad32 => {
                let idx = match stk.pop()? { Val::Nat(i) => i as usize, _ => return None };
                stk.push(Val::Nat(arena_read_f32_bits(arena, idx) as u64));
                pc += 1;
            }
            Instr::ArenaStore32 => {
                let val = match stk.pop()? { Val::Nat(v) => v as u32, _ => return None };
                let idx = match stk.pop()? { Val::Nat(i) => i as usize, _ => return None };
                arena_write_f32_bits(arena, idx, val);
                stk.push(Val::Nat(val as u64));
                pc += 1;
            }
            Instr::WeightLoad32 => {
                let idx = match stk.pop()? { Val::Nat(i) => i as usize, _ => return None };
                let bits = weights.get(idx).copied().unwrap_or(0);
                stk.push(Val::Nat(bits as u64));
                pc += 1;
            }
            Instr::InLoad32 => {
                let idx = match stk.pop()? { Val::Nat(i) => i as usize, _ => return None };
                let bits = in_buf.get(idx).copied().unwrap_or(0);
                stk.push(Val::Nat(bits as u64));
                pc += 1;
            }
            Instr::OutStore32 => {
                let val = match stk.pop()? { Val::Nat(v) => v as u32, _ => return None };
                let idx = match stk.pop()? { Val::Nat(i) => i as usize, _ => return None };
                if let Some(slot) = out_buf.get_mut(idx) {
                    *slot = val;
                }
                stk.push(Val::Nat(val as u64));
                pc += 1;
            }
            Instr::F32DotW => {
                let ai = match stk.pop()? { Val::Nat(x) => x as usize, _ => return None };
                let wi = match stk.pop()? { Val::Nat(w) => w as usize, _ => return None };
                let n = match stk.pop()? { Val::Nat(k) => k as usize, _ => return None };
                let cost = n.max(1) as u64;
                *fuel = match fuel.checked_sub(cost) {
                    Some(rem) => rem,
                    None => {
                        *fuel = 0;
                        *fuel_exhausted = true;
                        return None;
                    }
                };
                // 4-lane FMA accumulator + pairwise reduction + scalar FMA tail (0-ULP match to ARM64 NEON FMLA)
                let mut acc = [0.0f32; 4];
                let chunks = n / 4;
                for c in 0..chunks {
                    let base = c * 4;
                    for lane in 0..4 {
                        let wv = f32::from_bits(weights.get(wi + base + lane).copied().unwrap_or(0));
                        let av = f32::from_bits(arena_read_f32_bits(arena, ai + base + lane));
                        acc[lane] = wv.mul_add(av, acc[lane]);
                    }
                }
                let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                for k in (chunks * 4)..n {
                    let wv = f32::from_bits(weights.get(wi + k).copied().unwrap_or(0));
                    let av = f32::from_bits(arena_read_f32_bits(arena, ai + k));
                    sum = wv.mul_add(av, sum);
                }
                stk.push(Val::Nat(sum.to_bits() as u64));
                pc += 1;
            }
            Instr::F32DotA => {
                let a2 = match stk.pop()? { Val::Nat(x) => x as usize, _ => return None };
                let a1 = match stk.pop()? { Val::Nat(w) => w as usize, _ => return None };
                let n = match stk.pop()? { Val::Nat(k) => k as usize, _ => return None };
                let cost = n.max(1) as u64;
                *fuel = match fuel.checked_sub(cost) {
                    Some(rem) => rem,
                    None => {
                        *fuel = 0;
                        *fuel_exhausted = true;
                        return None;
                    }
                };
                let mut acc = [0.0f32; 4];
                let chunks = n / 4;
                for c in 0..chunks {
                    let base = c * 4;
                    for lane in 0..4 {
                        let v1 = f32::from_bits(arena_read_f32_bits(arena, a1 + base + lane));
                        let v2 = f32::from_bits(arena_read_f32_bits(arena, a2 + base + lane));
                        acc[lane] = v1.mul_add(v2, acc[lane]);
                    }
                }
                let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                for k in (chunks * 4)..n {
                    let v1 = f32::from_bits(arena_read_f32_bits(arena, a1 + k));
                    let v2 = f32::from_bits(arena_read_f32_bits(arena, a2 + k));
                    sum = v1.mul_add(v2, sum);
                }
                stk.push(Val::Nat(sum.to_bits() as u64));
                pc += 1;
            }
            Instr::I8DotW => {
                let ai = match stk.pop()? { Val::Nat(x) => x as usize, _ => return None };
                let wi = match stk.pop()? { Val::Nat(w) => w as usize, _ => return None };
                let n = match stk.pop()? { Val::Nat(k) => k as usize, _ => return None };
                let cost = n.max(1) as u64;
                *fuel = match fuel.checked_sub(cost) {
                    Some(rem) => rem,
                    None => {
                        *fuel = 0;
                        *fuel_exhausted = true;
                        return None;
                    }
                };
                let mut acc = 0i32;
                let wbytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(weights.as_ptr() as *const u8, weights.len() * 4)
                };
                for k in 0..n {
                    let wv = wbytes.get(wi + k).copied().unwrap_or(0) as i8 as i32;
                    let bidx = (ai + k) & 0x7F_FFFF;
                    let widx = (bidx >> 3) & (ARENA_LEN - 1);
                    let ab = ((arena[widx] >> ((bidx & 7) * 8)) & 0xFF) as u8 as i8 as i32;
                    acc = acc.wrapping_add(wv.wrapping_mul(ab));
                }
                stk.push(Val::Nat(acc as i64 as u64));
                pc += 1;
            }
            Instr::I8DotA => {
                let a2 = match stk.pop()? { Val::Nat(x) => x as usize, _ => return None };
                let a1 = match stk.pop()? { Val::Nat(w) => w as usize, _ => return None };
                let n = match stk.pop()? { Val::Nat(k) => k as usize, _ => return None };
                let cost = n.max(1) as u64;
                *fuel = match fuel.checked_sub(cost) {
                    Some(rem) => rem,
                    None => {
                        *fuel = 0;
                        *fuel_exhausted = true;
                        return None;
                    }
                };
                let mut acc = 0i32;
                for k in 0..n {
                    let bi1 = (a1 + k) & 0x7F_FFFF;
                    let wi1 = (bi1 >> 3) & (ARENA_LEN - 1);
                    let v1 = ((arena[wi1] >> ((bi1 & 7) * 8)) & 0xFF) as u8 as i8 as i32;
                    let bi2 = (a2 + k) & 0x7F_FFFF;
                    let wi2 = (bi2 >> 3) & (ARENA_LEN - 1);
                    let v2 = ((arena[wi2] >> ((bi2 & 7) * 8)) & 0xFF) as u8 as i8 as i32;
                    acc = acc.wrapping_add(v1.wrapping_mul(v2));
                }
                stk.push(Val::Nat(acc as i64 as u64));
                pc += 1;
            }
        }
    }
    Some(())
}

pub fn run_with_mem_arena(
    fuel: usize,
    code: &[Instr],
    oracle: &dyn Fn(u64) -> u64,
    mem: &mut [u64; 256],
    arena: &mut [u64],
) -> Option<(Val, Vec<Event>)> {
    run_with_mem_arena_checked(fuel, code, oracle, mem, arena).ok()
}

pub fn run_with_mem_arena_checked(
    fuel: usize,
    code: &[Instr],
    oracle: &dyn Fn(u64) -> u64,
    mem: &mut [u64; 256],
    arena: &mut [u64],
) -> Result<(Val, Vec<Event>), VmError> {
    run_with_dsp(fuel, code, oracle, mem, arena, &[], &[], &mut [])
}

pub fn run_with_dsp(
    fuel: usize,
    code: &[Instr],
    oracle: &dyn Fn(u64) -> u64,
    mem: &mut [u64; 256],
    arena: &mut [u64],
    weights: &[u32],
    in_buf: &[u32],
    out_buf: &mut [u32],
) -> Result<(Val, Vec<Event>), VmError> {
    let mut stk = Vec::with_capacity(8);
    let mut log = Vec::new();
    let mut fuel = fuel as u64;
    let mut fuel_exhausted = false;
    if vm_exec(
        oracle,
        &mut fuel,
        &mut fuel_exhausted,
        &[],
        code,
        &mut stk,
        mem,
        arena,
        weights,
        in_buf,
        out_buf,
        &mut log,
    )
    .is_none()
    {
        return Err(if fuel_exhausted {
            VmError::FuelExhausted
        } else {
            VmError::InvalidProgram
        });
    }
    if stk.len() == 1 {
        Ok((stk.pop().ok_or(VmError::InvalidProgram)?, log))
    } else {
        Err(VmError::InvalidProgram)
    }
}

#[allow(dead_code)]
pub fn run_with_mem(
    fuel: usize,
    code: &[Instr],
    oracle: &dyn Fn(u64) -> u64,
    mem: &mut [u64; 256],
) -> Option<(Val, Vec<Event>)> {
    let mut arena = vec![0u64; ARENA_LEN];
    run_with_mem_arena(fuel, code, oracle, mem, &mut arena)
}

pub fn run(fuel: usize, code: &[Instr], oracle: &dyn Fn(u64) -> u64) -> Option<(Val, Vec<Event>, u64)> {
    let mut mem = [0u64; 256];
    let mut arena = vec![0u64; ARENA_LEN];
    let (v, log) = run_with_mem_arena(fuel, code, oracle, &mut mem, &mut arena)?;
    Some((v, log, mem[0]))
}

#[cfg(test)]
mod tests {
    use super::{run_with_mem_arena_checked, Instr, VmError, ARENA_LEN};

    fn run_checked(fuel: usize, code: &[Instr], arena: &mut [u64]) -> Result<(), VmError> {
        let oracle = |_| 0;
        let mut mem = [0; 256];
        run_with_mem_arena_checked(fuel, code, &oracle, &mut mem, arena).map(|_| ())
    }

    #[test]
    #[allow(non_snake_case)]
    fn fuelExhaustNestedLoop() {
        let inner = vec![
            Instr::Lit(101),
            Instr::Lit(0),
            Instr::Loop(vec![Instr::Access(0)]),
        ];
        let code = vec![Instr::Lit(1000), Instr::Lit(0), Instr::Loop(inner)];
        assert_eq!(
            run_checked(10_000, &code, &mut vec![0; ARENA_LEN]),
            Err(VmError::FuelExhausted)
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn fuelExhaustArenaDot() {
        let code = vec![
            Instr::Lit(1000),
            Instr::Lit(0),
            Instr::Lit(0),
            Instr::ArenaDot,
        ];
        assert_eq!(
            run_checked(100, &code, &mut vec![0; ARENA_LEN]),
            Err(VmError::FuelExhausted)
        );
    }
}
