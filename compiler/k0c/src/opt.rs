use std::collections::HashMap;
use crate::ast::{Eff, Expr, Ty};

pub fn shift_up(d: u64, c: u64, expr: &Expr) -> Expr {
    match expr {
        Expr::Var(i) => {
            if *i >= c {
                Expr::Var(i + d)
            } else {
                Expr::Var(*i)
            }
        }
        Expr::Lit(n) => Expr::Lit(*n),
        Expr::Add(e1, e2) => Expr::Add(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Sub(e1, e2) => Expr::Sub(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Mul(e1, e2) => Expr::Mul(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Eq(e1, e2) => Expr::Eq(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Band(e1, e2) => Expr::Band(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Bor(e1, e2) => Expr::Bor(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Shr(e1, e2) => Expr::Shr(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Div(e1, e2) => Expr::Div(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Mod(e1, e2) => Expr::Mod(Box::new(shift_up(d, c, e1)), Box::new(shift_up(d, c, e2))),
        Expr::Ifz(cond, t, f) => Expr::Ifz(
            Box::new(shift_up(d, c, cond)),
            Box::new(shift_up(d, c, t)),
            Box::new(shift_up(d, c, f)),
        ),
        Expr::Lam(a, eff, body) => Expr::Lam(a.clone(), *eff, Box::new(shift_up(d, c + 1, body))),
        Expr::App(f, a) => Expr::App(Box::new(shift_up(d, c, f)), Box::new(shift_up(d, c, a))),
        Expr::Emit(ch, e) => Expr::Emit(*ch, Box::new(shift_up(d, c, e))),
        Expr::Recv(ch) => Expr::Recv(*ch),
        Expr::Loop(n, init, body) => Expr::Loop(
            Box::new(shift_up(d, c, n)),
            Box::new(shift_up(d, c, init)),
            Box::new(shift_up(d, c + 1, body)),
        ),
        Expr::Load(idx) => Expr::Load(Box::new(shift_up(d, c, idx))),
        Expr::Store(idx, val) => {
            Expr::Store(Box::new(shift_up(d, c, idx)), Box::new(shift_up(d, c, val)))
        }
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(shift_up(d, c, idx))),
        Expr::ArenaStore(idx, val) => {
            Expr::ArenaStore(Box::new(shift_up(d, c, idx)), Box::new(shift_up(d, c, val)))
        }
        Expr::ArenaLoad8(idx) => Expr::ArenaLoad8(Box::new(shift_up(d, c, idx))),
        Expr::ArenaStore8(idx, val) => {
            Expr::ArenaStore8(Box::new(shift_up(d, c, idx)), Box::new(shift_up(d, c, val)))
        }
        Expr::FAdd(a, b) => Expr::FAdd(Box::new(shift_up(d, c, a)), Box::new(shift_up(d, c, b))),
        Expr::FSub(a, b) => Expr::FSub(Box::new(shift_up(d, c, a)), Box::new(shift_up(d, c, b))),
        Expr::FMul(a, b) => Expr::FMul(Box::new(shift_up(d, c, a)), Box::new(shift_up(d, c, b))),
        Expr::FDiv(a, b) => Expr::FDiv(Box::new(shift_up(d, c, a)), Box::new(shift_up(d, c, b))),
        Expr::FSqrt(a) => Expr::FSqrt(Box::new(shift_up(d, c, a))),
        Expr::FLt(a, b) => Expr::FLt(Box::new(shift_up(d, c, a)), Box::new(shift_up(d, c, b))),
        Expr::FFromI(a) => Expr::FFromI(Box::new(shift_up(d, c, a))),
        Expr::FToI(a) => Expr::FToI(Box::new(shift_up(d, c, a))),
        Expr::ArenaLoad32(i) => Expr::ArenaLoad32(Box::new(shift_up(d, c, i))),
        Expr::ArenaStore32(i, v) => Expr::ArenaStore32(Box::new(shift_up(d, c, i)), Box::new(shift_up(d, c, v))),
        Expr::WeightLoad32(i) => Expr::WeightLoad32(Box::new(shift_up(d, c, i))),
        Expr::InLoad32(i) => Expr::InLoad32(Box::new(shift_up(d, c, i))),
        Expr::OutStore32(i, v) => Expr::OutStore32(Box::new(shift_up(d, c, i)), Box::new(shift_up(d, c, v))),
        Expr::F32DotW(n, wi, ai) => Expr::F32DotW(Box::new(shift_up(d, c, n)), Box::new(shift_up(d, c, wi)), Box::new(shift_up(d, c, ai))),
        Expr::F32DotA(n, a1, a2) => Expr::F32DotA(Box::new(shift_up(d, c, n)), Box::new(shift_up(d, c, a1)), Box::new(shift_up(d, c, a2))),
        Expr::I8DotW(n, wi, ai) => Expr::I8DotW(Box::new(shift_up(d, c, n)), Box::new(shift_up(d, c, wi)), Box::new(shift_up(d, c, ai))),
        Expr::I8DotA(n, a1, a2) => Expr::I8DotA(Box::new(shift_up(d, c, n)), Box::new(shift_up(d, c, a1)), Box::new(shift_up(d, c, a2))),
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(shift_up(d, c, n)),
            Box::new(shift_up(d, c, wb)),
            Box::new(shift_up(d, c, xb)),
        ),
        Expr::WhileBounded(n, init, body) => Expr::WhileBounded(
            Box::new(shift_up(d, c, n)),
            Box::new(shift_up(d, c, init)),
            Box::new(shift_up(d, c + 1, body)),
        ),
    }
}

pub fn subst(k: u64, s: &Expr, expr: &Expr) -> Expr {
    match expr {
        Expr::Var(i) => {
            if *i == k {
                s.clone()
            } else if *i > k {
                Expr::Var(i - 1)
            } else {
                Expr::Var(*i)
            }
        }
        Expr::Lit(n) => Expr::Lit(*n),
        Expr::Add(e1, e2) => Expr::Add(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Sub(e1, e2) => Expr::Sub(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Mul(e1, e2) => Expr::Mul(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Eq(e1, e2) => Expr::Eq(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Band(e1, e2) => Expr::Band(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Bor(e1, e2) => Expr::Bor(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Shr(e1, e2) => Expr::Shr(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Div(e1, e2) => Expr::Div(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Mod(e1, e2) => Expr::Mod(Box::new(subst(k, s, e1)), Box::new(subst(k, s, e2))),
        Expr::Ifz(cond, t, f) => Expr::Ifz(
            Box::new(subst(k, s, cond)),
            Box::new(subst(k, s, t)),
            Box::new(subst(k, s, f)),
        ),
        Expr::Lam(a, eff, body) => {
            let shifted = shift_up(1, 0, s);
            Expr::Lam(a.clone(), *eff, Box::new(subst(k + 1, &shifted, body)))
        }
        Expr::App(f, a) => Expr::App(Box::new(subst(k, s, f)), Box::new(subst(k, s, a))),
        Expr::Emit(ch, e) => Expr::Emit(*ch, Box::new(subst(k, s, e))),
        Expr::Recv(ch) => Expr::Recv(*ch),
        Expr::Loop(n, init, body) => {
            let shifted = shift_up(1, 0, s);
            Expr::Loop(
                Box::new(subst(k, s, n)),
                Box::new(subst(k, s, init)),
                Box::new(subst(k + 1, &shifted, body)),
            )
        }
        Expr::Load(idx) => Expr::Load(Box::new(subst(k, s, idx))),
        Expr::Store(idx, val) => {
            Expr::Store(Box::new(subst(k, s, idx)), Box::new(subst(k, s, val)))
        }
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(subst(k, s, idx))),
        Expr::ArenaStore(idx, val) => {
            Expr::ArenaStore(Box::new(subst(k, s, idx)), Box::new(subst(k, s, val)))
        }
        Expr::ArenaLoad8(idx) => Expr::ArenaLoad8(Box::new(subst(k, s, idx))),
        Expr::ArenaStore8(idx, val) => {
            Expr::ArenaStore8(Box::new(subst(k, s, idx)), Box::new(subst(k, s, val)))
        }
        Expr::FAdd(a, b) => Expr::FAdd(Box::new(subst(k, s, a)), Box::new(subst(k, s, b))),
        Expr::FSub(a, b) => Expr::FSub(Box::new(subst(k, s, a)), Box::new(subst(k, s, b))),
        Expr::FMul(a, b) => Expr::FMul(Box::new(subst(k, s, a)), Box::new(subst(k, s, b))),
        Expr::FDiv(a, b) => Expr::FDiv(Box::new(subst(k, s, a)), Box::new(subst(k, s, b))),
        Expr::FSqrt(a) => Expr::FSqrt(Box::new(subst(k, s, a))),
        Expr::FLt(a, b) => Expr::FLt(Box::new(subst(k, s, a)), Box::new(subst(k, s, b))),
        Expr::FFromI(a) => Expr::FFromI(Box::new(subst(k, s, a))),
        Expr::FToI(a) => Expr::FToI(Box::new(subst(k, s, a))),
        Expr::ArenaLoad32(i) => Expr::ArenaLoad32(Box::new(subst(k, s, i))),
        Expr::ArenaStore32(i, v) => Expr::ArenaStore32(Box::new(subst(k, s, i)), Box::new(subst(k, s, v))),
        Expr::WeightLoad32(i) => Expr::WeightLoad32(Box::new(subst(k, s, i))),
        Expr::InLoad32(i) => Expr::InLoad32(Box::new(subst(k, s, i))),
        Expr::OutStore32(i, v) => Expr::OutStore32(Box::new(subst(k, s, i)), Box::new(subst(k, s, v))),
        Expr::F32DotW(n, wi, ai) => Expr::F32DotW(Box::new(subst(k, s, n)), Box::new(subst(k, s, wi)), Box::new(subst(k, s, ai))),
        Expr::F32DotA(n, a1, a2) => Expr::F32DotA(Box::new(subst(k, s, n)), Box::new(subst(k, s, a1)), Box::new(subst(k, s, a2))),
        Expr::I8DotW(n, wi, ai) => Expr::I8DotW(Box::new(subst(k, s, n)), Box::new(subst(k, s, wi)), Box::new(subst(k, s, ai))),
        Expr::I8DotA(n, a1, a2) => Expr::I8DotA(Box::new(subst(k, s, n)), Box::new(subst(k, s, a1)), Box::new(subst(k, s, a2))),
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(subst(k, s, n)),
            Box::new(subst(k, s, wb)),
            Box::new(subst(k, s, xb)),
        ),
        Expr::WhileBounded(n, init, body) => {
            let shifted = shift_up(1, 0, s);
            Expr::WhileBounded(
                Box::new(subst(k, s, n)),
                Box::new(subst(k, s, init)),
                Box::new(subst(k + 1, &shifted, body)),
            )
        }
    }
}

/// Semantics-preserving beta-inlining of value arguments and pure constant folding.
pub fn optimize(expr: &Expr) -> Expr {
    let folded = optimize_core(expr);
    let licmed = licm_pass(&folded);
    cse_pass(&licmed)
}

fn is_pure_expr(e: &Expr) -> bool {
    match e {
        Expr::Var(_) | Expr::Lit(_) => true,
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Mod(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b) => is_pure_expr(a) && is_pure_expr(b),
        Expr::Ifz(c, t, f) => is_pure_expr(c) && is_pure_expr(t) && is_pure_expr(f),
        Expr::Lam(_, _, body) => is_pure_expr(body),
        _ => false,
    }
}

fn expr_cost(e: &Expr) -> usize {
    match e {
        Expr::Var(_) | Expr::Lit(_) => 0,
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b) => 1 + expr_cost(a) + expr_cost(b),
        Expr::Div(a, b) | Expr::Mod(a, b) => 3 + expr_cost(a) + expr_cost(b),
        Expr::Ifz(c, t, f) => 2 + expr_cost(c) + expr_cost(t) + expr_cost(f),
        _ => 1,
    }
}

fn ast_size(e: &Expr) -> usize {
    match e {
        Expr::Var(_) | Expr::Lit(_) | Expr::Recv(_) => 1,
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Mod(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b)
        | Expr::App(a, b)
        | Expr::Store(a, b)
        | Expr::ArenaStore(a, b)
        | Expr::ArenaStore8(a, b)
        | Expr::FAdd(a, b)
        | Expr::FSub(a, b)
        | Expr::FMul(a, b)
        | Expr::FDiv(a, b)
        | Expr::FLt(a, b)
        | Expr::ArenaStore32(a, b)
        | Expr::OutStore32(a, b) => 1 + ast_size(a) + ast_size(b),
        Expr::Ifz(a, b, c)
        | Expr::Loop(a, b, c)
        | Expr::WhileBounded(a, b, c)
        | Expr::ArenaDot(a, b, c)
        | Expr::F32DotW(a, b, c)
        | Expr::F32DotA(a, b, c)
        | Expr::I8DotW(a, b, c)
        | Expr::I8DotA(a, b, c) => 1 + ast_size(a) + ast_size(b) + ast_size(c),
        Expr::Lam(_, _, b)
        | Expr::Emit(_, b)
        | Expr::Load(b)
        | Expr::ArenaLoad(b)
        | Expr::ArenaLoad8(b)
        | Expr::FSqrt(b)
        | Expr::FFromI(b)
        | Expr::FToI(b)
        | Expr::ArenaLoad32(b)
        | Expr::WeightLoad32(b)
        | Expr::InLoad32(b) => {
            1 + ast_size(b)
        }
    }
}

fn optimize_core(expr: &Expr) -> Expr {
    match expr {
        Expr::Var(i) => Expr::Var(*i),
        Expr::Lit(n) => Expr::Lit(*n),
        Expr::Add(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a.wrapping_add(b)),
            (o1, Expr::Lit(0)) => o1,
            (Expr::Lit(0), o2) => o2,
            (o1, o2) => Expr::Add(Box::new(o1), Box::new(o2)),
        },
        Expr::Sub(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a.saturating_sub(b)),
            (o1, Expr::Lit(0)) => o1,
            (o1, o2) => Expr::Sub(Box::new(o1), Box::new(o2)),
        },
        Expr::Mul(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a.wrapping_mul(b)),
            (o1, Expr::Lit(1)) => o1,
            (Expr::Lit(1), o2) => o2,
            (o1, Expr::Lit(0)) if is_pure_expr(&o1) => Expr::Lit(0),
            (Expr::Lit(0), o2) if is_pure_expr(&o2) => Expr::Lit(0),
            (o1, o2) => Expr::Mul(Box::new(o1), Box::new(o2)),
        },
        Expr::Eq(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(if a == b { 1 } else { 0 }),
            (o1, o2) => Expr::Eq(Box::new(o1), Box::new(o2)),
        },
        Expr::Band(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a & b),
            (o1, Expr::Lit(0)) if is_pure_expr(&o1) => Expr::Lit(0),
            (Expr::Lit(0), o2) if is_pure_expr(&o2) => Expr::Lit(0),
            (Expr::Band(x, m1), Expr::Lit(m2)) if matches!(m1.as_ref(), Expr::Lit(_)) => {
                if let Expr::Lit(v1) = *m1 {
                    Expr::Band(x, Box::new(Expr::Lit(v1 & m2)))
                } else {
                    unreachable!()
                }
            }
            (Expr::Lit(m2), Expr::Band(x, m1)) if matches!(m1.as_ref(), Expr::Lit(_)) => {
                if let Expr::Lit(v1) = *m1 {
                    Expr::Band(x, Box::new(Expr::Lit(v1 & m2)))
                } else {
                    unreachable!()
                }
            }
            (o1, o2) => Expr::Band(Box::new(o1), Box::new(o2)),
        },
        Expr::Bor(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a | b),
            (o1, Expr::Lit(0)) => o1,
            (Expr::Lit(0), o2) => o2,
            (o1, o2) => Expr::Bor(Box::new(o1), Box::new(o2)),
        },
        Expr::Shr(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(if b >= 64 { 0 } else { a >> b }),
            (o1, Expr::Lit(0)) => o1,
            (o1, Expr::Lit(b)) if b >= 64 && is_pure_expr(&o1) => Expr::Lit(0),
            (Expr::Shr(x, s1), Expr::Lit(s2)) if matches!(s1.as_ref(), Expr::Lit(_)) => {
                if let Expr::Lit(v1) = *s1 {
                    let tot = v1.saturating_add(s2);
                    if tot >= 64 && is_pure_expr(&x) {
                        Expr::Lit(0)
                    } else {
                        Expr::Shr(x, Box::new(Expr::Lit(tot)))
                    }
                } else {
                    unreachable!()
                }
            }
            (o1, o2) => Expr::Shr(Box::new(o1), Box::new(o2)),
        },
        Expr::Div(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(if b == 0 { 0 } else { a / b }),
            (o1, Expr::Lit(1)) => o1,
            (o1, Expr::Lit(0)) if is_pure_expr(&o1) => Expr::Lit(0),
            (o1, o2) => Expr::Div(Box::new(o1), Box::new(o2)),
        },
        Expr::Mod(e1, e2) => match (optimize_core(e1), optimize_core(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(if b == 0 { 0 } else { a % b }),
            (o1, Expr::Lit(1)) if is_pure_expr(&o1) => Expr::Lit(0),
            (o1, Expr::Lit(0)) if is_pure_expr(&o1) => Expr::Lit(0),
            (o1, o2) => Expr::Mod(Box::new(o1), Box::new(o2)),
        },
        Expr::Ifz(c, t, f) => match optimize_core(c) {
            Expr::Lit(0) => optimize_core(t),
            Expr::Lit(_) => optimize_core(f),
            oc => Expr::Ifz(
                Box::new(oc),
                Box::new(optimize_core(t)),
                Box::new(optimize_core(f)),
            ),
        },
        Expr::Lam(a, eff, body) => Expr::Lam(a.clone(), *eff, Box::new(optimize_core(body))),
        Expr::App(f, a) => {
            let of = optimize_core(f);
            let oa = optimize_core(a);
            match of {
                Expr::Lam(_, _, body) if oa.is_val() => {
                    let reduced = subst(0, &oa, &body);
                    optimize_core(&reduced)
                }
                Expr::App(ref inner_f, ref arg1)
                    if matches!(inner_f.as_ref(), Expr::Lam(_, _, _)) =>
                {
                    if let Expr::Lam(ty1, eff1, inner_body) = inner_f.as_ref() {
                        let lifted = Expr::App(
                            Box::new(Expr::Lam(
                                ty1.clone(),
                                *eff1,
                                Box::new(Expr::App(
                                    inner_body.clone(),
                                    Box::new(shift_up(1, 0, &oa)),
                                )),
                            )),
                            arg1.clone(),
                        );
                        optimize_core(&lifted)
                    } else {
                        unreachable!()
                    }
                }
                of => Expr::App(Box::new(of), Box::new(oa)),
            }
        }
        Expr::Emit(ch, e) => Expr::Emit(*ch, Box::new(optimize_core(e))),
        Expr::Recv(ch) => Expr::Recv(*ch),
        Expr::Loop(n, init, body) => {
            let on = optimize_core(n);
            let oi = optimize_core(init);
            let ob = optimize_core(body);
            if let Some(step) = extract_scev_linear_step(&ob) {
                let step_out = shift_down_var0(&step);
                let prod = Expr::Mul(Box::new(on), Box::new(step_out));
                optimize_core(&Expr::Add(Box::new(oi), Box::new(prod)))
            } else {
                Expr::Loop(Box::new(on), Box::new(oi), Box::new(ob))
            }
        }
        Expr::Load(idx) => Expr::Load(Box::new(optimize_core(idx))),
        Expr::Store(idx, val) => {
            Expr::Store(Box::new(optimize_core(idx)), Box::new(optimize_core(val)))
        }
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(optimize_core(idx))),
        Expr::ArenaStore(idx, val) => {
            Expr::ArenaStore(Box::new(optimize_core(idx)), Box::new(optimize_core(val)))
        }
        Expr::ArenaLoad8(idx) => Expr::ArenaLoad8(Box::new(optimize_core(idx))),
        Expr::ArenaStore8(idx, val) => {
            Expr::ArenaStore8(Box::new(optimize_core(idx)), Box::new(optimize_core(val)))
        }
        Expr::FAdd(a, b) => Expr::FAdd(Box::new(optimize_core(a)), Box::new(optimize_core(b))),
        Expr::FSub(a, b) => Expr::FSub(Box::new(optimize_core(a)), Box::new(optimize_core(b))),
        Expr::FMul(a, b) => Expr::FMul(Box::new(optimize_core(a)), Box::new(optimize_core(b))),
        Expr::FDiv(a, b) => Expr::FDiv(Box::new(optimize_core(a)), Box::new(optimize_core(b))),
        Expr::FSqrt(a) => Expr::FSqrt(Box::new(optimize_core(a))),
        Expr::FLt(a, b) => Expr::FLt(Box::new(optimize_core(a)), Box::new(optimize_core(b))),
        Expr::FFromI(a) => Expr::FFromI(Box::new(optimize_core(a))),
        Expr::FToI(a) => Expr::FToI(Box::new(optimize_core(a))),
        Expr::ArenaLoad32(i) => Expr::ArenaLoad32(Box::new(optimize_core(i))),
        Expr::ArenaStore32(i, v) => Expr::ArenaStore32(Box::new(optimize_core(i)), Box::new(optimize_core(v))),
        Expr::WeightLoad32(i) => Expr::WeightLoad32(Box::new(optimize_core(i))),
        Expr::InLoad32(i) => Expr::InLoad32(Box::new(optimize_core(i))),
        Expr::OutStore32(i, v) => Expr::OutStore32(Box::new(optimize_core(i)), Box::new(optimize_core(v))),
        Expr::F32DotW(n, wi, ai) => Expr::F32DotW(Box::new(optimize_core(n)), Box::new(optimize_core(wi)), Box::new(optimize_core(ai))),
        Expr::F32DotA(n, a1, a2) => Expr::F32DotA(Box::new(optimize_core(n)), Box::new(optimize_core(a1)), Box::new(optimize_core(a2))),
        Expr::I8DotW(n, wi, ai) => Expr::I8DotW(Box::new(optimize_core(n)), Box::new(optimize_core(wi)), Box::new(optimize_core(ai))),
        Expr::I8DotA(n, a1, a2) => Expr::I8DotA(Box::new(optimize_core(n)), Box::new(optimize_core(a1)), Box::new(optimize_core(a2))),
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(optimize_core(n)),
            Box::new(optimize_core(wb)),
            Box::new(optimize_core(xb)),
        ),
        Expr::WhileBounded(n, init, body) => Expr::WhileBounded(
            Box::new(optimize_core(n)),
            Box::new(optimize_core(init)),
            Box::new(optimize_core(body)),
        ),
    }
}

fn is_pure_no_var0(e: &Expr, depth: u64) -> bool {
    match e {
        Expr::Var(i) => *i != depth,
        Expr::Lit(_) => true,
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Mod(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b) => is_pure_no_var0(a, depth) && is_pure_no_var0(b, depth),
        Expr::Ifz(c, t, f) => {
            is_pure_no_var0(c, depth) && is_pure_no_var0(t, depth) && is_pure_no_var0(f, depth)
        }
        Expr::Lam(_, _, body) => is_pure_no_var0(body, depth + 1),
        _ => false,
    }
}

fn extract_scev_linear_step(body: &Expr) -> Option<Expr> {
    match body {
        Expr::Add(a, b) => {
            if matches!(a.as_ref(), Expr::Var(0)) && is_pure_no_var0(b, 0) {
                Some(b.as_ref().clone())
            } else if matches!(b.as_ref(), Expr::Var(0)) && is_pure_no_var0(a, 0) {
                Some(a.as_ref().clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn shift_down_var0(e: &Expr) -> Expr {
    fn go(e: &Expr, cutoff: u64) -> Expr {
        match e {
            Expr::Var(i) => Expr::Var(if *i > cutoff { i - 1 } else { *i }),
            Expr::Lit(n) => Expr::Lit(*n),
            Expr::Add(a, b) => Expr::Add(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Sub(a, b) => Expr::Sub(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Mul(a, b) => Expr::Mul(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Div(a, b) => Expr::Div(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Mod(a, b) => Expr::Mod(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Eq(a, b) => Expr::Eq(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Band(a, b) => Expr::Band(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Bor(a, b) => Expr::Bor(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Shr(a, b) => Expr::Shr(Box::new(go(a, cutoff)), Box::new(go(b, cutoff))),
            Expr::Ifz(c, t, f) => {
                Expr::Ifz(Box::new(go(c, cutoff)), Box::new(go(t, cutoff)), Box::new(go(f, cutoff)))
            }
            Expr::Lam(ty, eff, body) => {
                Expr::Lam(ty.clone(), *eff, Box::new(go(body, cutoff + 1)))
            }
            other => other.clone(),
        }
    }
    go(e, 0)
}

fn replace_at_depth0(e: &Expr, target: &Expr, repl: &Expr) -> Expr {
    if e == target {
        return repl.clone();
    }
    match e {
        Expr::Var(i) => Expr::Var(*i),
        Expr::Lit(n) => Expr::Lit(*n),
        Expr::Add(a, b) => Expr::Add(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Sub(a, b) => Expr::Sub(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Mul(a, b) => Expr::Mul(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Div(a, b) => Expr::Div(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Mod(a, b) => Expr::Mod(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Eq(a, b) => Expr::Eq(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Band(a, b) => Expr::Band(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Bor(a, b) => Expr::Bor(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Shr(a, b) => Expr::Shr(
            Box::new(replace_at_depth0(a, target, repl)),
            Box::new(replace_at_depth0(b, target, repl)),
        ),
        Expr::Ifz(c, t, f) => Expr::Ifz(
            Box::new(replace_at_depth0(c, target, repl)),
            Box::new(replace_at_depth0(t, target, repl)),
            Box::new(replace_at_depth0(f, target, repl)),
        ),
        Expr::App(f, a) => Expr::App(
            Box::new(replace_at_depth0(f, target, repl)),
            Box::new(replace_at_depth0(a, target, repl)),
        ),
        Expr::Emit(ch, v) => Expr::Emit(*ch, Box::new(replace_at_depth0(v, target, repl))),
        Expr::Load(idx) => Expr::Load(Box::new(replace_at_depth0(idx, target, repl))),
        Expr::Store(idx, v) => Expr::Store(
            Box::new(replace_at_depth0(idx, target, repl)),
            Box::new(replace_at_depth0(v, target, repl)),
        ),
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(replace_at_depth0(idx, target, repl))),
        Expr::ArenaStore(idx, v) => Expr::ArenaStore(
            Box::new(replace_at_depth0(idx, target, repl)),
            Box::new(replace_at_depth0(v, target, repl)),
        ),
        Expr::ArenaLoad8(idx) => Expr::ArenaLoad8(Box::new(replace_at_depth0(idx, target, repl))),
        Expr::ArenaStore8(idx, v) => Expr::ArenaStore8(
            Box::new(replace_at_depth0(idx, target, repl)),
            Box::new(replace_at_depth0(v, target, repl)),
        ),
        Expr::FAdd(a, b) => Expr::FAdd(Box::new(replace_at_depth0(a, target, repl)), Box::new(replace_at_depth0(b, target, repl))),
        Expr::FSub(a, b) => Expr::FSub(Box::new(replace_at_depth0(a, target, repl)), Box::new(replace_at_depth0(b, target, repl))),
        Expr::FMul(a, b) => Expr::FMul(Box::new(replace_at_depth0(a, target, repl)), Box::new(replace_at_depth0(b, target, repl))),
        Expr::FDiv(a, b) => Expr::FDiv(Box::new(replace_at_depth0(a, target, repl)), Box::new(replace_at_depth0(b, target, repl))),
        Expr::FSqrt(a) => Expr::FSqrt(Box::new(replace_at_depth0(a, target, repl))),
        Expr::FLt(a, b) => Expr::FLt(Box::new(replace_at_depth0(a, target, repl)), Box::new(replace_at_depth0(b, target, repl))),
        Expr::FFromI(a) => Expr::FFromI(Box::new(replace_at_depth0(a, target, repl))),
        Expr::FToI(a) => Expr::FToI(Box::new(replace_at_depth0(a, target, repl))),
        Expr::ArenaLoad32(i) => Expr::ArenaLoad32(Box::new(replace_at_depth0(i, target, repl))),
        Expr::ArenaStore32(i, v) => Expr::ArenaStore32(Box::new(replace_at_depth0(i, target, repl)), Box::new(replace_at_depth0(v, target, repl))),
        Expr::WeightLoad32(i) => Expr::WeightLoad32(Box::new(replace_at_depth0(i, target, repl))),
        Expr::InLoad32(i) => Expr::InLoad32(Box::new(replace_at_depth0(i, target, repl))),
        Expr::OutStore32(i, v) => Expr::OutStore32(Box::new(replace_at_depth0(i, target, repl)), Box::new(replace_at_depth0(v, target, repl))),
        Expr::F32DotW(n, wi, ai) => Expr::F32DotW(Box::new(replace_at_depth0(n, target, repl)), Box::new(replace_at_depth0(wi, target, repl)), Box::new(replace_at_depth0(ai, target, repl))),
        Expr::F32DotA(n, a1, a2) => Expr::F32DotA(Box::new(replace_at_depth0(n, target, repl)), Box::new(replace_at_depth0(a1, target, repl)), Box::new(replace_at_depth0(a2, target, repl))),
        Expr::I8DotW(n, wi, ai) => Expr::I8DotW(Box::new(replace_at_depth0(n, target, repl)), Box::new(replace_at_depth0(wi, target, repl)), Box::new(replace_at_depth0(ai, target, repl))),
        Expr::I8DotA(n, a1, a2) => Expr::I8DotA(Box::new(replace_at_depth0(n, target, repl)), Box::new(replace_at_depth0(a1, target, repl)), Box::new(replace_at_depth0(a2, target, repl))),
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(replace_at_depth0(n, target, repl)),
            Box::new(replace_at_depth0(wb, target, repl)),
            Box::new(replace_at_depth0(xb, target, repl)),
        ),
        // Do not cross binder boundaries (`Lam`, `Loop`, `WhileBounded`).
        other => other.clone(),
    }
}

fn find_loop_invariant(e: &Expr, best: &mut Option<(usize, Expr)>) {
    if is_pure_no_var0(e, 0) {
        let c = expr_cost(e);
        if c >= 2 {
            let take = match best {
                Some((bc, _)) => c > *bc,
                None => true,
            };
            if take {
                *best = Some((c, e.clone()));
            }
            return;
        }
    }
    match e {
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Mod(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b)
        | Expr::App(a, b)
        | Expr::Store(a, b)
        | Expr::ArenaStore(a, b)
        | Expr::ArenaStore8(a, b) => {
            find_loop_invariant(a, best);
            find_loop_invariant(b, best);
        }
        Expr::Ifz(c, t, f) | Expr::ArenaDot(c, t, f) => {
            find_loop_invariant(c, best);
            find_loop_invariant(t, best);
            find_loop_invariant(f, best);
        }
        Expr::Emit(_, v) | Expr::Load(v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) => find_loop_invariant(v, best),
        _ => {}
    }
}

fn licm_pass(expr: &Expr) -> Expr {
    match expr {
        Expr::Add(a, b) => Expr::Add(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Sub(a, b) => Expr::Sub(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Mul(a, b) => Expr::Mul(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Div(a, b) => Expr::Div(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Mod(a, b) => Expr::Mod(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Eq(a, b) => Expr::Eq(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Band(a, b) => Expr::Band(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Bor(a, b) => Expr::Bor(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Shr(a, b) => Expr::Shr(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::Ifz(c, t, f) => Expr::Ifz(
            Box::new(licm_pass(c)),
            Box::new(licm_pass(t)),
            Box::new(licm_pass(f)),
        ),
        Expr::Lam(ty, eff, body) => Expr::Lam(ty.clone(), *eff, Box::new(licm_pass(body))),
        Expr::App(f, a) => Expr::App(Box::new(licm_pass(f)), Box::new(licm_pass(a))),
        Expr::Emit(ch, v) => Expr::Emit(*ch, Box::new(licm_pass(v))),
        Expr::Load(idx) => Expr::Load(Box::new(licm_pass(idx))),
        Expr::Store(idx, v) => Expr::Store(Box::new(licm_pass(idx)), Box::new(licm_pass(v))),
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(licm_pass(idx))),
        Expr::ArenaStore(idx, v) => {
            Expr::ArenaStore(Box::new(licm_pass(idx)), Box::new(licm_pass(v)))
        }
        Expr::ArenaLoad8(idx) => Expr::ArenaLoad8(Box::new(licm_pass(idx))),
        Expr::ArenaStore8(idx, v) => {
            Expr::ArenaStore8(Box::new(licm_pass(idx)), Box::new(licm_pass(v)))
        }
        Expr::FAdd(a, b) => Expr::FAdd(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::FSub(a, b) => Expr::FSub(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::FMul(a, b) => Expr::FMul(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::FDiv(a, b) => Expr::FDiv(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::FSqrt(a) => Expr::FSqrt(Box::new(licm_pass(a))),
        Expr::FLt(a, b) => Expr::FLt(Box::new(licm_pass(a)), Box::new(licm_pass(b))),
        Expr::FFromI(a) => Expr::FFromI(Box::new(licm_pass(a))),
        Expr::FToI(a) => Expr::FToI(Box::new(licm_pass(a))),
        Expr::ArenaLoad32(i) => Expr::ArenaLoad32(Box::new(licm_pass(i))),
        Expr::ArenaStore32(i, v) => Expr::ArenaStore32(Box::new(licm_pass(i)), Box::new(licm_pass(v))),
        Expr::WeightLoad32(i) => Expr::WeightLoad32(Box::new(licm_pass(i))),
        Expr::InLoad32(i) => Expr::InLoad32(Box::new(licm_pass(i))),
        Expr::OutStore32(i, v) => Expr::OutStore32(Box::new(licm_pass(i)), Box::new(licm_pass(v))),
        Expr::F32DotW(n, wi, ai) => Expr::F32DotW(Box::new(licm_pass(n)), Box::new(licm_pass(wi)), Box::new(licm_pass(ai))),
        Expr::F32DotA(n, a1, a2) => Expr::F32DotA(Box::new(licm_pass(n)), Box::new(licm_pass(a1)), Box::new(licm_pass(a2))),
        Expr::I8DotW(n, wi, ai) => Expr::I8DotW(Box::new(licm_pass(n)), Box::new(licm_pass(wi)), Box::new(licm_pass(ai))),
        Expr::I8DotA(n, a1, a2) => Expr::I8DotA(Box::new(licm_pass(n)), Box::new(licm_pass(a1)), Box::new(licm_pass(a2))),
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(licm_pass(n)),
            Box::new(licm_pass(wb)),
            Box::new(licm_pass(xb)),
        ),
        Expr::Loop(n, init, body) | Expr::WhileBounded(n, init, body) => {
            let is_while = matches!(expr, Expr::WhileBounded(_, _, _));
            let mut cur_n = licm_pass(n);
            let mut cur_init = licm_pass(init);
            let mut cur_body = licm_pass(body);
            let mut hoisted: Vec<Expr> = Vec::new();
            for _ in 0..3 {
                let mut best = None;
                find_loop_invariant(&cur_body, &mut best);
                let Some((_, target)) = best else { break };
                let inv_out = shift_down_var0(&target);
                let body_up = shift_up(1, 1, &cur_body);
                let target_up = shift_up(1, 1, &target);
                cur_body = replace_at_depth0(&body_up, &target_up, &Expr::Var(1));
                cur_n = shift_up(1, 0, &cur_n);
                cur_init = shift_up(1, 0, &cur_init);
                hoisted.push(inv_out);
            }
            let mut out = if is_while {
                Expr::WhileBounded(Box::new(cur_n), Box::new(cur_init), Box::new(cur_body))
            } else {
                Expr::Loop(Box::new(cur_n), Box::new(cur_init), Box::new(cur_body))
            };
            for inv in hoisted.into_iter().rev() {
                out = Expr::App(
                    Box::new(Expr::Lam(Ty::Nat, Eff::Pure, Box::new(out))),
                    Box::new(inv),
                );
            }
            out
        }
        other => other.clone(),
    }
}

fn collect_pure_counts(e: &Expr, counts: &mut HashMap<String, (usize, usize, Expr)>) {
    if is_pure_expr(e) {
        let c = expr_cost(e);
        if c >= 2 {
            let key = e.to_compact();
            let entry = counts.entry(key).or_insert_with(|| (0, c, e.clone()));
            entry.0 += 1;
        }
    }
    match e {
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Mod(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b)
        | Expr::App(a, b)
        | Expr::Store(a, b)
        | Expr::ArenaStore(a, b)
        | Expr::ArenaStore8(a, b) => {
            collect_pure_counts(a, counts);
            collect_pure_counts(b, counts);
        }
        Expr::Ifz(c, _, _) => {
            // Only count condition at this level; branches are CSE'd locally.
            collect_pure_counts(c, counts);
        }
        Expr::Emit(_, v) | Expr::Load(v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) => collect_pure_counts(v, counts),
        Expr::ArenaDot(a, b, c) => {
            collect_pure_counts(a, counts);
            collect_pure_counts(b, counts);
            collect_pure_counts(c, counts);
        }
        _ => {}
    }
}

fn cse_scope(mut e: Expr) -> Expr {
    if ast_size(&e) > 500 {
        return e;
    }
    for _ in 0..4 {
        let mut counts = HashMap::new();
        collect_pure_counts(&e, &mut counts);
        let best = counts
            .into_values()
            .filter(|(cnt, _, _)| *cnt >= 2)
            .max_by_key(|(cnt, cost, _)| (*cnt - 1) * *cost);
        let Some((_, _, target)) = best else { break };
        let e_up = shift_up(1, 0, &e);
        let t_up = shift_up(1, 0, &target);
        let body = replace_at_depth0(&e_up, &t_up, &Expr::Var(0));
        e = Expr::App(
            Box::new(Expr::Lam(Ty::Nat, Eff::Pure, Box::new(body))),
            Box::new(target),
        );
    }
    e
}

fn cse_pass(expr: &Expr) -> Expr {
    if ast_size(expr) > 600 {
        return expr.clone();
    }
    let mapped = match expr {
        Expr::Add(a, b) => Expr::Add(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Sub(a, b) => Expr::Sub(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Mul(a, b) => Expr::Mul(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Div(a, b) => Expr::Div(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Mod(a, b) => Expr::Mod(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Eq(a, b) => Expr::Eq(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Band(a, b) => Expr::Band(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Bor(a, b) => Expr::Bor(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Shr(a, b) => Expr::Shr(Box::new(cse_pass(a)), Box::new(cse_pass(b))),
        Expr::Ifz(c, t, f) => Expr::Ifz(
            Box::new(cse_pass(c)),
            Box::new(cse_pass(t)),
            Box::new(cse_pass(f)),
        ),
        Expr::Lam(ty, eff, body) => Expr::Lam(ty.clone(), *eff, Box::new(cse_pass(body))),
        Expr::App(f, a) => Expr::App(Box::new(cse_pass(f)), Box::new(cse_pass(a))),
        Expr::Emit(ch, v) => Expr::Emit(*ch, Box::new(cse_pass(v))),
        Expr::Load(idx) => Expr::Load(Box::new(cse_pass(idx))),
        Expr::Store(idx, v) => Expr::Store(Box::new(cse_pass(idx)), Box::new(cse_pass(v))),
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(cse_pass(idx))),
        Expr::ArenaStore(idx, v) => {
            Expr::ArenaStore(Box::new(cse_pass(idx)), Box::new(cse_pass(v)))
        }
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(cse_pass(n)),
            Box::new(cse_pass(wb)),
            Box::new(cse_pass(xb)),
        ),
        Expr::Loop(n, init, body) => Expr::Loop(
            Box::new(cse_pass(n)),
            Box::new(cse_pass(init)),
            Box::new(cse_pass(body)),
        ),
        Expr::WhileBounded(n, init, body) => Expr::WhileBounded(
            Box::new(cse_pass(n)),
            Box::new(cse_pass(init)),
            Box::new(cse_pass(body)),
        ),
        other => other.clone(),
    };
    cse_scope(mapped)
}
