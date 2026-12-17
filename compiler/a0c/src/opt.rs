use crate::ast::Expr;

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
    match expr {
        Expr::Var(i) => Expr::Var(*i),
        Expr::Lit(n) => Expr::Lit(*n),
        Expr::Add(e1, e2) => match (optimize(e1), optimize(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a.wrapping_add(b)),
            (o1, o2) => Expr::Add(Box::new(o1), Box::new(o2)),
        },
        Expr::Sub(e1, e2) => match (optimize(e1), optimize(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a.saturating_sub(b)),
            (o1, o2) => Expr::Sub(Box::new(o1), Box::new(o2)),
        },
        Expr::Mul(e1, e2) => match (optimize(e1), optimize(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a.wrapping_mul(b)),
            (o1, o2) => Expr::Mul(Box::new(o1), Box::new(o2)),
        },
        Expr::Eq(e1, e2) => match (optimize(e1), optimize(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(if a == b { 1 } else { 0 }),
            (o1, o2) => Expr::Eq(Box::new(o1), Box::new(o2)),
        },
        Expr::Band(e1, e2) => match (optimize(e1), optimize(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a & b),
            (o1, o2) => Expr::Band(Box::new(o1), Box::new(o2)),
        },
        Expr::Bor(e1, e2) => match (optimize(e1), optimize(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(a | b),
            (o1, o2) => Expr::Bor(Box::new(o1), Box::new(o2)),
        },
        Expr::Shr(e1, e2) => match (optimize(e1), optimize(e2)) {
            (Expr::Lit(a), Expr::Lit(b)) => Expr::Lit(if b >= 64 { 0 } else { a >> b }),
            (o1, o2) => Expr::Shr(Box::new(o1), Box::new(o2)),
        },
        Expr::Ifz(c, t, f) => match optimize(c) {
            Expr::Lit(0) => optimize(t),
            Expr::Lit(_) => optimize(f),
            oc => Expr::Ifz(Box::new(oc), Box::new(optimize(t)), Box::new(optimize(f))),
        },
        Expr::Lam(a, eff, body) => Expr::Lam(a.clone(), *eff, Box::new(optimize(body))),
        Expr::App(f, a) => {
            let of = optimize(f);
            let oa = optimize(a);
            match of {
                Expr::Lam(_, _, body) if oa.is_val() => {
                    let reduced = subst(0, &oa, &body);
                    optimize(&reduced)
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
                        optimize(&lifted)
                    } else {
                        unreachable!()
                    }
                }
                of => Expr::App(Box::new(of), Box::new(oa)),
            }
        }
        Expr::Emit(ch, e) => Expr::Emit(*ch, Box::new(optimize(e))),
        Expr::Recv(ch) => Expr::Recv(*ch),
        Expr::Loop(n, init, body) => Expr::Loop(
            Box::new(optimize(n)),
            Box::new(optimize(init)),
            Box::new(optimize(body)),
        ),
        Expr::Load(idx) => Expr::Load(Box::new(optimize(idx))),
        Expr::Store(idx, val) => {
            Expr::Store(Box::new(optimize(idx)), Box::new(optimize(val)))
        }
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(optimize(idx))),
        Expr::ArenaStore(idx, val) => {
            Expr::ArenaStore(Box::new(optimize(idx)), Box::new(optimize(val)))
        }
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(optimize(n)),
            Box::new(optimize(wb)),
            Box::new(optimize(xb)),
        ),
        Expr::WhileBounded(n, init, body) => Expr::WhileBounded(
            Box::new(optimize(n)),
            Box::new(optimize(init)),
            Box::new(optimize(body)),
        ),
    }
}
