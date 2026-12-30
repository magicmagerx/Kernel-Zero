use crate::ast::{Eff, Expr, Ty};

pub fn typecheck(gamma: &mut Vec<Ty>, expr: &Expr) -> Option<(Eff, Ty)> {
    match expr {
        Expr::Var(i) => {
            let idx = (*i as usize).checked_add(1)?;
            let pos = gamma.len().checked_sub(idx)?;
            Some((Eff::Pure, gamma[pos].clone()))
        }
        Expr::Lit(_) => Some((Eff::Pure, Ty::Nat)),
        Expr::Add(e1, e2)
        | Expr::Sub(e1, e2)
        | Expr::Mul(e1, e2)
        | Expr::Eq(e1, e2)
        | Expr::Band(e1, e2)
        | Expr::Bor(e1, e2)
        | Expr::Shr(e1, e2)
        | Expr::Div(e1, e2)
        | Expr::Mod(e1, e2)
        | Expr::FAdd(e1, e2)
        | Expr::FSub(e1, e2)
        | Expr::FMul(e1, e2)
        | Expr::FDiv(e1, e2)
        | Expr::FLt(e1, e2) => {
            let (eff1, t1) = typecheck(gamma, e1)?;
            let (eff2, t2) = typecheck(gamma, e2)?;
            if t1 == Ty::Nat && t2 == Ty::Nat {
                Some((eff1.join(eff2), Ty::Nat))
            } else {
                None
            }
        }
        Expr::Ifz(c, t, f) => {
            let (effc, tc) = typecheck(gamma, c)?;
            if tc != Ty::Nat {
                return None;
            }
            let (efft, tt) = typecheck(gamma, t)?;
            let (efff, tf) = typecheck(gamma, f)?;
            if tt == tf {
                Some((effc.join(efft.join(efff)), tt))
            } else {
                None
            }
        }
        Expr::Lam(a, eff, body) => {
            gamma.push(a.clone());
            let body_res = typecheck(gamma, body);
            gamma.pop();
            let (eff_b, b) = body_res?;
            if eff_b.le(*eff) {
                Some((Eff::Pure, Ty::Fn(Box::new(a.clone()), *eff, Box::new(b))))
            } else {
                None
            }
        }
        Expr::App(f, a) => {
            let (efff, tf) = typecheck(gamma, f)?;
            let (effa, ta) = typecheck(gamma, a)?;
            match tf {
                Ty::Fn(param_ty, eff_body, ret_ty) if *param_ty == ta => {
                    Some((efff.join(effa.join(eff_body)), *ret_ty))
                }
                _ => None,
            }
        }
        Expr::Emit(_, e) => {
            let (_, te) = typecheck(gamma, e)?;
            if te == Ty::Nat {
                Some((Eff::Agent, Ty::Nat))
            } else {
                None
            }
        }
        Expr::Recv(_) => Some((Eff::Agent, Ty::Nat)),
        Expr::Loop(n, init, body) => {
            let (effn, tn) = typecheck(gamma, n)?;
            if tn != Ty::Nat {
                return None;
            }
            let (effi, ti) = typecheck(gamma, init)?;
            if ti != Ty::Nat {
                return None;
            }
            gamma.push(Ty::Nat);
            let body_res = typecheck(gamma, body);
            gamma.pop();
            let (effb, tb) = body_res?;
            if tb == Ty::Nat {
                Some((effn.join(effi.join(effb)), Ty::Nat))
            } else {
                None
            }
        }
        Expr::Load(idx) => {
            let (eff, ti) = typecheck(gamma, idx)?;
            if ti == Ty::Nat {
                Some((eff.join(Eff::State), Ty::Nat))
            } else {
                None
            }
        }
        Expr::Store(idx, val) => {
            let (eff1, ti) = typecheck(gamma, idx)?;
            let (eff2, tv) = typecheck(gamma, val)?;
            if ti == Ty::Nat && tv == Ty::Nat {
                Some((eff1.join(eff2.join(Eff::State)), Ty::Nat))
            } else {
                None
            }
        }
        Expr::FSqrt(a) | Expr::FFromI(a) | Expr::FToI(a) => {
            let (eff, ta) = typecheck(gamma, a)?;
            if ta == Ty::Nat {
                Some((eff, Ty::Nat))
            } else {
                None
            }
        }
        Expr::ArenaLoad(idx)
        | Expr::ArenaLoad8(idx)
        | Expr::ArenaLoad32(idx)
        | Expr::WeightLoad32(idx)
        | Expr::InLoad32(idx) => {
            let (eff, ti) = typecheck(gamma, idx)?;
            if ti == Ty::Nat {
                Some((eff.join(Eff::State), Ty::Nat))
            } else {
                None
            }
        }
        Expr::ArenaStore(idx, val)
        | Expr::ArenaStore8(idx, val)
        | Expr::ArenaStore32(idx, val)
        | Expr::OutStore32(idx, val) => {
            let (eff1, ti) = typecheck(gamma, idx)?;
            let (eff2, tv) = typecheck(gamma, val)?;
            if ti == Ty::Nat && tv == Ty::Nat {
                Some((eff1.join(eff2.join(Eff::State)), Ty::Nat))
            } else {
                None
            }
        }
        Expr::ArenaDot(n, wb, xb)
        | Expr::F32DotW(n, wb, xb)
        | Expr::F32DotA(n, wb, xb)
        | Expr::I8DotW(n, wb, xb)
        | Expr::I8DotA(n, wb, xb) => {
            let (e1, t1) = typecheck(gamma, n)?;
            let (e2, t2) = typecheck(gamma, wb)?;
            let (e3, t3) = typecheck(gamma, xb)?;
            if t1 == Ty::Nat && t2 == Ty::Nat && t3 == Ty::Nat {
                Some((e1.join(e2.join(e3.join(Eff::State))), Ty::Nat))
            } else {
                None
            }
        }
        Expr::WhileBounded(n, init, body) => {
            let (effn, tn) = typecheck(gamma, n)?;
            if tn != Ty::Nat {
                return None;
            }
            let (effi, ti) = typecheck(gamma, init)?;
            if ti != Ty::Nat {
                return None;
            }
            gamma.push(Ty::Nat);
            let body_res = typecheck(gamma, body);
            gamma.pop();
            let (effb, tb) = body_res?;
            if tb == Ty::Nat {
                Some((effn.join(effi.join(effb)), Ty::Nat))
            } else {
                None
            }
        }
    }
}
