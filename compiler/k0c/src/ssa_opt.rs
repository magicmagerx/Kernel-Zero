use std::collections::{HashMap, HashSet};

use crate::ssa::{
    BinOpKind, CmpKind, Operand, SsaFunc, SsaInst, Terminator, UnaryOpKind, VReg, Width,
};

#[derive(Hash, PartialEq, Eq)]
enum GvnKey {
    Const(u64),
    BinOp(BinOpKind, u32, i64),
    UnaryOp(UnaryOpKind, u32),
    DivMod(bool, u32, i64),
}

fn op_to_i64(op: Operand) -> i64 {
    match op {
        Operand::Reg(v) => v.0 as i64,
        Operand::Imm32(i) => -(i as i64) - 1,
    }
}

fn resolve_copy(v: VReg, copies: &[Option<VReg>]) -> VReg {
    let mut cur = v;
    for _ in 0..16 {
        if let Some(next) = copies[cur.0 as usize] {
            if next == cur {
                break;
            }
            cur = next;
        } else {
            break;
        }
    }
    cur
}

fn rewrite_op(op: &mut Operand, copies: &[Option<VReg>]) {
    if let Operand::Reg(ref mut v) = op {
        *v = resolve_copy(*v, copies);
    }
}

pub fn optimize_ssa(func: &mut SsaFunc) {
    gvn_and_copy_prop(func);
    dce_pass(func);
    narrow32_pass(func);
}

fn gvn_and_copy_prop(func: &mut SsaFunc) {
    let n = func.num_vregs as usize;
    let mut copies: Vec<Option<VReg>> = vec![None; n];
    let mut consts: Vec<Option<u64>> = vec![None; n];

    // Block-local GVN (100% sound without dominator tree, avoids extending constant live ranges)
    for bb in &mut func.blocks {
        let mut table: HashMap<GvnKey, VReg> = HashMap::new();
        for inst in &mut bb.insts {
            match inst {
                SsaInst::Const { dst, val, .. } => {
                    consts[dst.0 as usize] = Some(*val);
                    if let Some(&prev) = table.get(&GvnKey::Const(*val)) {
                        copies[dst.0 as usize] = Some(prev);
                    } else {
                        table.insert(GvnKey::Const(*val), *dst);
                    }
                }
                SsaInst::Copy { dst, src } => {
                    let r = resolve_copy(*src, &copies);
                    *src = r;
                    copies[dst.0 as usize] = Some(r);
                }
                SsaInst::BinOp {
                    dst,
                    op,
                    lhs,
                    rhs,
                    ..
                } => {
                    *lhs = resolve_copy(*lhs, &copies);
                    rewrite_op(rhs, &copies);
                    // Algebraic identities
                    let folded_copy = match (*op, *rhs) {
                        (BinOpKind::Add, Operand::Imm32(0))
                        | (BinOpKind::Sub, Operand::Imm32(0))
                        | (BinOpKind::Mul, Operand::Imm32(1))
                        | (BinOpKind::Bor, Operand::Imm32(0))
                        | (BinOpKind::Shr, Operand::Imm32(0)) => Some(*lhs),
                        (BinOpKind::Band, Operand::Reg(r)) | (BinOpKind::Bor, Operand::Reg(r))
                            if r == *lhs =>
                        {
                            Some(*lhs)
                        }
                        _ => None,
                    };
                    if let Some(src) = folded_copy {
                        copies[dst.0 as usize] = Some(src);
                        *inst = SsaInst::Copy { dst: *dst, src };
                        continue;
                    }
                    // Normalize commutative Reg, Reg operands for GVN
                    let key_lhs = lhs.0;
                    let key_rhs = op_to_i64(*rhs);
                    let key = if matches!(
                        op,
                        BinOpKind::Add | BinOpKind::Mul | BinOpKind::Band | BinOpKind::Bor | BinOpKind::Eq
                    ) {
                        if let Operand::Reg(rv) = *rhs {
                            if rv.0 < key_lhs {
                                GvnKey::BinOp(*op, rv.0, key_lhs as i64)
                            } else {
                                GvnKey::BinOp(*op, key_lhs, key_rhs)
                            }
                        } else {
                            GvnKey::BinOp(*op, key_lhs, key_rhs)
                        }
                    } else {
                        GvnKey::BinOp(*op, key_lhs, key_rhs)
                    };
                    if let Some(&prev) = table.get(&key) {
                        copies[dst.0 as usize] = Some(prev);
                        *inst = SsaInst::Copy {
                            dst: *dst,
                            src: prev,
                        };
                    } else {
                        table.insert(key, *dst);
                    }
                }
                SsaInst::UnaryOp { dst, op, src, .. } => {
                    *src = resolve_copy(*src, &copies);
                    let key = GvnKey::UnaryOp(*op, src.0);
                    if let Some(&prev) = table.get(&key) {
                        copies[dst.0 as usize] = Some(prev);
                        *inst = SsaInst::Copy {
                            dst: *dst,
                            src: prev,
                        };
                    } else {
                        table.insert(key, *dst);
                    }
                }
                SsaInst::DivMod {
                    dst,
                    is_mod,
                    lhs,
                    rhs,
                    ..
                } => {
                    *lhs = resolve_copy(*lhs, &copies);
                    rewrite_op(rhs, &copies);
                    if !*is_mod && *rhs == Operand::Imm32(1) {
                        copies[dst.0 as usize] = Some(*lhs);
                        *inst = SsaInst::Copy {
                            dst: *dst,
                            src: *lhs,
                        };
                        continue;
                    }
                    let key = GvnKey::DivMod(*is_mod, lhs.0, op_to_i64(*rhs));
                    if let Some(&prev) = table.get(&key) {
                        copies[dst.0 as usize] = Some(prev);
                        *inst = SsaInst::Copy {
                            dst: *dst,
                            src: prev,
                        };
                    } else {
                        table.insert(key, *dst);
                    }
                }
                SsaInst::Select {
                    lhs,
                    rhs,
                    t_val,
                    f_val,
                    ..
                } => {
                    *lhs = resolve_copy(*lhs, &copies);
                    rewrite_op(rhs, &copies);
                    *t_val = resolve_copy(*t_val, &copies);
                    *f_val = resolve_copy(*f_val, &copies);
                }
                SsaInst::LoadMem { addr, .. } => {
                    if let crate::ssa::MemAddr::Indexed { idx, .. } = addr {
                        *idx = resolve_copy(*idx, &copies);
                    }
                }
                SsaInst::StoreMem { addr, val } => {
                    if let crate::ssa::MemAddr::Indexed { idx, .. } = addr {
                        *idx = resolve_copy(*idx, &copies);
                    }
                    *val = resolve_copy(*val, &copies);
                }
                SsaInst::Call { arg, .. } => {
                    if let Some(ref mut a) = arg {
                        *a = resolve_copy(*a, &copies);
                    }
                }
                SsaInst::ArenaDot { n, wb, xb, .. } => {
                    *n = resolve_copy(*n, &copies);
                    *wb = resolve_copy(*wb, &copies);
                    *xb = resolve_copy(*xb, &copies);
                }
                SsaInst::MemDot { .. } => {}
            }
        }
        match &mut bb.term {
            Terminator::Jump { args, .. } => {
                for a in args {
                    *a = resolve_copy(*a, &copies);
                }
            }
            Terminator::BranchIf {
                lhs,
                rhs,
                then_args,
                else_args,
                ..
            } => {
                *lhs = resolve_copy(*lhs, &copies);
                rewrite_op(rhs, &copies);
                for a in then_args {
                    *a = resolve_copy(*a, &copies);
                }
                for a in else_args {
                    *a = resolve_copy(*a, &copies);
                }
            }
            Terminator::Ret(v) => {
                *v = resolve_copy(*v, &copies);
            }
        }
    }
}

fn dce_pass(func: &mut SsaFunc) {
    let mut live: HashSet<u32> = HashSet::new();
    let mut worklist: Vec<u32> = Vec::new();

    let mut mark = |v: VReg| {
        if live.insert(v.0) {
            worklist.push(v.0);
        }
    };

    // Seed from terminators and side-effecting instructions
    let mut def_map: HashMap<u32, (usize, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst_dst(inst) {
                def_map.insert(d.0, (bi, ii));
            }
            match inst {
                SsaInst::StoreMem { addr, val } => {
                    if let crate::ssa::MemAddr::Indexed { idx, .. } = addr {
                        mark(*idx);
                    }
                    mark(*val);
                }
                SsaInst::Call { dst, arg, .. } => {
                    mark(*dst);
                    if let Some(a) = arg {
                        mark(*a);
                    }
                }
                _ => {}
            }
        }
        match &bb.term {
            Terminator::Jump { args, .. } => {
                for &a in args {
                    mark(a);
                }
            }
            Terminator::BranchIf {
                lhs,
                rhs,
                then_args,
                else_args,
                ..
            } => {
                mark(*lhs);
                if let Operand::Reg(r) = rhs {
                    mark(*r);
                }
                for &a in then_args {
                    mark(a);
                }
                for &a in else_args {
                    mark(a);
                }
            }
            Terminator::Ret(v) => mark(*v),
        }
    }

    while let Some(v) = worklist.pop() {
        if let Some(&(bi, ii)) = def_map.get(&v) {
            let inst = &func.blocks[bi].insts[ii];
            visit_inst_uses(inst, |u| {
                if live.insert(u.0) {
                    worklist.push(u.0);
                }
            });
        }
    }

    for bb in &mut func.blocks {
        bb.insts.retain(|inst| match inst_dst(inst) {
            Some(d) => live.contains(&d.0) || matches!(inst, SsaInst::Call { .. }),
            None => true,
        });
    }
}

pub fn inst_dst(inst: &SsaInst) -> Option<VReg> {
    match inst {
        SsaInst::Const { dst, .. }
        | SsaInst::Copy { dst, .. }
        | SsaInst::BinOp { dst, .. }
        | SsaInst::UnaryOp { dst, .. }
        | SsaInst::DivMod { dst, .. }
        | SsaInst::Select { dst, .. }
        | SsaInst::LoadMem { dst, .. }
        | SsaInst::Call { dst, .. }
        | SsaInst::MemDot { dst, .. }
        | SsaInst::ArenaDot { dst, .. } => Some(*dst),
        SsaInst::StoreMem { .. } => None,
    }
}

pub fn visit_inst_uses<F: FnMut(VReg)>(inst: &SsaInst, mut f: F) {
    match inst {
        SsaInst::Const { .. } | SsaInst::MemDot { .. } => {}
        SsaInst::Copy { src, .. } | SsaInst::UnaryOp { src, .. } => f(*src),
        SsaInst::BinOp { lhs, rhs, .. } | SsaInst::DivMod { lhs, rhs, .. } => {
            f(*lhs);
            if let Operand::Reg(r) = rhs {
                f(*r);
            }
        }
        SsaInst::Select {
            lhs,
            rhs,
            t_val,
            f_val,
            ..
        } => {
            f(*lhs);
            if let Operand::Reg(r) = rhs {
                f(*r);
            }
            f(*t_val);
            f(*f_val);
        }
        SsaInst::LoadMem { addr, .. } => {
            if let crate::ssa::MemAddr::Indexed { idx, .. } = addr {
                f(*idx);
            }
        }
        SsaInst::StoreMem { addr, val } => {
            if let crate::ssa::MemAddr::Indexed { idx, .. } = addr {
                f(*idx);
            }
            f(*val);
        }
        SsaInst::Call { arg, .. } => {
            if let Some(a) = arg {
                f(*a);
            }
        }
        SsaInst::ArenaDot { n, wb, xb, .. } => {
            f(*n);
            f(*wb);
            f(*xb);
        }
    }
}

fn op_max(op: Operand, max_val: &[u64]) -> u64 {
    match op {
        Operand::Reg(v) => max_val[v.0 as usize],
        Operand::Imm32(i) => i as u64,
    }
}

fn narrow32_pass(func: &mut SsaFunc) {
    let mut max_val = vec![u64::MAX; func.num_vregs as usize];
    let u32_max = u32::MAX as u64;

    // Non-loop merge block param bounds can be refined from predecessors
    let mut pred_args: HashMap<u32, Vec<Vec<VReg>>> = HashMap::new();
    for bb in &func.blocks {
        match &bb.term {
            Terminator::Jump { target, args } => {
                pred_args.entry(target.0).or_default().push(args.clone());
            }
            Terminator::BranchIf {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                pred_args.entry(then_bb.0).or_default().push(then_args.clone());
                pred_args.entry(else_bb.0).or_default().push(else_args.clone());
            }
            Terminator::Ret(_) => {}
        }
    }

    for bb in &mut func.blocks {
        if !bb.is_loop_header && !bb.params.is_empty() {
            if let Some(plist) = pred_args.get(&bb.id.0) {
                for (pi, &p) in bb.params.iter().enumerate() {
                    let mut m = 0u64;
                    for args in plist {
                        if let Some(&av) = args.get(pi) {
                            m = m.max(max_val[av.0 as usize]);
                        } else {
                            m = u64::MAX;
                        }
                    }
                    max_val[p.0 as usize] = m;
                }
            }
        }

        for inst in &mut bb.insts {
            match inst {
                SsaInst::Const { dst, val, width } => {
                    max_val[dst.0 as usize] = *val;
                    *width = if *val <= u32_max { Width::W32 } else { Width::W64 };
                }
                SsaInst::Copy { dst, src } => {
                    max_val[dst.0 as usize] = max_val[src.0 as usize];
                }
                SsaInst::BinOp {
                    dst,
                    op,
                    lhs,
                    rhs,
                    width,
                } => {
                    let ml = max_val[lhs.0 as usize];
                    let mr = op_max(*rhs, &max_val);
                    let mres = match op {
                        BinOpKind::Add => ml.saturating_add(mr),
                        BinOpKind::Sub => ml,
                        BinOpKind::Mul => ml.saturating_mul(mr),
                        BinOpKind::Band => ml.min(mr),
                        BinOpKind::Bor => {
                            if ml <= u32_max && mr <= u32_max {
                                u32_max
                            } else {
                                u64::MAX
                            }
                        }
                        BinOpKind::Shr => match *rhs {
                            Operand::Imm32(s) if s >= 64 => 0,
                            Operand::Imm32(s) => ml >> (s as u32),
                            Operand::Reg(_) => ml,
                        },
                        BinOpKind::Eq => 1,
                    };
                    max_val[dst.0 as usize] = mres;
                    let can_narrow = match op {
                        BinOpKind::Shr => {
                            matches!(*rhs, Operand::Imm32(s) if s >= 0 && s < 32)
                                && ml <= u32_max
                                && mres <= u32_max
                        }
                        _ => ml <= u32_max && mr <= u32_max && mres <= u32_max,
                    };
                    *width = if can_narrow { Width::W32 } else { Width::W64 };
                }
                SsaInst::UnaryOp {
                    dst,
                    op,
                    src,
                    width,
                } => {
                    let ms = max_val[src.0 as usize];
                    let mres = match op {
                        UnaryOpKind::Copy => ms,
                        UnaryOpKind::Bit63Zero => 1,
                    };
                    max_val[dst.0 as usize] = mres;
                    *width = if matches!(op, UnaryOpKind::Copy) && ms <= u32_max {
                        Width::W32
                    } else {
                        Width::W64
                    };
                }
                SsaInst::DivMod {
                    dst,
                    is_mod,
                    lhs,
                    rhs,
                    width,
                } => {
                    let ml = max_val[lhs.0 as usize];
                    let mr = op_max(*rhs, &max_val);
                    let mres = match (*is_mod, *rhs) {
                        (_, Operand::Imm32(0)) => 0,
                        (false, Operand::Imm32(d)) if d > 0 => ml / (d as u64),
                        (true, Operand::Imm32(d)) if d > 0 => ((d as u64) - 1).min(ml),
                        (false, _) => ml,
                        (true, _) => mr.saturating_sub(1).min(ml),
                    };
                    max_val[dst.0 as usize] = mres;
                    *width = if ml <= u32_max && mr <= u32_max && mres <= u32_max {
                        Width::W32
                    } else {
                        Width::W64
                    };
                }
                SsaInst::Select {
                    dst,
                    lhs,
                    rhs,
                    t_val,
                    f_val,
                    width,
                    ..
                } => {
                    let ml = max_val[lhs.0 as usize];
                    let mr = op_max(*rhs, &max_val);
                    let mt = max_val[t_val.0 as usize];
                    let mf = max_val[f_val.0 as usize];
                    let mres = mt.max(mf);
                    max_val[dst.0 as usize] = mres;
                    *width = if ml <= u32_max && mr <= u32_max && mres <= u32_max {
                        Width::W32
                    } else {
                        Width::W64
                    };
                }
                SsaInst::LoadMem { dst, .. }
                | SsaInst::Call { dst, .. }
                | SsaInst::MemDot { dst, .. }
                | SsaInst::ArenaDot { dst, .. } => {
                    max_val[dst.0 as usize] = u64::MAX;
                }
                SsaInst::StoreMem { .. } => {}
            }
        }

        if let Terminator::BranchIf {
            cc: CmpKind::Eq | CmpKind::Ne,
            lhs,
            rhs,
            width,
            ..
        } = &mut bb.term
        {
            let ml = max_val[lhs.0 as usize];
            let mr = op_max(*rhs, &max_val);
            *width = if ml <= u32_max && mr <= u32_max {
                Width::W32
            } else {
                Width::W64
            };
        }
    }
}
