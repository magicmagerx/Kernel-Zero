use std::collections::{HashMap, HashSet};

use crate::ssa::{BlockId, Operand, SsaFunc, SsaInst, Terminator, VReg};
use crate::ssa_opt::{inst_dst, visit_inst_uses};

pub const PHYS_RAX: u8 = 0;
pub const PHYS_RCX: u8 = 1;
pub const PHYS_RDX: u8 = 2;
pub const PHYS_RBX: u8 = 3;
pub const PHYS_RSP: u8 = 4;
pub const PHYS_RBP: u8 = 5;
pub const PHYS_RSI: u8 = 6;
pub const PHYS_RDI: u8 = 7;
pub const PHYS_R8: u8 = 8;
pub const PHYS_R9: u8 = 9;
pub const PHYS_R10: u8 = 10;
pub const PHYS_R11: u8 = 11;
pub const PHYS_R12: u8 = 12;
pub const PHYS_R13: u8 = 13;
pub const PHYS_R14: u8 = 14;
pub const PHYS_R15: u8 = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Loc {
    Reg(u8),
    Spill(u32),
}

#[derive(Debug, Clone)]
pub struct RegAllocResult {
    pub rpo_order: Vec<BlockId>,
    pub locs: Vec<Loc>,
    pub used_callee_saved: Vec<u8>,
    pub num_spills: u32,
    pub reserve_r12_vtable: bool,
    pub reserve_r13_arena: bool,
    pub reserve_r15_mem: bool,
}

#[derive(Debug, Clone)]
struct LiveInterval {
    vreg: VReg,
    start: u32,
    end: u32,
    spans_call: bool,
    clobber_mask: u16,
    hint_reg: Option<u8>,
    loop_depth: u32,
}

fn is_callee_saved(r: u8) -> bool {
    matches!(
        r,
        PHYS_RBX | PHYS_RBP | PHYS_RSI | PHYS_RDI | PHYS_R12 | PHYS_R13 | PHYS_R14 | PHYS_R15
    )
}

fn compute_rpo(func: &SsaFunc) -> Vec<BlockId> {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);

    fn dfs(bb: BlockId, func: &SsaFunc, visited: &mut [bool], post: &mut Vec<BlockId>) {
        let idx = bb.0 as usize;
        if visited[idx] {
            return;
        }
        visited[idx] = true;
        match &func.blocks[idx].term {
            Terminator::Jump { target, .. } => dfs(*target, func, visited, post),
            Terminator::BranchIf {
                then_bb, else_bb, ..
            } => {
                dfs(*else_bb, func, visited, post);
                dfs(*then_bb, func, visited, post);
            }
            Terminator::Ret(_) => {}
        }
        post.push(bb);
    }

    dfs(BlockId(0), func, &mut visited, &mut post);
    post.reverse();
    post
}

fn term_succs(term: &Terminator) -> Vec<BlockId> {
    match term {
        Terminator::Jump { target, .. } => vec![*target],
        Terminator::BranchIf {
            then_bb, else_bb, ..
        } => vec![*then_bb, *else_bb],
        Terminator::Ret(_) => Vec::new(),
    }
}

fn term_uses(term: &Terminator) -> Vec<VReg> {
    let mut out = Vec::new();
    match term {
        Terminator::Jump { args, .. } => out.extend_from_slice(args),
        Terminator::BranchIf {
            lhs,
            rhs,
            then_args,
            else_args,
            ..
        } => {
            out.push(*lhs);
            if let Operand::Reg(r) = rhs {
                out.push(*r);
            }
            out.extend_from_slice(then_args);
            out.extend_from_slice(else_args);
        }
        Terminator::Ret(v) => out.push(*v),
    }
    out
}

pub fn allocate_registers(func: &SsaFunc) -> RegAllocResult {
    let rpo_order = compute_rpo(func);
    let num_vregs = func.num_vregs as usize;
    let num_blocks = func.blocks.len();

    let mut rpo_pos = vec![0usize; num_blocks];
    for (i, &bid) in rpo_order.iter().enumerate() {
        rpo_pos[bid.0 as usize] = i;
    }

    // 1. Compute block-level def/use and backward liveness
    let mut block_use: Vec<HashSet<u32>> = vec![HashSet::new(); num_blocks];
    let mut block_def: Vec<HashSet<u32>> = vec![HashSet::new(); num_blocks];

    for &bid in &rpo_order {
        let bi = bid.0 as usize;
        let bb = &func.blocks[bi];
        if bi == 0 {
            if let Some(arg0) = func.entry_arg0 {
                block_def[bi].insert(arg0.0);
            }
        }
        for &p in &bb.params {
            block_def[bi].insert(p.0);
        }
        for inst in &bb.insts {
            visit_inst_uses(inst, |u| {
                if !block_def[bi].contains(&u.0) {
                    block_use[bi].insert(u.0);
                }
            });
            if let Some(d) = inst_dst(inst) {
                block_def[bi].insert(d.0);
            }
        }
        for u in term_uses(&bb.term) {
            if !block_def[bi].contains(&u.0) {
                block_use[bi].insert(u.0);
            }
        }
    }

    let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); num_blocks];
    let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); num_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for &bid in rpo_order.iter().rev() {
            let bi = bid.0 as usize;
            let mut new_out = HashSet::new();
            for succ in term_succs(&func.blocks[bi].term) {
                new_out.extend(&live_in[succ.0 as usize]);
            }
            let mut new_in = block_use[bi].clone();
            for &v in &new_out {
                if !block_def[bi].contains(&v) {
                    new_in.insert(v);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
    }

    // 2. Linearize instruction positions and compute exact live intervals
    let mut block_start = vec![0u32; num_blocks];
    let mut block_end = vec![0u32; num_blocks];
    let mut start_pos = vec![u32::MAX; num_vregs];
    let mut end_pos = vec![0u32; num_vregs];
    let mut vreg_depth = vec![0u32; num_vregs];
    let mut hints: Vec<Option<u8>> = vec![None; num_vregs];
    let mut call_positions: Vec<u32> = Vec::new();
    let mut clobbers: Vec<(u32, u16)> = Vec::new();

    fn record_pt(
        start_pos: &mut [u32],
        end_pos: &mut [u32],
        vreg_depth: &mut [u32],
        v: VReg,
        pos: u32,
        depth: u32,
    ) {
        let i = v.0 as usize;
        start_pos[i] = start_pos[i].min(pos);
        end_pos[i] = end_pos[i].max(pos);
        vreg_depth[i] = vreg_depth[i].max(depth);
    }

    let mut pos = 0u32;
    for &bid in &rpo_order {
        let bi = bid.0 as usize;
        let bb = &func.blocks[bi];
        block_start[bi] = pos;
        if bi == 0 {
            if let Some(arg0) = func.entry_arg0 {
                record_pt(&mut start_pos, &mut end_pos, &mut vreg_depth, arg0, pos, bb.loop_depth);
                hints[arg0.0 as usize] = Some(PHYS_RCX);
            }
        }
        for &p in &bb.params {
            record_pt(&mut start_pos, &mut end_pos, &mut vreg_depth, p, pos, bb.loop_depth);
        }
        pos += 2;

        for inst in &bb.insts {
            let ipos = pos;
            visit_inst_uses(inst, |u| record_pt(&mut start_pos, &mut end_pos, &mut vreg_depth, u, ipos, bb.loop_depth));
            if let Some(d) = inst_dst(inst) {
                record_pt(&mut start_pos, &mut end_pos, &mut vreg_depth, d, ipos + 1, bb.loop_depth);
            }
            match inst {
                SsaInst::Call { dst, .. } => {
                    call_positions.push(ipos);
                    hints[dst.0 as usize] = Some(PHYS_RAX);
                }
                SsaInst::DivMod { dst, lhs, rhs, .. } => {
                    let is_pow2 = matches!(rhs, Operand::Imm32(d) if *d > 0 && (*d as u64).is_power_of_two());
                    if !is_pow2 && !matches!(rhs, Operand::Imm32(0) | Operand::Imm32(1)) {
                        clobbers.push((
                            ipos,
                            (1 << PHYS_RAX) | (1 << PHYS_RCX) | (1 << PHYS_RDX) | (1 << PHYS_R9),
                        ));
                        if hints[lhs.0 as usize].is_none() {
                            hints[lhs.0 as usize] = Some(PHYS_RAX);
                        }
                        hints[dst.0 as usize] = Some(PHYS_RAX);
                    }
                }
                SsaInst::BinOp {
                    op: crate::ssa::BinOpKind::Shr,
                    rhs: Operand::Reg(rv),
                    ..
                } => {
                    clobbers.push((ipos, (1 << PHYS_RAX) | (1 << PHYS_RCX)));
                    if hints[rv.0 as usize].is_none() {
                        hints[rv.0 as usize] = Some(PHYS_RCX);
                    }
                }
                SsaInst::ArenaDot { .. } | SsaInst::MemDot { .. } => {
                    clobbers.push((
                        ipos,
                        (1 << PHYS_RAX)
                            | (1 << PHYS_RCX)
                            | (1 << PHYS_R8)
                            | (1 << PHYS_R9)
                            | (1 << PHYS_R10),
                    ));
                }
                SsaInst::Copy { dst, src } => {
                    if hints[dst.0 as usize].is_none() {
                        hints[dst.0 as usize] = hints[src.0 as usize];
                    }
                }
                _ => {}
            }
            pos += 2;
        }

        let tpos = pos;
        for u in term_uses(&bb.term) {
            record_pt(&mut start_pos, &mut end_pos, &mut vreg_depth, u, tpos, bb.loop_depth);
        }
        if let Terminator::Ret(rv) = bb.term {
            hints[rv.0 as usize] = Some(PHYS_RAX);
        }
        pos += 2;
        block_end[bi] = pos;

        for &v in &live_in[bi] {
            let vi = v as usize;
            start_pos[vi] = start_pos[vi].min(block_start[bi]);
            end_pos[vi] = end_pos[vi].max(block_end[bi]);
        }
        for &v in &live_out[bi] {
            let vi = v as usize;
            start_pos[vi] = start_pos[vi].min(block_start[bi]);
            end_pos[vi] = end_pos[vi].max(block_end[bi]);
        }
    }

    // Extend intervals live across loop headers to the end of their backedge source blocks
    for &bid in &rpo_order {
        let bi = bid.0 as usize;
        for succ in term_succs(&func.blocks[bi].term) {
            if rpo_pos[succ.0 as usize] <= rpo_pos[bi] {
                for &v in &live_in[succ.0 as usize] {
                    end_pos[v as usize] = end_pos[v as usize].max(block_end[bi]);
                }
            }
        }
    }

    let mut intervals: Vec<LiveInterval> = Vec::with_capacity(num_vregs);
    for v in 0..num_vregs {
        if start_pos[v] <= end_pos[v] {
            let s = start_pos[v];
            let e = end_pos[v];
            let spans_call = call_positions.iter().any(|&cp| s < cp && cp < e);
            let mut cmask = 0u16;
            for &(cp, m) in &clobbers {
                if s < cp && cp < e {
                    cmask |= m;
                }
            }
            intervals.push(LiveInterval {
                vreg: VReg(v as u32),
                start: s,
                end: e,
                spans_call,
                clobber_mask: cmask,
                hint_reg: hints[v],
                loop_depth: vreg_depth[v],
            });
        }
    }
    intervals.sort_by_key(|iv| (iv.start, iv.end));

    // 3. Linear-Scan Register Allocation (Poletto & Sarkar)
    let reserve_r12_vtable = func.has_calls;
    let reserve_r13_arena = func.uses_arena;
    let reserve_r15_mem = func.uses_mem;

    let caller_saved_pool = [
        PHYS_RAX, PHYS_RCX, PHYS_RDX, PHYS_R8, PHYS_R9, PHYS_R10,
    ];
    let mut callee_saved_pool = vec![PHYS_RBX, PHYS_RBP, PHYS_RSI, PHYS_RDI, PHYS_R14];
    if !reserve_r12_vtable {
        callee_saved_pool.push(PHYS_R12);
    }
    if !reserve_r13_arena {
        callee_saved_pool.push(PHYS_R13);
    }
    if !reserve_r15_mem {
        callee_saved_pool.push(PHYS_R15);
    }

    let mut alloc_mask: u16 = 0;
    for &r in &caller_saved_pool {
        alloc_mask |= 1 << r;
    }
    for &r in &callee_saved_pool {
        alloc_mask |= 1 << r;
    }

    let mut locs = vec![Loc::Reg(PHYS_RAX); num_vregs];
    let mut active: Vec<(LiveInterval, u8)> = Vec::new();
    let mut free_mask = alloc_mask;
    let mut next_spill = 0u32;
    let mut used_callee_set: HashSet<u8> = HashSet::new();

    for iv in intervals {
        // Expire finished intervals
        let mut i = 0;
        while i < active.len() {
            if active[i].0.end < iv.start {
                let (_, reg) = active.swap_remove(i);
                free_mask |= 1 << reg;
            } else {
                i += 1;
            }
        }

        let forbidden = iv.clobber_mask
            | if iv.spans_call {
                let mut m = 0u16;
                for &r in &caller_saved_pool {
                    m |= 1 << r;
                }
                m
            } else {
                0
            };

        let avail = free_mask & !forbidden;
        let chosen = if avail != 0 {
            if let Some(h) = iv.hint_reg {
                if (avail & (1 << h)) != 0 {
                    Some(h)
                } else {
                    pick_reg(avail, &caller_saved_pool, &callee_saved_pool)
                }
            } else {
                pick_reg(avail, &caller_saved_pool, &callee_saved_pool)
            }
        } else {
            None
        };

        if let Some(reg) = chosen {
            free_mask &= !(1 << reg);
            if is_callee_saved(reg) {
                used_callee_set.insert(reg);
            }
            locs[iv.vreg.0 as usize] = Loc::Reg(reg);
            active.push((iv, reg));
        } else {
            // Spill candidate: active interval with compatible reg & furthest end (or lower loop depth)
            let mut best_idx: Option<usize> = None;
            for (idx, (aiv, reg)) in active.iter().enumerate() {
                if (forbidden & (1 << *reg)) != 0 {
                    continue;
                }
                let better = match best_idx {
                    None => true,
                    Some(bi) => {
                        let bav = &active[bi].0;
                        (aiv.loop_depth, std::cmp::Reverse(aiv.end))
                            < (bav.loop_depth, std::cmp::Reverse(bav.end))
                    }
                };
                if better {
                    best_idx = Some(idx);
                }
            }
            let spill_slot = next_spill;
            next_spill += 1;
            if let Some(bi) = best_idx {
                let (spilled_iv, reg) = &active[bi];
                if spilled_iv.end > iv.end && spilled_iv.loop_depth <= iv.loop_depth {
                    let reg_val = *reg;
                    locs[spilled_iv.vreg.0 as usize] = Loc::Spill(spill_slot);
                    locs[iv.vreg.0 as usize] = Loc::Reg(reg_val);
                    active[bi] = (iv, reg_val);
                } else {
                    locs[iv.vreg.0 as usize] = Loc::Spill(spill_slot);
                }
            } else {
                locs[iv.vreg.0 as usize] = Loc::Spill(spill_slot);
            }
        }
    }

    let mut used_callee_saved: Vec<u8> = used_callee_set.into_iter().collect();
    used_callee_saved.sort_unstable();

    let _ = HashMap::<u32, u32>::new();
    RegAllocResult {
        rpo_order,
        locs,
        used_callee_saved,
        num_spills: next_spill,
        reserve_r12_vtable,
        reserve_r13_arena,
        reserve_r15_mem,
    }
}

pub fn verify_allocation(func: &SsaFunc, alloc: &RegAllocResult) -> Result<(), String> {
    let num_vregs = func.num_vregs as usize;
    if alloc.locs.len() != num_vregs {
        return Err(format!(
            "allocation has {} locations for {num_vregs} virtual registers",
            alloc.locs.len()
        ));
    }

    fn check_live_set(live: &HashSet<VReg>, locs: &[Loc], at: &str) -> Result<(), String> {
        let regs: Vec<_> = live.iter().copied().collect();
        for (i, &u) in regs.iter().enumerate() {
            let u_loc = *locs
                .get(u.0 as usize)
                .ok_or_else(|| format!("{at}: missing location for v{}", u.0))?;
            for &v in &regs[i + 1..] {
                let v_loc = *locs
                    .get(v.0 as usize)
                    .ok_or_else(|| format!("{at}: missing location for v{}", v.0))?;
                if u != v && u_loc == v_loc {
                    return Err(format!(
                        "{at}: simultaneously live v{} and v{} share {u_loc:?}",
                        u.0, v.0
                    ));
                }
            }
        }
        Ok(())
    }

    fn term_uses(term: &Terminator) -> HashSet<VReg> {
        let mut uses = HashSet::new();
        match term {
            Terminator::Jump { args, .. } => uses.extend(args.iter().copied()),
            Terminator::BranchIf {
                lhs,
                rhs,
                then_args,
                else_args,
                ..
            } => {
                uses.insert(*lhs);
                if let Operand::Reg(v) = rhs {
                    uses.insert(*v);
                }
                uses.extend(then_args.iter().copied());
                uses.extend(else_args.iter().copied());
            }
            Terminator::Ret(v) => {
                uses.insert(*v);
            }
        }
        uses
    }

    let num_blocks = func.blocks.len();
    let mut block_use = vec![HashSet::new(); num_blocks];
    let mut block_def = vec![HashSet::new(); num_blocks];
    for (bi, bb) in func.blocks.iter().enumerate() {
        if bi == 0 {
            if let Some(arg0) = func.entry_arg0 {
                block_def[bi].insert(arg0);
            }
        }
        block_def[bi].extend(bb.params.iter().copied());
        for inst in &bb.insts {
            visit_inst_uses(inst, |u| {
                if !block_def[bi].contains(&u) {
                    block_use[bi].insert(u);
                }
            });
            if let Some(dst) = inst_dst(inst) {
                block_def[bi].insert(dst);
            }
        }
        for u in term_uses(&bb.term) {
            if !block_def[bi].contains(&u) {
                block_use[bi].insert(u);
            }
        }
    }

    let mut live_in = vec![HashSet::new(); num_blocks];
    let mut live_out = vec![HashSet::new(); num_blocks];
    loop {
        let mut changed = false;
        for bi in (0..num_blocks).rev() {
            let mut out = HashSet::new();
            for succ in term_succs(&func.blocks[bi].term) {
                let succ_live = live_in
                    .get(succ.0 as usize)
                    .ok_or_else(|| format!("block {} has invalid successor {}", bi, succ.0))?;
                out.extend(succ_live);
            }
            let mut input = block_use[bi].clone();
            input.extend(out.difference(&block_def[bi]).copied());
            if out != live_out[bi] || input != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = input;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for bi in 0..num_blocks {
        check_live_set(&live_in[bi], &alloc.locs, &format!("block {bi} entry"))?;
        check_live_set(&live_out[bi], &alloc.locs, &format!("block {bi} exit"))?;

        let bb = &func.blocks[bi];
        let mut live = live_out[bi].clone();
        live.extend(term_uses(&bb.term));
        check_live_set(&live, &alloc.locs, &format!("block {bi} terminator"))?;

        for inst in bb.insts.iter().rev() {
            let after = live.clone();
            if let Some(dst) = inst_dst(inst) {
                live.remove(&dst);
            }
            visit_inst_uses(inst, |u| {
                live.insert(u);
            });
            check_live_set(&live, &alloc.locs, &format!("block {bi} instruction input"))?;
            check_live_set(&after, &alloc.locs, &format!("block {bi} instruction output"))?;

            let clobber_mask = match inst {
                SsaInst::DivMod { rhs, .. } => {
                    let is_simple_imm = match rhs {
                        Operand::Imm32(d) => {
                            let du = *d as u64;
                            du == 0 || du == 1 || du.is_power_of_two()
                        }
                        Operand::Reg(_) => false,
                    };
                    if is_simple_imm {
                        0
                    } else {
                        (1 << PHYS_RAX) | (1 << PHYS_RCX) | (1 << PHYS_RDX) | (1 << PHYS_R9)
                    }
                }
                SsaInst::BinOp {
                    op: crate::ssa::BinOpKind::Shr,
                    rhs: Operand::Reg(_),
                    ..
                } => (1 << PHYS_RAX) | (1 << PHYS_RCX),
                _ => 0,
            };
            if clobber_mask != 0 {
                for v in live.intersection(&after) {
                    if let Some(Loc::Reg(reg)) = alloc.locs.get(v.0 as usize) {
                        if clobber_mask & (1 << reg) != 0 {
                            return Err(format!(
                                "block {bi}: fixed-register instruction clobbers live v{} in r{reg}",
                                v.0
                            ));
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn pick_reg(avail: u16, caller: &[u8], callee: &[u8]) -> Option<u8> {
    for &r in caller {
        if (avail & (1 << r)) != 0 {
            return Some(r);
        }
    }
    for &r in callee {
        if (avail & (1 << r)) != 0 {
            return Some(r);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{allocate_registers, verify_allocation, Loc, PHYS_RAX};
    use crate::ssa::{
        BasicBlock, BinOpKind, BlockId, Operand, SsaFunc, SsaInst, Terminator, VReg, Width,
    };

    #[test]
    fn rejects_corrupted_allocation() {
        let func = SsaFunc {
            blocks: vec![BasicBlock {
                id: BlockId(0),
                params: vec![],
                insts: vec![
                    SsaInst::Const {
                        dst: VReg(0),
                        val: 4,
                        width: Width::W64,
                    },
                    SsaInst::Const {
                        dst: VReg(1),
                        val: 5,
                        width: Width::W64,
                    },
                    SsaInst::BinOp {
                        dst: VReg(2),
                        op: BinOpKind::Add,
                        lhs: VReg(0),
                        rhs: Operand::Reg(VReg(1)),
                        width: Width::W64,
                    },
                ],
                term: Terminator::Ret(VReg(2)),
                is_loop_header: false,
                loop_depth: 0,
            }],
            num_vregs: 3,
            entry_arg0: None,
            uses_mem: false,
            uses_arena: false,
            has_calls: false,
            has_loops: false,
        };
        let mut alloc = allocate_registers(&func);
        alloc.locs[1] = alloc.locs[0];
        assert!(verify_allocation(&func, &alloc).is_err());
    }

    #[test]
    fn accepts_valid_allocation() {
        let func = SsaFunc {
            blocks: vec![BasicBlock {
                id: BlockId(0),
                params: vec![],
                insts: vec![SsaInst::Const {
                    dst: VReg(0),
                    val: 4,
                    width: Width::W64,
                }],
                term: Terminator::Ret(VReg(0)),
                is_loop_header: false,
                loop_depth: 0,
            }],
            num_vregs: 1,
            entry_arg0: None,
            uses_mem: false,
            uses_arena: false,
            has_calls: false,
            has_loops: false,
        };
        let alloc = allocate_registers(&func);
        assert_eq!(alloc.locs[0], Loc::Reg(PHYS_RAX));
        assert_eq!(verify_allocation(&func, &alloc), Ok(()));
    }
}
