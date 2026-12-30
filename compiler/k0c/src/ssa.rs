use std::collections::{HashMap, HashSet};

use crate::ast::Expr;
use crate::jit_x64::match_dot_loop;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Width {
    W64,
    W32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operand {
    Reg(VReg),
    Imm32(i32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOpKind {
    Add,
    Sub, // saturating unsigned sub
    Mul,
    Band,
    Bor,
    Shr, // total unsigned shift (>= 64 -> 0)
    Eq,  // 1 if == else 0
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOpKind {
    Copy,
    Bit63Zero, // (x >> 63) == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpKind {
    Eq,
    Ne,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemSpace {
    Mem,
    Arena,
    ArenaByte,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemAddr {
    Const { space: MemSpace, slot: u32 },
    Indexed { space: MemSpace, idx: VReg },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CallTarget {
    Emit(u64),
    Recv(u64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SsaInst {
    Const {
        dst: VReg,
        val: u64,
        width: Width,
    },
    Copy {
        dst: VReg,
        src: VReg,
    },
    BinOp {
        dst: VReg,
        op: BinOpKind,
        lhs: VReg,
        rhs: Operand,
        width: Width,
    },
    UnaryOp {
        dst: VReg,
        op: UnaryOpKind,
        src: VReg,
        width: Width,
    },
    DivMod {
        dst: VReg,
        is_mod: bool,
        lhs: VReg,
        rhs: Operand,
        width: Width,
    },
    Select {
        dst: VReg,
        cc: CmpKind,
        lhs: VReg,
        rhs: Operand,
        t_val: VReg,
        f_val: VReg,
        width: Width,
    },
    LoadMem {
        dst: VReg,
        addr: MemAddr,
    },
    StoreMem {
        addr: MemAddr,
        val: VReg,
    },
    Call {
        dst: VReg,
        target: CallTarget,
        arg: Option<VReg>,
    },
    MemDot {
        dst: VReg,
        count: u64,
        w_base: u64,
        x_base: u64,
    },
    ArenaDot {
        dst: VReg,
        n: VReg,
        wb: VReg,
        xb: VReg,
    },
}

#[derive(Debug, Clone)]
pub enum Terminator {
    Jump {
        target: BlockId,
        args: Vec<VReg>,
    },
    BranchIf {
        cc: CmpKind,
        lhs: VReg,
        rhs: Operand,
        width: Width,
        then_bb: BlockId,
        then_args: Vec<VReg>,
        else_bb: BlockId,
        else_args: Vec<VReg>,
    },
    Ret(VReg),
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: BlockId,
    pub params: Vec<VReg>,
    pub insts: Vec<SsaInst>,
    pub term: Terminator,
    pub is_loop_header: bool,
    pub loop_depth: u32,
}

#[derive(Debug, Clone)]
pub struct SsaFunc {
    pub blocks: Vec<BasicBlock>,
    pub num_vregs: u32,
    pub entry_arg0: Option<VReg>,
    pub uses_mem: bool,
    pub uses_arena: bool,
    pub has_calls: bool,
    pub has_loops: bool,
}

impl SsaFunc {
    pub fn fresh_vreg(&mut self) -> VReg {
        let id = VReg(self.num_vregs);
        self.num_vregs += 1;
        id
    }

    pub fn new_block(&mut self, params: Vec<VReg>, is_loop_header: bool, loop_depth: u32) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            id,
            params,
            insts: Vec::new(),
            term: Terminator::Ret(VReg(0)),
            is_loop_header,
            loop_depth,
        });
        id
    }
}

struct SsaBuilder {
    func: SsaFunc,
    cur_bb: BlockId,
    env: Vec<VReg>,
    mem2reg: HashMap<u32, VReg>,
    loop_depth: u32,
}

impl SsaBuilder {
    fn emit(&mut self, inst: SsaInst) {
        match &inst {
            SsaInst::LoadMem { addr, .. } | SsaInst::StoreMem { addr, .. } => match addr {
                MemAddr::Const { space: MemSpace::Mem, .. }
                | MemAddr::Indexed { space: MemSpace::Mem, .. } => self.func.uses_mem = true,
                MemAddr::Const { space: MemSpace::Arena | MemSpace::ArenaByte, .. }
                | MemAddr::Indexed { space: MemSpace::Arena | MemSpace::ArenaByte, .. } => self.func.uses_arena = true,
            },
            SsaInst::Call { .. } => self.func.has_calls = true,
            SsaInst::MemDot { .. } => self.func.uses_mem = true,
            SsaInst::ArenaDot { .. } => self.func.uses_arena = true,
            _ => {}
        }
        self.func.blocks[self.cur_bb.0 as usize].insts.push(inst);
    }

    fn set_term(&mut self, term: Terminator) {
        self.func.blocks[self.cur_bb.0 as usize].term = term;
    }

    fn emit_const(&mut self, val: u64) -> VReg {
        let dst = self.func.fresh_vreg();
        self.emit(SsaInst::Const {
            dst,
            val,
            width: if val <= u32::MAX as u64 {
                Width::W32
            } else {
                Width::W64
            },
        });
        dst
    }

    fn lower_operand_binop(
        &mut self,
        op: BinOpKind,
        e1: &Expr,
        e2: &Expr,
        commutative: bool,
    ) -> Result<VReg, String> {
        if let Expr::Lit(n) = e2 {
            if let Ok(imm) = i32::try_from(*n) {
                if imm >= 0 {
                    let lhs = self.lower_expr(e1)?;
                    let dst = self.func.fresh_vreg();
                    self.emit(SsaInst::BinOp {
                        dst,
                        op,
                        lhs,
                        rhs: Operand::Imm32(imm),
                        width: Width::W64,
                    });
                    return Ok(dst);
                }
            }
        }
        if commutative {
            if let Expr::Lit(n) = e1 {
                if let Ok(imm) = i32::try_from(*n) {
                    if imm >= 0 {
                        let lhs = self.lower_expr(e2)?;
                        let dst = self.func.fresh_vreg();
                        self.emit(SsaInst::BinOp {
                            dst,
                            op,
                            lhs,
                            rhs: Operand::Imm32(imm),
                            width: Width::W64,
                        });
                        return Ok(dst);
                    }
                }
            }
        }
        let lhs = self.lower_expr(e1)?;
        let rhs = self.lower_expr(e2)?;
        let dst = self.func.fresh_vreg();
        self.emit(SsaInst::BinOp {
            dst,
            op,
            lhs,
            rhs: Operand::Reg(rhs),
            width: Width::W64,
        });
        Ok(dst)
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<VReg, String> {
        match expr {
            Expr::Lit(n) => Ok(self.emit_const(*n)),
            Expr::Var(i) => {
                let idx = (*i as usize)
                    .checked_add(1)
                    .and_then(|k| self.env.len().checked_sub(k))
                    .ok_or_else(|| format!("unbound De Bruijn index @{i} in SSA lowering"))?;
                Ok(self.env[idx])
            }
            Expr::Add(a, b) => self.lower_operand_binop(BinOpKind::Add, a, b, true),
            Expr::Sub(a, b) => self.lower_operand_binop(BinOpKind::Sub, a, b, false),
            Expr::Mul(a, b) => self.lower_operand_binop(BinOpKind::Mul, a, b, true),
            Expr::Band(a, b) => self.lower_operand_binop(BinOpKind::Band, a, b, true),
            Expr::Bor(a, b) => self.lower_operand_binop(BinOpKind::Bor, a, b, true),
            Expr::Shr(a, b) => self.lower_operand_binop(BinOpKind::Shr, a, b, false),
            Expr::Eq(a, b) => self.lower_operand_binop(BinOpKind::Eq, a, b, true),
            Expr::Div(a, b) | Expr::Mod(a, b) => {
                let is_mod = matches!(expr, Expr::Mod(_, _));
                let lhs = self.lower_expr(a)?;
                let rhs = if let Expr::Lit(n) = b.as_ref() {
                    if *n <= i32::MAX as u64 {
                        Operand::Imm32(*n as i32)
                    } else {
                        Operand::Reg(self.lower_expr(b)?)
                    }
                } else {
                    Operand::Reg(self.lower_expr(b)?)
                };
                let dst = self.func.fresh_vreg();
                self.emit(SsaInst::DivMod {
                    dst,
                    is_mod,
                    lhs,
                    rhs,
                    width: Width::W64,
                });
                Ok(dst)
            }
            Expr::Ifz(c, t, f) => {
                // Leaf branchless Select lowering when both arms are pure Vars/Lits
                if matches!(t.as_ref(), Expr::Lit(_) | Expr::Var(_))
                    && matches!(f.as_ref(), Expr::Lit(_) | Expr::Var(_))
                {
                    let (cc, lhs, rhs) = match c.as_ref() {
                        Expr::Eq(a, b) => {
                            let l = self.lower_expr(a)?;
                            let r = if let Expr::Lit(n) = b.as_ref() {
                                if *n <= i32::MAX as u64 {
                                    Operand::Imm32(*n as i32)
                                } else {
                                    Operand::Reg(self.lower_expr(b)?)
                                }
                            } else {
                                Operand::Reg(self.lower_expr(b)?)
                            };
                            // Eq==0 means lhs != rhs -> t_val; lhs == rhs -> f_val
                            (CmpKind::Ne, l, r)
                        }
                        _ => {
                            let cv = self.lower_expr(c)?;
                            (CmpKind::Eq, cv, Operand::Imm32(0))
                        }
                    };
                    let tv = self.lower_expr(t)?;
                    let fv = self.lower_expr(f)?;
                    let dst = self.func.fresh_vreg();
                    self.emit(SsaInst::Select {
                        dst,
                        cc,
                        lhs,
                        rhs,
                        t_val: tv,
                        f_val: fv,
                        width: Width::W64,
                    });
                    return Ok(dst);
                }

                // General CFG diamond with block parameter join
                let (cc, lhs, rhs) = match c.as_ref() {
                    Expr::Eq(a, b) => {
                        let l = self.lower_expr(a)?;
                        let r = if let Expr::Lit(n) = b.as_ref() {
                            if *n <= i32::MAX as u64 {
                                Operand::Imm32(*n as i32)
                            } else {
                                Operand::Reg(self.lower_expr(b)?)
                            }
                        } else {
                            Operand::Reg(self.lower_expr(b)?)
                        };
                        (CmpKind::Ne, l, r)
                    }
                    _ => {
                        let cv = self.lower_expr(c)?;
                        (CmpKind::Eq, cv, Operand::Imm32(0))
                    }
                };
                let then_bb = self.func.new_block(Vec::new(), false, self.loop_depth);
                let else_bb = self.func.new_block(Vec::new(), false, self.loop_depth);
                let merge_v = self.func.fresh_vreg();
                let merge_bb = self.func.new_block(vec![merge_v], false, self.loop_depth);

                self.set_term(Terminator::BranchIf {
                    cc,
                    lhs,
                    rhs,
                    width: Width::W64,
                    then_bb,
                    then_args: Vec::new(),
                    else_bb,
                    else_args: Vec::new(),
                });

                let saved_mem2reg = self.mem2reg.clone();

                self.cur_bb = then_bb;
                let tv = self.lower_expr(t)?;
                let then_end_bb = self.cur_bb;
                let then_mem2reg = self.mem2reg.clone();
                if self.mem2reg.is_empty() {
                    self.set_term(Terminator::Jump {
                        target: merge_bb,
                        args: vec![tv],
                    });
                } else {
                    // Only pass single merge value; Mem2Reg maps are active per-loop,
                    // and if a branch mutates a promoted slot we thread it as extra merge params.
                    self.set_term(Terminator::Jump {
                        target: merge_bb,
                        args: vec![tv],
                    });
                }

                self.mem2reg = saved_mem2reg;
                self.cur_bb = else_bb;
                let fv = self.lower_expr(f)?;
                let else_mem2reg = self.mem2reg.clone();

                // Reconcile any Mem2Reg mutations across then_bb / else_bb via merge block params
                let mut mutated_slots: Vec<u32> = Vec::new();
                for (&slot, &tv_reg) in &then_mem2reg {
                    if let Some(&ev_reg) = else_mem2reg.get(&slot) {
                        if tv_reg != ev_reg {
                            mutated_slots.push(slot);
                        }
                    }
                }
                mutated_slots.sort_unstable();

                if mutated_slots.is_empty() {
                    self.set_term(Terminator::Jump {
                        target: merge_bb,
                        args: vec![fv],
                    });
                    self.mem2reg = then_mem2reg;
                } else {
                    let mut then_args = vec![tv];
                    let mut else_args = vec![fv];
                    let mut new_map = then_mem2reg;
                    for slot in mutated_slots {
                        let p = self.func.fresh_vreg();
                        self.func.blocks[merge_bb.0 as usize].params.push(p);
                        then_args.push(new_map[&slot]);
                        else_args.push(else_mem2reg[&slot]);
                        new_map.insert(slot, p);
                    }
                    if let Terminator::Jump { ref mut args, .. } =
                        self.func.blocks[then_end_bb.0 as usize].term
                    {
                        *args = then_args;
                    }
                    self.set_term(Terminator::Jump {
                        target: merge_bb,
                        args: else_args,
                    });
                    self.mem2reg = new_map;
                }

                self.cur_bb = merge_bb;
                Ok(merge_v)
            }
            Expr::App(f, a) => {
                if let Some((count, w_base, x_base)) = match_dot_loop(expr) {
                    let dst = self.func.fresh_vreg();
                    self.emit(SsaInst::MemDot {
                        dst,
                        count,
                        w_base,
                        x_base,
                    });
                    return Ok(dst);
                }
                match f.as_ref() {
                    Expr::Lam(_, _, body) => {
                        let arg_v = self.lower_expr(a)?;
                        self.env.push(arg_v);
                        let res = self.lower_expr(body);
                        self.env.pop();
                        res
                    }
                    _ => Err("unexpected non-lambda application in SSA lowering".to_string()),
                }
            }
            Expr::Load(idx) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let slot = (*k & 255) as u32;
                    if let Some(&v) = self.mem2reg.get(&slot) {
                        return Ok(v);
                    }
                    let dst = self.func.fresh_vreg();
                    self.emit(SsaInst::LoadMem {
                        dst,
                        addr: MemAddr::Const {
                            space: MemSpace::Mem,
                            slot,
                        },
                    });
                    return Ok(dst);
                }
                let iv = self.lower_expr(idx)?;
                let dst = self.func.fresh_vreg();
                self.emit(SsaInst::LoadMem {
                    dst,
                    addr: MemAddr::Indexed {
                        space: MemSpace::Mem,
                        idx: iv,
                    },
                });
                Ok(dst)
            }
            Expr::Store(idx, val) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let slot = (*k & 255) as u32;
                    let v = self.lower_expr(val)?;
                    if self.mem2reg.contains_key(&slot) {
                        self.mem2reg.insert(slot, v);
                        return Ok(v);
                    }
                    self.emit(SsaInst::StoreMem {
                        addr: MemAddr::Const {
                            space: MemSpace::Mem,
                            slot,
                        },
                        val: v,
                    });
                    return Ok(v);
                }
                let iv = self.lower_expr(idx)?;
                let v = self.lower_expr(val)?;
                self.emit(SsaInst::StoreMem {
                    addr: MemAddr::Indexed {
                        space: MemSpace::Mem,
                        idx: iv,
                    },
                    val: v,
                });
                Ok(v)
            }
            Expr::ArenaLoad(idx) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let slot = (*k & 0xFFFFF) as u32;
                    let dst = self.func.fresh_vreg();
                    self.emit(SsaInst::LoadMem {
                        dst,
                        addr: MemAddr::Const {
                            space: MemSpace::Arena,
                            slot,
                        },
                    });
                    return Ok(dst);
                }
                let iv = self.lower_expr(idx)?;
                let dst = self.func.fresh_vreg();
                self.emit(SsaInst::LoadMem {
                    dst,
                    addr: MemAddr::Indexed {
                        space: MemSpace::Arena,
                        idx: iv,
                    },
                });
                Ok(dst)
            }
            Expr::ArenaStore(idx, val) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let slot = (*k & 0xFFFFF) as u32;
                    let v = self.lower_expr(val)?;
                    self.emit(SsaInst::StoreMem {
                        addr: MemAddr::Const {
                            space: MemSpace::Arena,
                            slot,
                        },
                        val: v,
                    });
                    return Ok(v);
                }
                let iv = self.lower_expr(idx)?;
                let v = self.lower_expr(val)?;
                self.emit(SsaInst::StoreMem {
                    addr: MemAddr::Indexed {
                        space: MemSpace::Arena,
                        idx: iv,
                    },
                    val: v,
                });
                Ok(v)
            }
            Expr::ArenaLoad8(idx) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let slot = (*k & 0x7F_FFFF) as u32;
                    let dst = self.func.fresh_vreg();
                    self.emit(SsaInst::LoadMem {
                        dst,
                        addr: MemAddr::Const {
                            space: MemSpace::ArenaByte,
                            slot,
                        },
                    });
                    return Ok(dst);
                }
                let iv = self.lower_expr(idx)?;
                let dst = self.func.fresh_vreg();
                self.emit(SsaInst::LoadMem {
                    dst,
                    addr: MemAddr::Indexed {
                        space: MemSpace::ArenaByte,
                        idx: iv,
                    },
                });
                Ok(dst)
            }
            Expr::ArenaStore8(idx, val) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let slot = (*k & 0x7F_FFFF) as u32;
                    let v = self.lower_expr(val)?;
                    self.emit(SsaInst::StoreMem {
                        addr: MemAddr::Const {
                            space: MemSpace::ArenaByte,
                            slot,
                        },
                        val: v,
                    });
                    let ret = self.func.fresh_vreg();
                    self.emit(SsaInst::BinOp {
                        dst: ret,
                        op: BinOpKind::Band,
                        lhs: v,
                        rhs: Operand::Imm32(0xFF),
                        width: Width::W32,
                    });
                    return Ok(ret);
                }
                let iv = self.lower_expr(idx)?;
                let v = self.lower_expr(val)?;
                self.emit(SsaInst::StoreMem {
                    addr: MemAddr::Indexed {
                        space: MemSpace::ArenaByte,
                        idx: iv,
                    },
                    val: v,
                });
                let ret = self.func.fresh_vreg();
                self.emit(SsaInst::BinOp {
                    dst: ret,
                    op: BinOpKind::Band,
                    lhs: v,
                    rhs: Operand::Imm32(0xFF),
                    width: Width::W32,
                });
                Ok(ret)
            }
            Expr::ArenaDot(n, wb, xb) => {
                let nv = self.lower_expr(n)?;
                let wv = self.lower_expr(wb)?;
                let xv = self.lower_expr(xb)?;
                let dst = self.func.fresh_vreg();
                self.emit(SsaInst::ArenaDot {
                    dst,
                    n: nv,
                    wb: wv,
                    xb: xv,
                });
                Ok(dst)
            }
            Expr::Emit(ch, e) => {
                let v = self.lower_expr(e)?;
                let dst = self.func.fresh_vreg();
                self.emit(SsaInst::Call {
                    dst,
                    target: CallTarget::Emit(*ch),
                    arg: Some(v),
                });
                Ok(dst)
            }
            Expr::Recv(ch) => {
                let dst = self.func.fresh_vreg();
                self.emit(SsaInst::Call {
                    dst,
                    target: CallTarget::Recv(*ch),
                    arg: None,
                });
                Ok(dst)
            }
            Expr::Loop(n, init, body) | Expr::WhileBounded(n, init, body) => {
                let is_while = matches!(expr, Expr::WhileBounded(_, _, _));
                self.func.has_loops = true;
                let n_v = self.lower_expr(n)?;
                let init_v = self.lower_expr(init)?;

                // Full SSA Mem2Reg: promote constant mem[k] slots when safe (unlimited slots!)
                let mut promoted: Vec<(u32, bool)> = Vec::new();
                let mut preheader_vals: Vec<VReg> = Vec::new();
                if self.mem2reg.is_empty() && is_ssa_mem2reg_safe(body) {
                    let mut slots: Vec<(u32, bool)> = collect_const_mem_slots(body);
                    slots.sort_unstable_by_key(|&(s, _)| s);
                    for (slot, written) in slots {
                        let lv = self.func.fresh_vreg();
                        self.emit(SsaInst::LoadMem {
                            dst: lv,
                            addr: MemAddr::Const {
                                space: MemSpace::Mem,
                                slot,
                            },
                        });
                        promoted.push((slot, written));
                        preheader_vals.push(lv);
                    }
                }

                let inner_depth = self.loop_depth + 1;
                let cnt_p = self.func.fresh_vreg();
                let acc_p = self.func.fresh_vreg();
                let mut hdr_params = vec![cnt_p, acc_p];
                let mut mem_params = Vec::with_capacity(promoted.len());
                for _ in &promoted {
                    let mp = self.func.fresh_vreg();
                    hdr_params.push(mp);
                    mem_params.push(mp);
                }

                let hdr_bb = self.func.new_block(hdr_params, true, inner_depth);
                let body_bb = self.func.new_block(Vec::new(), false, inner_depth);
                let exit_bb = self.func.new_block(Vec::new(), false, self.loop_depth);

                let mut entry_args = vec![n_v, init_v];
                entry_args.extend(preheader_vals);
                self.set_term(Terminator::Jump {
                    target: hdr_bb,
                    args: entry_args,
                });

                // Loop header: check cnt_p == 0 (and if WhileBounded, bit63 == 0)
                self.cur_bb = hdr_bb;
                if is_while {
                    let cond_bb = self.func.new_block(Vec::new(), false, inner_depth);
                    self.set_term(Terminator::BranchIf {
                        cc: CmpKind::Eq,
                        lhs: cnt_p,
                        rhs: Operand::Imm32(0),
                        width: Width::W64,
                        then_bb: exit_bb,
                        then_args: Vec::new(),
                        else_bb: cond_bb,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = cond_bb;
                    let b63_zero = self.func.fresh_vreg();
                    self.emit(SsaInst::UnaryOp {
                        dst: b63_zero,
                        op: UnaryOpKind::Bit63Zero,
                        src: acc_p,
                        width: Width::W64,
                    });
                    self.set_term(Terminator::BranchIf {
                        cc: CmpKind::Ne,
                        lhs: b63_zero,
                        rhs: Operand::Imm32(0),
                        width: Width::W64,
                        then_bb: exit_bb,
                        then_args: Vec::new(),
                        else_bb: body_bb,
                        else_args: Vec::new(),
                    });
                } else {
                    self.set_term(Terminator::BranchIf {
                        cc: CmpKind::Eq,
                        lhs: cnt_p,
                        rhs: Operand::Imm32(0),
                        width: Width::W64,
                        then_bb: exit_bb,
                        then_args: Vec::new(),
                        else_bb: body_bb,
                        else_args: Vec::new(),
                    });
                }

                // Loop body
                self.cur_bb = body_bb;
                let saved_depth = self.loop_depth;
                self.loop_depth = inner_depth;
                let saved_m2r = std::mem::take(&mut self.mem2reg);
                for (&(slot, _), &mp) in promoted.iter().zip(mem_params.iter()) {
                    self.mem2reg.insert(slot, mp);
                }
                self.env.push(acc_p);
                let next_acc = self.lower_expr(body)?;
                self.env.pop();

                let next_cnt = self.func.fresh_vreg();
                self.emit(SsaInst::BinOp {
                    dst: next_cnt,
                    op: BinOpKind::Sub,
                    lhs: cnt_p,
                    rhs: Operand::Imm32(1),
                    width: Width::W64,
                });
                let mut back_args = vec![next_cnt, next_acc];
                for &(slot, _) in &promoted {
                    back_args.push(self.mem2reg[&slot]);
                }
                self.set_term(Terminator::Jump {
                    target: hdr_bb,
                    args: back_args,
                });
                self.mem2reg = saved_m2r;
                self.loop_depth = saved_depth;

                // Loop exit: store back any written Mem2Reg slots
                self.cur_bb = exit_bb;
                for (&(slot, written), &mp) in promoted.iter().zip(mem_params.iter()) {
                    if written {
                        self.emit(SsaInst::StoreMem {
                            addr: MemAddr::Const {
                                space: MemSpace::Mem,
                                slot,
                            },
                            val: mp,
                        });
                    }
                }
                Ok(acc_p)
            }
            Expr::Lam(_, _, _) => Err("unexpected nested lambda in SSA lowering".to_string()),
            Expr::FAdd(_, _)
            | Expr::FSub(_, _)
            | Expr::FMul(_, _)
            | Expr::FDiv(_, _)
            | Expr::FSqrt(_)
            | Expr::FLt(_, _)
            | Expr::FFromI(_)
            | Expr::FToI(_)
            | Expr::ArenaLoad32(_)
            | Expr::ArenaStore32(_, _)
            | Expr::WeightLoad32(_)
            | Expr::InLoad32(_)
            | Expr::OutStore32(_, _)
            | Expr::F32DotW(_, _, _)
            | Expr::F32DotA(_, _, _)
            | Expr::I8DotW(_, _, _)
            | Expr::I8DotA(_, _, _) => Err("FP32/DSP ops use tree/NEON backend".to_string()),
        }
    }
}

fn is_ssa_mem2reg_safe(e: &Expr) -> bool {
    match e {
        Expr::Var(_) | Expr::Lit(_) => true,
        Expr::Emit(_, _) | Expr::Recv(_) | Expr::Loop(_, _, _) | Expr::WhileBounded(_, _, _) => {
            false
        }
        Expr::Load(idx) => matches!(idx.as_ref(), Expr::Lit(_)),
        Expr::Store(idx, val) => matches!(idx.as_ref(), Expr::Lit(_)) && is_ssa_mem2reg_safe(val),
        Expr::ArenaLoad(idx)
        | Expr::ArenaLoad8(idx)
        | Expr::FSqrt(idx)
        | Expr::FFromI(idx)
        | Expr::FToI(idx)
        | Expr::ArenaLoad32(idx)
        | Expr::WeightLoad32(idx)
        | Expr::InLoad32(idx) => is_ssa_mem2reg_safe(idx),
        Expr::ArenaStore(idx, val)
        | Expr::ArenaStore8(idx, val)
        | Expr::FAdd(idx, val)
        | Expr::FSub(idx, val)
        | Expr::FMul(idx, val)
        | Expr::FDiv(idx, val)
        | Expr::FLt(idx, val)
        | Expr::ArenaStore32(idx, val)
        | Expr::OutStore32(idx, val) => is_ssa_mem2reg_safe(idx) && is_ssa_mem2reg_safe(val),
        Expr::ArenaDot(a, b, c)
        | Expr::F32DotW(a, b, c)
        | Expr::F32DotA(a, b, c)
        | Expr::I8DotW(a, b, c)
        | Expr::I8DotA(a, b, c)
        | Expr::Ifz(a, b, c) => {
            is_ssa_mem2reg_safe(a) && is_ssa_mem2reg_safe(b) && is_ssa_mem2reg_safe(c)
        }
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Div(a, b)
        | Expr::Mod(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b)
        | Expr::App(a, b) => is_ssa_mem2reg_safe(a) && is_ssa_mem2reg_safe(b),
        Expr::Lam(_, _, body) => is_ssa_mem2reg_safe(body),
    }
}

fn collect_const_mem_slots(e: &Expr) -> Vec<(u32, bool)> {
    let mut map: HashMap<u32, bool> = HashMap::new();
    fn go(e: &Expr, map: &mut HashMap<u32, bool>) {
        match e {
            Expr::Load(idx) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    map.entry((*k & 255) as u32).or_insert(false);
                }
            }
            Expr::Store(idx, val) => {
                go(val, map);
                if let Expr::Lit(k) = idx.as_ref() {
                    map.insert((*k & 255) as u32, true);
                }
            }
            Expr::ArenaLoad(idx)
            | Expr::ArenaLoad8(idx)
            | Expr::FSqrt(idx)
            | Expr::FFromI(idx)
            | Expr::FToI(idx)
            | Expr::ArenaLoad32(idx)
            | Expr::WeightLoad32(idx)
            | Expr::InLoad32(idx)
            | Expr::Emit(_, idx)
            | Expr::Lam(_, _, idx) => go(idx, map),
            Expr::ArenaStore(a, b)
            | Expr::ArenaStore8(a, b)
            | Expr::FAdd(a, b)
            | Expr::FSub(a, b)
            | Expr::FMul(a, b)
            | Expr::FDiv(a, b)
            | Expr::FLt(a, b)
            | Expr::ArenaStore32(a, b)
            | Expr::OutStore32(a, b)
            | Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Mul(a, b)
            | Expr::Div(a, b)
            | Expr::Mod(a, b)
            | Expr::Eq(a, b)
            | Expr::Band(a, b)
            | Expr::Bor(a, b)
            | Expr::Shr(a, b)
            | Expr::App(a, b) => {
                go(a, map);
                go(b, map);
            }
            Expr::Ifz(a, b, c)
            | Expr::ArenaDot(a, b, c)
            | Expr::F32DotW(a, b, c)
            | Expr::F32DotA(a, b, c)
            | Expr::I8DotW(a, b, c)
            | Expr::I8DotA(a, b, c)
            | Expr::Loop(a, b, c)
            | Expr::WhileBounded(a, b, c) => {
                go(a, map);
                go(b, map);
                go(c, map);
            }
            Expr::Var(_) | Expr::Lit(_) | Expr::Recv(_) => {}
        }
    }
    go(e, &mut map);
    map.into_iter().collect()
}

pub fn lower_to_ssa(expr: &Expr) -> Result<SsaFunc, String> {
    let (body, has_arg) = match expr {
        Expr::Lam(_, _, b) => (b.as_ref(), true),
        other => (other, false),
    };
    let mut func = SsaFunc {
        blocks: Vec::new(),
        num_vregs: 0,
        entry_arg0: None,
        uses_mem: false,
        uses_arena: false,
        has_calls: false,
        has_loops: false,
    };
    let entry_bb = func.new_block(Vec::new(), false, 0);
    let mut env = Vec::new();
    if has_arg {
        let arg0 = func.fresh_vreg();
        func.entry_arg0 = Some(arg0);
        env.push(arg0);
    }
    let mut builder = SsaBuilder {
        func,
        cur_bb: entry_bb,
        env,
        mem2reg: HashMap::new(),
        loop_depth: 0,
    };
    let ret = builder.lower_expr(body)?;
    builder.set_term(Terminator::Ret(ret));
    let _ = HashSet::<u32>::new();
    Ok(builder.func)
}
