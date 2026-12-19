use std::collections::HashMap;

use crate::ast::Expr;
use crate::jit_x64::{magic_u64, X64Asm};
use crate::regalloc::{
    allocate_registers, verify_allocation, Loc, RegAllocResult, PHYS_R11, PHYS_R12, PHYS_R13,
    PHYS_R15, PHYS_R9, PHYS_RAX, PHYS_RCX, PHYS_RDX, PHYS_RSP,
};
use crate::ssa::{
    lower_to_ssa, BinOpKind, BlockId, CallTarget, CmpKind, MemAddr, MemSpace, Operand, SsaFunc,
    SsaInst, Terminator, UnaryOpKind, VReg, Width,
};
use crate::ssa_opt::optimize_ssa;

struct SsaEmitter<'a> {
    buf: Vec<u8>,
    ra: &'a RegAllocResult,
    func: &'a SsaFunc,
    bb_offsets: Vec<usize>,
    patches: Vec<(usize, BlockId)>,
    rsp_adjust: usize,
    frame_size: u32,
}

impl<'a> SsaEmitter<'a> {
    fn emit_u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    fn emit_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
        0x40 | (if w { 8 } else { 0 }) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3)
    }

    #[inline]
    fn emit_opt_rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let v = Self::rex(w, r, x, b);
        if v != 0x40 {
            self.emit_u8(v);
        }
    }

    #[inline]
    fn modrm(m: u8, reg: u8, rm: u8) -> u8 {
        (m << 6) | ((reg & 7) << 3) | (rm & 7)
    }

    fn spill_disp(&self, slot: u32) -> u32 {
        32 + slot * 8 + self.rsp_adjust as u32
    }

    fn emit_push(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 + (r & 7));
        self.rsp_adjust += 8;
    }

    fn emit_pop(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 + (r & 7));
        self.rsp_adjust -= 8;
    }

    fn emit_mov_rr(&mut self, w: bool, dst: u8, src: u8) {
        if dst == src && w {
            return;
        }
        if dst == src && !w {
            return;
        }
        self.emit_opt_rex(w, src, 0, dst);
        self.emit_u8(0x89);
        self.emit_u8(Self::modrm(3, src, dst));
    }

    fn emit_mov_ri(&mut self, dst: u8, val: u64, w: Width) {
        if val == 0 {
            self.emit_opt_rex(false, dst, 0, dst);
            self.emit_u8(0x31);
            self.emit_u8(Self::modrm(3, dst, dst));
        } else if val <= u32::MAX as u64 {
            let _ = w;
            if dst >= 8 {
                self.emit_u8(0x41);
            }
            self.emit_u8(0xB8 + (dst & 7));
            self.emit_u32(val as u32);
        } else {
            self.emit_u8(Self::rex(true, 0, 0, dst));
            self.emit_u8(0xB8 + (dst & 7));
            self.emit_u64(val);
        }
    }

    fn emit_load_spill(&mut self, dst: u8, slot: u32) {
        let disp = self.spill_disp(slot);
        self.emit_u8(Self::rex(true, dst, 0, PHYS_RSP));
        self.emit_u8(0x8B);
        self.emit_u8(0x84 | ((dst & 7) << 3));
        self.emit_u8(0x24);
        self.emit_u32(disp);
    }

    fn emit_store_spill(&mut self, slot: u32, src: u8) {
        let disp = self.spill_disp(slot);
        self.emit_u8(Self::rex(true, src, 0, PHYS_RSP));
        self.emit_u8(0x89);
        self.emit_u8(0x84 | ((src & 7) << 3));
        self.emit_u8(0x24);
        self.emit_u32(disp);
    }

    fn load_loc_to_reg(&mut self, loc: Loc, reg: u8) {
        match loc {
            Loc::Reg(r) => self.emit_mov_rr(true, reg, r),
            Loc::Spill(s) => self.emit_load_spill(reg, s),
        }
    }

    fn store_reg_to_loc(&mut self, reg: u8, loc: Loc) {
        match loc {
            Loc::Reg(r) => self.emit_mov_rr(true, r, reg),
            Loc::Spill(s) => self.emit_store_spill(s, reg),
        }
    }

    fn emit_mov_loc(&mut self, dst: Loc, src: Loc) {
        if dst == src {
            return;
        }
        match (dst, src) {
            (Loc::Reg(dr), Loc::Reg(sr)) => self.emit_mov_rr(true, dr, sr),
            (Loc::Reg(dr), Loc::Spill(ss)) => self.emit_load_spill(dr, ss),
            (Loc::Spill(ds), Loc::Reg(sr)) => self.emit_store_spill(ds, sr),
            (Loc::Spill(ds), Loc::Spill(ss)) => {
                self.emit_load_spill(PHYS_R11, ss);
                self.emit_store_spill(ds, PHYS_R11);
            }
        }
    }

    fn emit_parallel_copies(&mut self, pairs: &[(Loc, Loc)]) {
        let mut work: Vec<(Loc, Loc)> = pairs
            .iter()
            .copied()
            .filter(|(d, s)| d != s)
            .collect();
        while !work.is_empty() {
            let r11_busy = work.iter().any(|&(_, s)| s == Loc::Reg(PHYS_R11));
            // Find a copy whose destination is not read as a source by any remaining copy
            let mut ready_idx = None;
            for (i, &(d, _)) in work.iter().enumerate() {
                if !work.iter().any(|&(_, s)| s == d) {
                    ready_idx = Some(i);
                    break;
                }
            }
            if let Some(i) = ready_idx {
                let (d, s) = work.swap_remove(i);
                if r11_busy {
                    if let (Loc::Spill(ds), Loc::Spill(ss)) = (d, s) {
                        self.emit_push(PHYS_RAX);
                        self.emit_load_spill(PHYS_RAX, ss);
                        self.emit_store_spill(ds, PHYS_RAX);
                        self.emit_pop(PHYS_RAX);
                        continue;
                    }
                }
                self.emit_mov_loc(d, s);
            } else {
                // Break cycle via r11
                let (d, s) = work[0];
                self.load_loc_to_reg(s, PHYS_R11);
                work[0] = (d, Loc::Reg(PHYS_R11));
            }
        }
    }

    fn emit_alu_rr(&mut self, w: bool, op: u8, dst: u8, src: u8) {
        self.emit_opt_rex(w, src, 0, dst);
        self.emit_u8(op);
        self.emit_u8(Self::modrm(3, src, dst));
    }

    fn emit_alu_ri32(&mut self, w: bool, ext: u8, dst: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.emit_opt_rex(w, 0, 0, dst);
            self.emit_u8(0x83);
            self.emit_u8(Self::modrm(3, ext, dst));
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_opt_rex(w, 0, 0, dst);
            self.emit_u8(0x81);
            self.emit_u8(Self::modrm(3, ext, dst));
            self.emit_u32(imm as u32);
        }
    }

    fn emit_imul_rr(&mut self, w: bool, dst: u8, src: u8) {
        self.emit_opt_rex(w, dst, 0, src);
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_u8(Self::modrm(3, dst, src));
    }

    fn emit_imul_rri32(&mut self, w: bool, dst: u8, src: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.emit_opt_rex(w, dst, 0, src);
            self.emit_u8(0x6B);
            self.emit_u8(Self::modrm(3, dst, src));
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_opt_rex(w, dst, 0, src);
            self.emit_u8(0x69);
            self.emit_u8(Self::modrm(3, dst, src));
            self.emit_u32(imm as u32);
        }
    }

    fn emit_shift_ri(&mut self, w: bool, ext: u8, dst: u8, imm: u8) {
        if imm == 0 {
            return;
        }
        self.emit_opt_rex(w, 0, 0, dst);
        if imm == 1 {
            self.emit_u8(0xD1);
            self.emit_u8(Self::modrm(3, ext, dst));
        } else {
            self.emit_u8(0xC1);
            self.emit_u8(Self::modrm(3, ext, dst));
            self.emit_u8(imm);
        }
    }

    fn emit_lea_rr(&mut self, w: bool, dst: u8, base: u8, idx: u8) {
        self.emit_opt_rex(w, dst, idx, base);
        self.emit_u8(0x8D);
        if (base & 7) == 4 || (base & 7) == 5 || (idx & 7) == 4 {
            // Fall back cleanly if RSP/RBP base encoding is tricky: mov + add
            let pop_len = if Self::rex(w, dst, idx, base) != 0x40 { 2 } else { 1 };
            let new_len = self.buf.len() - pop_len;
            self.buf.truncate(new_len);
            self.emit_mov_rr(w, dst, base);
            self.emit_alu_rr(w, 0x01, dst, idx);
        } else {
            self.emit_u8(Self::modrm(0, dst, 4));
            self.emit_u8(((idx & 7) << 3) | (base & 7));
        }
    }

    fn emit_lea_ri(&mut self, w: bool, dst: u8, base: u8, imm: i32) {
        if (base & 7) == 4 {
            self.emit_mov_rr(w, dst, base);
            self.emit_alu_ri32(w, 0, dst, imm);
            return;
        }
        self.emit_opt_rex(w, dst, 0, base);
        self.emit_u8(0x8D);
        if (-128..=127).contains(&imm) {
            self.emit_u8(Self::modrm(1, dst, base));
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(Self::modrm(2, dst, base));
            self.emit_u32(imm as u32);
        }
    }

    fn emit_lea_scale(&mut self, w: bool, dst: u8, src: u8, scale_bits: u8) {
        self.emit_opt_rex(w, dst, src, src);
        self.emit_u8(0x8D);
        if (src & 7) == 5 {
            self.emit_u8(Self::modrm(1, dst, 4));
            self.emit_u8((scale_bits << 6) | ((src & 7) << 3) | (src & 7));
            self.emit_u8(0);
        } else {
            self.emit_u8(Self::modrm(0, dst, 4));
            self.emit_u8((scale_bits << 6) | ((src & 7) << 3) | (src & 7));
        }
    }

    fn emit_cmov(&mut self, w: bool, cc: u8, dst: u8, src: u8) {
        self.emit_opt_rex(w, dst, 0, src);
        self.emit_u8(0x0F);
        self.emit_u8(cc);
        self.emit_u8(Self::modrm(3, dst, src));
    }

    fn emit_test_rr(&mut self, w: bool, a: u8, b: u8) {
        self.emit_opt_rex(w, b, 0, a);
        self.emit_u8(0x85);
        self.emit_u8(Self::modrm(3, b, a));
    }

    fn emit_sete_reg(&mut self, dst: u8) {
        if dst >= 4 {
            self.emit_u8(Self::rex(false, 0, 0, dst));
        }
        self.emit_u8(0x0F);
        self.emit_u8(0x94);
        self.emit_u8(0xC0 | (dst & 7));
        if dst >= 4 {
            self.emit_u8(Self::rex(false, dst, 0, dst));
        }
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_u8(0xC0 | ((dst & 7) << 3) | (dst & 7));
    }

    fn emit_jcc_placeholder(&mut self, opcode2: u8) -> usize {
        self.buf.extend_from_slice(&[0x0F, opcode2, 0, 0, 0, 0]);
        self.buf.len() - 4
    }

    fn emit_jmp_placeholder(&mut self) -> usize {
        self.buf.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        self.buf.len() - 4
    }

    fn patch_rel32(&mut self, patch_pos: usize) {
        let target = self.buf.len() as isize;
        let next_ip = (patch_pos + 4) as isize;
        let rel = (target - next_ip) as i32;
        self.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }

    fn emit_jump_to_block(&mut self, target: BlockId) {
        self.buf.push(0xE9);
        self.patches.push((self.buf.len(), target));
        self.emit_u32(0);
    }

    fn emit_jcc_to_block(&mut self, opcode2: u8, target: BlockId) {
        self.buf.extend_from_slice(&[0x0F, opcode2]);
        self.patches.push((self.buf.len(), target));
        self.emit_u32(0);
    }

    fn loc(&self, v: VReg) -> Loc {
        self.ra.locs[v.0 as usize]
    }

    fn emit_magic_div_rax(&mut self, m: u64, add: bool, s: u32) {
        if !add {
            self.buf.extend_from_slice(&[0x48, 0xB9]);
            self.emit_u64(m);
            self.buf.extend_from_slice(&[0x48, 0xF7, 0xE1]); // mul rcx
            self.buf.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
            if s > 0 {
                self.buf.extend_from_slice(&[0x48, 0xC1, 0xE8, s as u8]);
            }
        } else {
            self.buf.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
            self.buf.extend_from_slice(&[0x48, 0xBA]); // mov rdx, m
            self.emit_u64(m);
            self.buf.extend_from_slice(&[0x48, 0xF7, 0xE2]); // mul rdx
            self.buf.extend_from_slice(&[0x48, 0x29, 0xD1]); // sub rcx, rdx
            self.buf.extend_from_slice(&[0x48, 0xD1, 0xE9]); // shr rcx, 1
            self.buf.extend_from_slice(&[0x48, 0x01, 0xD1]); // add rcx, rdx
            if s > 1 {
                self.buf.extend_from_slice(&[0x48, 0xC1, 0xE9, (s - 1) as u8]);
            }
            self.buf.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx
        }
    }

    fn emit_inst(&mut self, inst: &SsaInst) -> Result<(), String> {
        match inst {
            SsaInst::Const { dst, val, width } => {
                let dloc = self.loc(*dst);
                match dloc {
                    Loc::Reg(r) => self.emit_mov_ri(r, *val, *width),
                    Loc::Spill(s) => {
                        self.emit_mov_ri(PHYS_R11, *val, *width);
                        self.emit_store_spill(s, PHYS_R11);
                    }
                }
            }
            SsaInst::Copy { dst, src } => {
                self.emit_mov_loc(self.loc(*dst), self.loc(*src));
            }
            SsaInst::BinOp {
                dst,
                op,
                lhs,
                rhs,
                width,
            } => {
                let w = *width == Width::W64;
                let dloc = self.loc(*dst);
                let lloc = self.loc(*lhs);
                let dreg = match dloc {
                    Loc::Reg(r) => r,
                    Loc::Spill(_) => PHYS_R11,
                };

                match (op, rhs) {
                    (BinOpKind::Add, Operand::Imm32(imm)) => {
                        if let Loc::Reg(lr) = lloc {
                            if dreg != lr && *imm != 0 {
                                self.emit_lea_ri(w, dreg, lr, *imm);
                            } else {
                                self.emit_mov_rr(w, dreg, lr);
                                if *imm != 0 {
                                    self.emit_alu_ri32(w, 0, dreg, *imm);
                                }
                            }
                        } else {
                            self.load_loc_to_reg(lloc, dreg);
                            if *imm != 0 {
                                self.emit_alu_ri32(w, 0, dreg, *imm);
                            }
                        }
                    }
                    (BinOpKind::Add, Operand::Reg(rv)) => {
                        let rloc = self.loc(*rv);
                        if let (Loc::Reg(lr), Loc::Reg(rr)) = (lloc, rloc) {
                            if dreg != lr && dreg != rr {
                                self.emit_lea_rr(w, dreg, lr, rr);
                            } else if dreg == lr {
                                self.emit_alu_rr(w, 0x01, dreg, rr);
                            } else {
                                self.emit_alu_rr(w, 0x01, dreg, lr);
                            }
                        } else if rloc == Loc::Reg(dreg) {
                            match lloc {
                                Loc::Reg(lr) => self.emit_alu_rr(w, 0x01, dreg, lr),
                                Loc::Spill(ss) => {
                                    self.emit_load_spill(PHYS_R11, ss);
                                    self.emit_alu_rr(w, 0x01, dreg, PHYS_R11);
                                }
                            }
                        } else if let Loc::Reg(rr) = rloc {
                            self.load_loc_to_reg(lloc, dreg);
                            self.emit_alu_rr(w, 0x01, dreg, rr);
                        } else {
                            let tmp = if dreg == PHYS_R11 { PHYS_RAX } else { PHYS_R11 };
                            let need_save = dreg == PHYS_R11;
                            if need_save {
                                self.emit_push(tmp);
                            }
                            self.load_loc_to_reg(lloc, dreg);
                            self.load_loc_to_reg(rloc, tmp);
                            self.emit_alu_rr(w, 0x01, dreg, tmp);
                            if need_save {
                                self.emit_pop(tmp);
                            }
                        }
                    }
                    (BinOpKind::Sub, _) => {
                        let rhs_imm = match rhs {
                            Operand::Imm32(imm) => Some(*imm),
                            Operand::Reg(_) => None,
                        };
                        if rhs_imm == Some(0) {
                            self.load_loc_to_reg(lloc, dreg);
                        } else {
                            let push_tmp = dreg == PHYS_R11;
                            let rtmp = if dreg == PHYS_R11 { PHYS_RAX } else { PHYS_R11 };
                            // We need a zero register != dreg
                            let zreg = if dreg == PHYS_RAX { PHYS_RCX } else { PHYS_RAX };
                            if let Operand::Reg(rv) = rhs {
                                let rloc = self.loc(*rv);
                                match rloc {
                                    Loc::Reg(rr) if rr != dreg => {
                                        self.load_loc_to_reg(lloc, dreg);
                                        if zreg == rr {
                                            let z2 = if dreg != PHYS_R9 && rr != PHYS_R9 {
                                                PHYS_R9
                                            } else {
                                                PHYS_RDX
                                            };
                                            self.emit_push(z2);
                                            self.emit_mov_ri(z2, 0, Width::W32);
                                            self.emit_alu_rr(w, 0x29, dreg, rr);
                                            self.emit_cmov(w, 0x42, dreg, z2);
                                            self.emit_pop(z2);
                                        } else {
                                            self.emit_push(zreg);
                                            self.emit_mov_ri(zreg, 0, Width::W32);
                                            self.emit_alu_rr(w, 0x29, dreg, rr);
                                            self.emit_cmov(w, 0x42, dreg, zreg);
                                            self.emit_pop(zreg);
                                        }
                                    }
                                    _ => {
                                        if push_tmp {
                                            self.emit_push(rtmp);
                                        }
                                        self.emit_parallel_copies(&[
                                            (Loc::Reg(dreg), lloc),
                                            (Loc::Reg(rtmp), rloc),
                                        ]);
                                        let z2 = if dreg != PHYS_RAX && rtmp != PHYS_RAX {
                                            PHYS_RAX
                                        } else if dreg != PHYS_RCX && rtmp != PHYS_RCX {
                                            PHYS_RCX
                                        } else {
                                            PHYS_RDX
                                        };
                                        self.emit_push(z2);
                                        self.emit_mov_ri(z2, 0, Width::W32);
                                        self.emit_alu_rr(w, 0x29, dreg, rtmp);
                                        self.emit_cmov(w, 0x42, dreg, z2);
                                        self.emit_pop(z2);
                                        if push_tmp {
                                            self.emit_pop(rtmp);
                                        }
                                    }
                                }
                            } else if let Some(imm) = rhs_imm {
                                self.load_loc_to_reg(lloc, dreg);
                                self.emit_push(zreg);
                                self.emit_mov_ri(zreg, 0, Width::W32);
                                self.emit_alu_ri32(w, 5, dreg, imm);
                                self.emit_cmov(w, 0x42, dreg, zreg);
                                self.emit_pop(zreg);
                            }
                        }
                    }
                    (BinOpKind::Mul, Operand::Imm32(imm)) => {
                        let n = *imm as u64;
                        if n == 0 {
                            self.emit_mov_ri(dreg, 0, Width::W32);
                        } else if n == 1 {
                            self.load_loc_to_reg(lloc, dreg);
                        } else if n.is_power_of_two() {
                            self.load_loc_to_reg(lloc, dreg);
                            self.emit_shift_ri(w, 4, dreg, n.trailing_zeros() as u8);
                        } else if let Loc::Reg(lr) = lloc {
                            match n {
                                3 => self.emit_lea_scale(w, dreg, lr, 1),
                                5 => self.emit_lea_scale(w, dreg, lr, 2),
                                9 => self.emit_lea_scale(w, dreg, lr, 3),
                                _ => self.emit_imul_rri32(w, dreg, lr, *imm),
                            }
                        } else {
                            self.load_loc_to_reg(lloc, dreg);
                            match n {
                                3 => self.emit_lea_scale(w, dreg, dreg, 1),
                                5 => self.emit_lea_scale(w, dreg, dreg, 2),
                                9 => self.emit_lea_scale(w, dreg, dreg, 3),
                                _ => self.emit_imul_rri32(w, dreg, dreg, *imm),
                            }
                        }
                    }
                    (BinOpKind::Mul, Operand::Reg(rv)) => {
                        let rloc = self.loc(*rv);
                        if lloc == Loc::Reg(dreg) {
                            match rloc {
                                Loc::Reg(rr) => self.emit_imul_rr(w, dreg, rr),
                                Loc::Spill(ss) => {
                                    self.emit_load_spill(PHYS_R11, ss);
                                    self.emit_imul_rr(w, dreg, PHYS_R11);
                                }
                            }
                        } else if rloc == Loc::Reg(dreg) {
                            match lloc {
                                Loc::Reg(lr) => self.emit_imul_rr(w, dreg, lr),
                                Loc::Spill(ss) => {
                                    self.emit_load_spill(PHYS_R11, ss);
                                    self.emit_imul_rr(w, dreg, PHYS_R11);
                                }
                            }
                        } else {
                            let need_save = dreg == PHYS_R11;
                            let tmp = if need_save { PHYS_RAX } else { PHYS_R11 };
                            if let Loc::Reg(rr) = rloc {
                                self.load_loc_to_reg(lloc, dreg);
                                self.emit_imul_rr(w, dreg, rr);
                            } else {
                                if need_save {
                                    self.emit_push(tmp);
                                }
                                self.load_loc_to_reg(lloc, dreg);
                                self.load_loc_to_reg(rloc, tmp);
                                self.emit_imul_rr(w, dreg, tmp);
                                if need_save {
                                    self.emit_pop(tmp);
                                }
                            }
                        }
                    }
                    (BinOpKind::Band | BinOpKind::Bor, Operand::Imm32(imm)) => {
                        let ext = if *op == BinOpKind::Band { 4 } else { 1 };
                        self.load_loc_to_reg(lloc, dreg);
                        self.emit_alu_ri32(w, ext, dreg, *imm);
                    }
                    (BinOpKind::Band | BinOpKind::Bor, Operand::Reg(rv)) => {
                        let opc = if *op == BinOpKind::Band { 0x21 } else { 0x09 };
                        let rloc = self.loc(*rv);
                        if lloc == Loc::Reg(dreg) {
                            match rloc {
                                Loc::Reg(rr) => self.emit_alu_rr(w, opc, dreg, rr),
                                Loc::Spill(ss) => {
                                    self.emit_load_spill(PHYS_R11, ss);
                                    self.emit_alu_rr(w, opc, dreg, PHYS_R11);
                                }
                            }
                        } else if rloc == Loc::Reg(dreg) {
                            match lloc {
                                Loc::Reg(lr) => self.emit_alu_rr(w, opc, dreg, lr),
                                Loc::Spill(ss) => {
                                    self.emit_load_spill(PHYS_R11, ss);
                                    self.emit_alu_rr(w, opc, dreg, PHYS_R11);
                                }
                            }
                        } else if rloc == Loc::Reg(dreg) {
                            match lloc {
                                Loc::Reg(lr) => self.emit_alu_rr(w, 0x01, dreg, lr),
                                Loc::Spill(ss) => {
                                    self.emit_load_spill(PHYS_R11, ss);
                                    self.emit_alu_rr(w, 0x01, dreg, PHYS_R11);
                                }
                            }
                        } else if let Loc::Reg(rr) = rloc {
                            self.load_loc_to_reg(lloc, dreg);
                            self.emit_alu_rr(w, opc, dreg, rr);
                        } else {
                            let need_save = dreg == PHYS_R11;
                            let tmp = if need_save { PHYS_RAX } else { PHYS_R11 };
                            if need_save {
                                self.emit_push(tmp);
                            }
                            self.load_loc_to_reg(lloc, dreg);
                            self.load_loc_to_reg(rloc, tmp);
                            self.emit_alu_rr(w, opc, dreg, tmp);
                            if need_save {
                                self.emit_pop(tmp);
                            }
                        }
                    }
                    (BinOpKind::Shr, Operand::Imm32(imm)) => {
                        if (!w && *imm >= 32) || *imm >= 64 {
                            self.emit_mov_ri(dreg, 0, Width::W32);
                        } else {
                            self.load_loc_to_reg(lloc, dreg);
                            self.emit_shift_ri(w, 5, dreg, *imm as u8);
                        }
                    }
                    (BinOpKind::Shr, Operand::Reg(rv)) => {
                        let rloc = self.loc(*rv);
                        // Clobbers rax, rcx (regalloc avoided them for live vals across this pos)
                        self.emit_parallel_copies(&[
                            (Loc::Reg(PHYS_RAX), lloc),
                            (Loc::Reg(PHYS_RCX), rloc),
                        ]);
                        self.buf.extend_from_slice(&[0x48, 0x83, 0xF9, 0x40]); // cmp rcx, 64
                        let do_shr = self.emit_jcc_placeholder(0x82); // jb
                        self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                        let done = self.emit_jmp_placeholder();
                        self.patch_rel32(do_shr);
                        self.emit_opt_rex(w, 0, 0, PHYS_RAX);
                        self.buf.extend_from_slice(&[0xD3, 0xE8]); // shr rax/eax, cl
                        self.patch_rel32(done);
                        self.emit_mov_rr(true, dreg, PHYS_RAX);
                    }
                    (BinOpKind::Eq, Operand::Imm32(imm)) => {
                        self.load_loc_to_reg(lloc, dreg);
                        self.emit_alu_ri32(w, 7, dreg, *imm);
                        self.emit_sete_reg(dreg);
                    }
                    (BinOpKind::Eq, Operand::Reg(rv)) => {
                        let rloc = self.loc(*rv);
                        if let Loc::Reg(rr) = rloc {
                            if rr != dreg {
                                self.load_loc_to_reg(lloc, dreg);
                                self.emit_alu_rr(w, 0x39, dreg, rr);
                            } else {
                                self.load_loc_to_reg(lloc, PHYS_R11);
                                self.emit_alu_rr(w, 0x39, PHYS_R11, rr);
                            }
                        } else {
                            let need_save = dreg == PHYS_R11;
                            let tmp = if need_save { PHYS_RAX } else { PHYS_R11 };
                            if need_save {
                                self.emit_push(tmp);
                            }
                            self.load_loc_to_reg(lloc, dreg);
                            self.load_loc_to_reg(rloc, tmp);
                            self.emit_alu_rr(w, 0x39, dreg, tmp);
                            if need_save {
                                self.emit_pop(tmp);
                            }
                        }
                        self.emit_sete_reg(dreg);
                    }
                }
                if let Loc::Spill(s) = dloc {
                    self.emit_store_spill(s, dreg);
                }
            }
            SsaInst::UnaryOp { dst, op, src, width } => {
                let dloc = self.loc(*dst);
                let sloc = self.loc(*src);
                match op {
                    UnaryOpKind::Copy => self.emit_mov_loc(dloc, sloc),
                    UnaryOpKind::Bit63Zero => {
                        let _ = width;
                        let dreg = match dloc {
                            Loc::Reg(r) => r,
                            Loc::Spill(_) => PHYS_R11,
                        };
                        self.load_loc_to_reg(sloc, dreg);
                        self.emit_shift_ri(true, 5, dreg, 63);
                        self.emit_alu_ri32(false, 6, dreg, 1); // xor r32, 1
                        if let Loc::Spill(s) = dloc {
                            self.emit_store_spill(s, dreg);
                        }
                    }
                }
            }
            SsaInst::DivMod {
                dst,
                is_mod,
                lhs,
                rhs,
                width,
            } => {
                let w = *width == Width::W64;
                let dloc = self.loc(*dst);
                let lloc = self.loc(*lhs);
                let dreg = match dloc {
                    Loc::Reg(r) => r,
                    Loc::Spill(_) => PHYS_R11,
                };

                if let Operand::Imm32(d) = rhs {
                    let du = *d as u64;
                    if du == 0 || (*is_mod && du == 1) {
                        self.emit_mov_ri(dreg, 0, Width::W32);
                        self.store_reg_to_loc(dreg, dloc);
                        return Ok(());
                    }
                    if !*is_mod && du == 1 {
                        self.emit_mov_loc(dloc, lloc);
                        return Ok(());
                    }
                    if du.is_power_of_two() {
                        self.load_loc_to_reg(lloc, dreg);
                        if *is_mod {
                            self.emit_alu_ri32(w, 4, dreg, (du - 1) as i32);
                        } else {
                            self.emit_shift_ri(w, 5, dreg, du.trailing_zeros() as u8);
                        }
                        self.store_reg_to_loc(dreg, dloc);
                        return Ok(());
                    }
                    if let Some((m, add, s)) = magic_u64(du) {
                        self.load_loc_to_reg(lloc, PHYS_RAX);
                        if *is_mod {
                            self.buf.extend_from_slice(&[0x49, 0x89, 0xC1]); // mov r9, rax
                        }
                        self.emit_magic_div_rax(m, add, s);
                        if *is_mod {
                            self.emit_mov_ri(PHYS_RCX, du, Width::W32);
                            self.buf.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
                            self.buf.extend_from_slice(&[0x49, 0x29, 0xC1]); // sub r9, rax
                            self.emit_mov_rr(true, dreg, PHYS_R9);
                        } else {
                            self.emit_mov_rr(true, dreg, PHYS_RAX);
                        }
                        self.store_reg_to_loc(dreg, dloc);
                        return Ok(());
                    }
                }

                // Dynamic divisor: 32-bit `div ecx` when Width::W32, 64-bit `div rcx` when Width::W64
                let rloc = match rhs {
                    Operand::Reg(rv) => self.loc(*rv),
                    Operand::Imm32(imm) => {
                        self.emit_mov_ri(PHYS_RCX, *imm as u64, Width::W32);
                        Loc::Reg(PHYS_RCX)
                    }
                };
                if rloc == Loc::Reg(PHYS_RAX) && lloc == Loc::Reg(PHYS_RCX) {
                    self.buf.extend_from_slice(&[0x48, 0x91]); // xchg rax, rcx
                } else if rloc == Loc::Reg(PHYS_RAX) {
                    self.emit_mov_rr(true, PHYS_RCX, PHYS_RAX);
                    self.load_loc_to_reg(lloc, PHYS_RAX);
                } else {
                    self.load_loc_to_reg(lloc, PHYS_RAX);
                    self.load_loc_to_reg(rloc, PHYS_RCX);
                }
                self.emit_test_rr(w, PHYS_RCX, PHYS_RCX);
                let dz = self.emit_jcc_placeholder(0x84); // jz
                self.buf.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
                if w {
                    self.buf.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx
                } else {
                    self.buf.extend_from_slice(&[0xF7, 0xF1]); // div ecx
                }
                if *is_mod {
                    self.emit_mov_rr(w, PHYS_RAX, PHYS_RDX);
                }
                let done = self.emit_jmp_placeholder();
                self.patch_rel32(dz);
                self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                self.patch_rel32(done);
                self.store_reg_to_loc(PHYS_RAX, dloc);
            }
            SsaInst::Select {
                dst,
                cc,
                lhs,
                rhs,
                t_val,
                f_val,
                width,
            } => {
                let w = *width == Width::W64;
                let dloc = self.loc(*dst);
                let dreg = match dloc {
                    Loc::Reg(r) => r,
                    Loc::Spill(_) => PHYS_R11,
                };
                let lloc = self.loc(*lhs);
                let tloc = self.loc(*t_val);
                let floc = self.loc(*f_val);

                // 1. Move f_val into dreg ONLY if it doesn't clobber lhs/rhs! Or load lhs/rhs into r11/tmp and cmp BEFORE moving f_val!
                // Wait: cmp only sets FLAGS, and `mov` does NOT touch flags!
                // So compute `cmp` FIRST using lloc/rhs, THEN move `f_val` into `dreg`, move `t_val` into `treg`, `cmovcc dreg, treg`!
                match rhs {
                    Operand::Imm32(imm) => {
                        if let Loc::Reg(lr) = lloc {
                            if *imm == 0 {
                                self.emit_test_rr(w, lr, lr);
                            } else {
                                self.emit_alu_ri32(w, 7, lr, *imm);
                            }
                        } else {
                            self.load_loc_to_reg(lloc, PHYS_R11);
                            if *imm == 0 {
                                self.emit_test_rr(w, PHYS_R11, PHYS_R11);
                            } else {
                                self.emit_alu_ri32(w, 7, PHYS_R11, *imm);
                            }
                        }
                    }
                    Operand::Reg(rv) => {
                        let rloc = self.loc(*rv);
                        match (lloc, rloc) {
                            (Loc::Reg(lr), Loc::Reg(rr)) => self.emit_alu_rr(w, 0x39, lr, rr),
                            (Loc::Reg(lr), Loc::Spill(ss)) => {
                                self.emit_load_spill(PHYS_R11, ss);
                                self.emit_alu_rr(w, 0x39, lr, PHYS_R11);
                            }
                            (Loc::Spill(ss), Loc::Reg(rr)) => {
                                self.emit_load_spill(PHYS_R11, ss);
                                self.emit_alu_rr(w, 0x39, PHYS_R11, rr);
                            }
                            (Loc::Spill(s1), Loc::Spill(s2)) => {
                                self.emit_push(PHYS_RAX);
                                self.emit_load_spill(PHYS_R11, s1);
                                self.emit_load_spill(PHYS_RAX, s2);
                                self.emit_alu_rr(w, 0x39, PHYS_R11, PHYS_RAX);
                                self.emit_pop(PHYS_RAX);
                            }
                        }
                    }
                }
                // `mov` preserves flags!
                let cmov_op = match cc {
                    CmpKind::Eq => 0x44, // cmove
                    CmpKind::Ne => 0x45, // cmovne
                };
                // Be careful if `tloc == Loc::Reg(dreg)`: load `t_val` to `PHYS_R11` first if `dreg != PHYS_R11`
                if dreg == PHYS_R11 {
                    let treg = PHYS_RAX;
                    self.emit_push(treg);
                    self.emit_parallel_copies(&[
                        (Loc::Reg(treg), tloc),
                        (Loc::Reg(dreg), floc),
                    ]);
                    self.emit_cmov(w, cmov_op, dreg, treg);
                    self.emit_pop(treg);
                } else {
                    match tloc {
                        Loc::Reg(tr) if tr != dreg => {
                            self.load_loc_to_reg(floc, dreg);
                            self.emit_cmov(w, cmov_op, dreg, tr);
                        }
                        _ => {
                            self.load_loc_to_reg(tloc, PHYS_R11);
                            self.load_loc_to_reg(floc, dreg);
                            self.emit_cmov(w, cmov_op, dreg, PHYS_R11);
                        }
                    }
                }
                self.store_reg_to_loc(dreg, dloc);
            }
            SsaInst::LoadMem { dst, addr } => {
                let dloc = self.loc(*dst);
                let dreg = match dloc {
                    Loc::Reg(r) => r,
                    Loc::Spill(_) => PHYS_R11,
                };
                match *addr {
                    MemAddr::Const {
                        space: MemSpace::Mem,
                        slot,
                    } => {
                        let disp = (slot & 255) * 8;
                        self.emit_u8(Self::rex(true, dreg, 0, PHYS_R15));
                        self.emit_u8(0x8B);
                        self.emit_u8(0x87 | ((dreg & 7) << 3));
                        self.emit_u32(disp);
                    }
                    MemAddr::Const {
                        space: MemSpace::Arena,
                        slot,
                    } => {
                        let disp = (slot & 0xFFFFF) * 8;
                        self.emit_u8(Self::rex(true, dreg, 0, PHYS_R13));
                        self.emit_u8(0x8B);
                        self.emit_u8(0x85 | ((dreg & 7) << 3));
                        self.emit_u32(disp);
                    }
                    MemAddr::Indexed {
                        space: MemSpace::Mem,
                        idx,
                    } => {
                        self.load_loc_to_reg(self.loc(idx), PHYS_R11);
                        self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0x00, 0x00, 0x00]); // and r11d, 255
                        self.emit_u8(Self::rex(true, dreg, PHYS_R11, PHYS_R15));
                        self.emit_u8(0x8B);
                        self.emit_u8(Self::modrm(0, dreg, 4));
                        self.emit_u8((3 << 6) | ((PHYS_R11 & 7) << 3) | (PHYS_R15 & 7));
                    }
                    MemAddr::Indexed {
                        space: MemSpace::Arena,
                        idx,
                    } => {
                        self.load_loc_to_reg(self.loc(idx), PHYS_R11);
                        self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0xFF, 0x0F, 0x00]); // and r11d, 0xFFFFF
                        self.emit_u8(Self::rex(true, dreg, PHYS_R11, PHYS_R13));
                        self.emit_u8(0x8B);
                        self.emit_u8(Self::modrm(1, dreg, 4));
                        self.emit_u8((3 << 6) | ((PHYS_R11 & 7) << 3) | (PHYS_R13 & 7));
                        self.emit_u8(0);
                    }
                    MemAddr::Const {
                        space: MemSpace::ArenaByte,
                        slot,
                    } => {
                        let disp = slot & 0x7F_FFFF;
                        self.emit_u8(Self::rex(false, dreg, 0, PHYS_R13));
                        self.emit_u8(0x0F);
                        self.emit_u8(0xB6);
                        self.emit_u8(0x85 | ((dreg & 7) << 3));
                        self.emit_u32(disp);
                    }
                    MemAddr::Indexed {
                        space: MemSpace::ArenaByte,
                        idx,
                    } => {
                        self.load_loc_to_reg(self.loc(idx), PHYS_R11);
                        self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0xFF, 0x7F, 0x00]); // and r11d, 0x7FFFFF
                        self.emit_u8(Self::rex(false, dreg, PHYS_R11, PHYS_R13));
                        self.emit_u8(0x0F);
                        self.emit_u8(0xB6);
                        self.emit_u8(Self::modrm(1, dreg, 4));
                        self.emit_u8(((PHYS_R11 & 7) << 3) | (PHYS_R13 & 7));
                        self.emit_u8(0);
                    }
                }
                self.store_reg_to_loc(dreg, dloc);
            }
            SsaInst::StoreMem { addr, val } => {
                let vloc = self.loc(*val);
                let vreg = match vloc {
                    Loc::Reg(r) => r,
                    Loc::Spill(s) => {
                        self.emit_load_spill(PHYS_R11, s);
                        PHYS_R11
                    }
                };
                match *addr {
                    MemAddr::Const {
                        space: MemSpace::Mem,
                        slot,
                    } => {
                        let disp = (slot & 255) * 8;
                        self.emit_u8(Self::rex(true, vreg, 0, PHYS_R15));
                        self.emit_u8(0x89);
                        self.emit_u8(0x87 | ((vreg & 7) << 3));
                        self.emit_u32(disp);
                    }
                    MemAddr::Const {
                        space: MemSpace::Arena,
                        slot,
                    } => {
                        let disp = (slot & 0xFFFFF) * 8;
                        self.emit_u8(Self::rex(true, vreg, 0, PHYS_R13));
                        self.emit_u8(0x89);
                        self.emit_u8(0x85 | ((vreg & 7) << 3));
                        self.emit_u32(disp);
                    }
                    MemAddr::Indexed {
                        space: MemSpace::Mem,
                        idx,
                    } => {
                        let iloc = self.loc(idx);
                        if let Loc::Spill(vs) = vloc {
                            self.load_loc_to_reg(iloc, PHYS_R11);
                            self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0x00, 0x00, 0x00]);
                            self.emit_push(PHYS_RAX);
                            self.emit_load_spill(PHYS_RAX, vs);
                            self.buf.extend_from_slice(&[0x4B, 0x89, 0x04, 0xDF]); // mov [r15 + r11*8], rax
                            self.emit_pop(PHYS_RAX);
                        } else {
                            self.load_loc_to_reg(iloc, PHYS_R11);
                            self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0x00, 0x00, 0x00]);
                            self.emit_u8(Self::rex(true, vreg, PHYS_R11, PHYS_R15));
                            self.emit_u8(0x89);
                            self.emit_u8(Self::modrm(0, vreg, 4));
                            self.emit_u8((3 << 6) | ((PHYS_R11 & 7) << 3) | (PHYS_R15 & 7));
                        }
                    }
                    MemAddr::Indexed {
                        space: MemSpace::Arena,
                        idx,
                    } => {
                        let iloc = self.loc(idx);
                        if let Loc::Spill(vs) = vloc {
                            self.load_loc_to_reg(iloc, PHYS_R11);
                            self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0xFF, 0x0F, 0x00]);
                            self.emit_push(PHYS_RAX);
                            self.emit_load_spill(PHYS_RAX, vs);
                            self.buf.extend_from_slice(&[0x4B, 0x89, 0x44, 0xDD, 0x00]); // mov [r13 + r11*8 + 0], rax
                            self.emit_pop(PHYS_RAX);
                        } else {
                            self.load_loc_to_reg(iloc, PHYS_R11);
                            self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0xFF, 0x0F, 0x00]);
                            self.emit_u8(Self::rex(true, vreg, PHYS_R11, PHYS_R13));
                            self.emit_u8(0x89);
                            self.emit_u8(Self::modrm(1, vreg, 4));
                            self.emit_u8((3 << 6) | ((PHYS_R11 & 7) << 3) | (PHYS_R13 & 7));
                            self.emit_u8(0);
                        }
                    }
                    MemAddr::Const {
                        space: MemSpace::ArenaByte,
                        slot,
                    } => {
                        let disp = slot & 0x7F_FFFF;
                        self.emit_u8(Self::rex(false, vreg, 0, PHYS_R13));
                        self.emit_u8(0x88);
                        self.emit_u8(0x85 | ((vreg & 7) << 3));
                        self.emit_u32(disp);
                    }
                    MemAddr::Indexed {
                        space: MemSpace::ArenaByte,
                        idx,
                    } => {
                        let iloc = self.loc(idx);
                        if let Loc::Spill(vs) = vloc {
                            self.load_loc_to_reg(iloc, PHYS_R11);
                            self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0xFF, 0x7F, 0x00]);
                            self.emit_push(PHYS_RAX);
                            self.emit_load_spill(PHYS_RAX, vs);
                            self.buf.extend_from_slice(&[0x43, 0x88, 0x44, 0x1D, 0x00]); // mov byte [r13 + r11 + 0], al
                            self.emit_pop(PHYS_RAX);
                        } else {
                            self.load_loc_to_reg(iloc, PHYS_R11);
                            self.buf.extend_from_slice(&[0x41, 0x81, 0xE3, 0xFF, 0xFF, 0x7F, 0x00]);
                            self.emit_u8(Self::rex(false, vreg, PHYS_R11, PHYS_R13));
                            self.emit_u8(0x88);
                            self.emit_u8(Self::modrm(1, vreg, 4));
                            self.emit_u8(((PHYS_R11 & 7) << 3) | (PHYS_R13 & 7));
                            self.emit_u8(0);
                        }
                    }
                }
            }
            SsaInst::Call { dst, target, arg } => {
                match target {
                    CallTarget::Emit(ch) => {
                        let av = arg.unwrap();
                        self.load_loc_to_reg(self.loc(av), crate::regalloc::PHYS_R8);
                        self.buf.extend_from_slice(&[0x49, 0x8B, 0x0C, 0x24]); // mov rcx, [r12]
                        self.emit_mov_ri(PHYS_RDX, *ch, Width::W64);
                        self.buf.extend_from_slice(&[0x41, 0xFF, 0x54, 0x24, 0x10]); // call [r12 + 16]
                    }
                    CallTarget::Recv(ch) => {
                        self.buf.extend_from_slice(&[0x49, 0x8B, 0x0C, 0x24]); // mov rcx, [r12]
                        self.emit_mov_ri(PHYS_RDX, *ch, Width::W64);
                        self.buf.extend_from_slice(&[0x41, 0xFF, 0x54, 0x24, 0x18]); // call [r12 + 24]
                    }
                }
                self.store_reg_to_loc(PHYS_RAX, self.loc(*dst));
            }
            SsaInst::MemDot {
                dst,
                count,
                w_base,
                x_base,
            } => {
                let mut helper = X64Asm::new(Vec::new());
                helper.emit_dot_pub(*count, *w_base, *x_base);
                self.buf.extend_from_slice(&helper.buf);
                self.store_reg_to_loc(PHYS_RAX, self.loc(*dst));
            }
            SsaInst::ArenaDot { dst, n, wb, xb } => {
                let mut helper = X64Asm::new(Vec::new());
                let nloc = self.loc(*n);
                let wloc = self.loc(*wb);
                let xloc = self.loc(*xb);
                self.emit_parallel_copies(&[
                    (Loc::Reg(PHYS_RCX), nloc),
                    (Loc::Reg(PHYS_R9), wloc),
                    (Loc::Reg(crate::regalloc::PHYS_R10), xloc),
                ]);
                helper.emit_arena_dot_regs_pub();
                self.buf.extend_from_slice(&helper.buf);
                self.store_reg_to_loc(PHYS_RAX, self.loc(*dst));
            }
        }
        Ok(())
    }

    fn emit_block_edge(&mut self, target: BlockId, args: &[VReg]) {
        let params = &self.func.blocks[target.0 as usize].params;
        if !params.is_empty() {
            let pairs: Vec<(Loc, Loc)> = params
                .iter()
                .zip(args.iter())
                .map(|(&p, &a)| (self.loc(p), self.loc(a)))
                .collect();
            self.emit_parallel_copies(&pairs);
        }
    }

    fn emit_term(&mut self, cur_rpo_idx: usize, term: &Terminator) {
        let next_bid = self.ra.rpo_order.get(cur_rpo_idx + 1).copied();
        match term {
            Terminator::Jump { target, args } => {
                self.emit_block_edge(*target, args);
                if next_bid != Some(*target) {
                    self.emit_jump_to_block(*target);
                }
            }
            Terminator::BranchIf {
                cc,
                lhs,
                rhs,
                width,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let w = *width == Width::W64;
                let lloc = self.loc(*lhs);
                match rhs {
                    Operand::Imm32(imm) => {
                        if let Loc::Reg(lr) = lloc {
                            if *imm == 0 {
                                self.emit_test_rr(w, lr, lr);
                            } else {
                                self.emit_alu_ri32(w, 7, lr, *imm);
                            }
                        } else {
                            self.load_loc_to_reg(lloc, PHYS_R11);
                            if *imm == 0 {
                                self.emit_test_rr(w, PHYS_R11, PHYS_R11);
                            } else {
                                self.emit_alu_ri32(w, 7, PHYS_R11, *imm);
                            }
                        }
                    }
                    Operand::Reg(rv) => {
                        let rloc = self.loc(*rv);
                        match (lloc, rloc) {
                            (Loc::Reg(lr), Loc::Reg(rr)) => self.emit_alu_rr(w, 0x39, lr, rr),
                            (Loc::Reg(lr), Loc::Spill(ss)) => {
                                self.emit_load_spill(PHYS_R11, ss);
                                self.emit_alu_rr(w, 0x39, lr, PHYS_R11);
                            }
                            (Loc::Spill(ss), Loc::Reg(rr)) => {
                                self.emit_load_spill(PHYS_R11, ss);
                                self.emit_alu_rr(w, 0x39, PHYS_R11, rr);
                            }
                            (Loc::Spill(s1), Loc::Spill(s2)) => {
                                self.emit_push(PHYS_RAX);
                                self.emit_load_spill(PHYS_R11, s1);
                                self.emit_load_spill(PHYS_RAX, s2);
                                self.emit_alu_rr(w, 0x39, PHYS_R11, PHYS_RAX);
                                self.emit_pop(PHYS_RAX);
                            }
                        }
                    }
                }
                let jcc_op = match cc {
                    CmpKind::Eq => 0x84, // je
                    CmpKind::Ne => 0x85, // jne
                };
                if then_args.is_empty() {
                    self.emit_jcc_to_block(jcc_op, *then_bb);
                    self.emit_block_edge(*else_bb, else_args);
                    if next_bid != Some(*else_bb) {
                        self.emit_jump_to_block(*else_bb);
                    }
                } else {
                    let then_p = self.emit_jcc_placeholder(jcc_op);
                    self.emit_block_edge(*else_bb, else_args);
                    self.emit_jump_to_block(*else_bb);
                    self.patch_rel32(then_p);
                    self.emit_block_edge(*then_bb, then_args);
                    if next_bid != Some(*then_bb) {
                        self.emit_jump_to_block(*then_bb);
                    }
                }
            }
            Terminator::Ret(v) => {
                self.load_loc_to_reg(self.loc(*v), PHYS_RAX);
                // Epilogue will follow or jump to epilogue; for simplicity emit epilogue inline!
                self.emit_epilogue();
            }
        }
    }

    fn emit_epilogue(&mut self) {
        if self.frame_size > 0 {
            if self.frame_size <= 127 {
                self.buf.extend_from_slice(&[0x48, 0x83, 0xC4, self.frame_size as u8]);
            } else {
                self.buf.extend_from_slice(&[0x48, 0x81, 0xC4]);
                self.emit_u32(self.frame_size);
            }
        }
        let mut pushed = self.ra.used_callee_saved.clone();
        if self.ra.reserve_r12_vtable && !pushed.contains(&PHYS_R12) {
            pushed.push(PHYS_R12);
        }
        if self.ra.reserve_r13_arena && !pushed.contains(&PHYS_R13) {
            pushed.push(PHYS_R13);
        }
        if self.ra.reserve_r15_mem && !pushed.contains(&PHYS_R15) {
            pushed.push(PHYS_R15);
        }
        pushed.sort_unstable();
        for &r in pushed.iter().rev() {
            if r >= 8 {
                self.emit_u8(0x41);
            }
            self.emit_u8(0x58 + (r & 7));
        }
        self.emit_u8(0xC3);
    }
}

pub fn compile_to_bytes_ssa(expr: &Expr) -> Result<Vec<u8>, String> {
    compile_to_bytes_ssa_stats(expr).map(|(b, _, _)| b)
}

pub fn ssa_codegen_stats(expr: &Expr) -> Result<(usize, usize, usize), String> {
    compile_to_bytes_ssa_stats(expr).map(|(b, spills, w32)| (b.len(), spills, w32))
}

fn count_w32_insts(func: &SsaFunc) -> usize {
    let mut cnt = 0usize;
    for bb in &func.blocks {
        for inst in &bb.insts {
            let is_w32 = match inst {
                SsaInst::Const { width, .. }
                | SsaInst::BinOp { width, .. }
                | SsaInst::UnaryOp { width, .. }
                | SsaInst::DivMod { width, .. }
                | SsaInst::Select { width, .. } => *width == Width::W32,
                _ => false,
            };
            if is_w32 {
                cnt += 1;
            }
        }
    }
    cnt
}

pub fn compile_to_bytes_ssa_stats(expr: &Expr) -> Result<(Vec<u8>, usize, usize), String> {
    let mut func = lower_to_ssa(expr)?;
    optimize_ssa(&mut func);
    let w32_cnt = count_w32_insts(&func);
    let ra = allocate_registers(&func);
    verify_allocation(&func, &ra)
        .map_err(|e| format!("register allocation verification failed: {e}"))?;

    let mut pushed = ra.used_callee_saved.clone();
    if ra.reserve_r12_vtable && !pushed.contains(&PHYS_R12) {
        pushed.push(PHYS_R12);
    }
    if ra.reserve_r13_arena && !pushed.contains(&PHYS_R13) {
        pushed.push(PHYS_R13);
    }
    if ra.reserve_r15_mem && !pushed.contains(&PHYS_R15) {
        pushed.push(PHYS_R15);
    }
    pushed.sort_unstable();

    let need_frame = ra.num_spills > 0 || func.has_calls;
    let frame_size = if need_frame {
        let spill_bytes = (ra.num_spills as usize) * 8;
        let align_extra = if (pushed.len() % 2) == 0 { 8 } else { 0 };
        (32 + ((spill_bytes + 15) & !15) + align_extra) as u32
    } else {
        0
    };

    let mut em = SsaEmitter {
        buf: Vec::with_capacity(256),
        ra: &ra,
        func: &func,
        bb_offsets: vec![0; func.blocks.len()],
        patches: Vec::new(),
        rsp_adjust: 0,
        frame_size,
    };

    // Prologue
    for &r in &pushed {
        if r >= 8 {
            em.emit_u8(0x41);
        }
        em.emit_u8(0x50 + (r & 7));
    }
    if frame_size > 0 {
        if frame_size <= 127 {
            em.buf.extend_from_slice(&[0x48, 0x83, 0xEC, frame_size as u8]);
        } else {
            em.buf.extend_from_slice(&[0x48, 0x81, 0xEC]);
            em.emit_u32(frame_size);
        }
    }

    // Move rdx (vtable) / load mem / load arena BEFORE moving rcx (arg0) in case arg0 is rdx
    if ra.reserve_r12_vtable {
        em.emit_mov_rr(true, PHYS_R12, PHYS_RDX);
    }
    if ra.reserve_r15_mem {
        em.buf.extend_from_slice(&[0x4C, 0x8B, 0x7A, 0x08]); // mov r15, [rdx + 8]
    }
    if ra.reserve_r13_arena {
        em.buf.extend_from_slice(&[0x4C, 0x8B, 0x6A, 0x20]); // mov r13, [rdx + 32]
    }
    if let Some(arg0) = func.entry_arg0 {
        let al = em.loc(arg0);
        if al != Loc::Reg(PHYS_RCX) {
            em.store_reg_to_loc(PHYS_RCX, al);
        }
    }

    for (rpo_idx, &bid) in ra.rpo_order.iter().enumerate() {
        let bi = bid.0 as usize;
        em.bb_offsets[bi] = em.buf.len();
        for inst in &func.blocks[bi].insts {
            em.emit_inst(inst)?;
        }
        em.emit_term(rpo_idx, &func.blocks[bi].term);
    }

    for (patch_pos, target) in em.patches {
        let tgt_off = em.bb_offsets[target.0 as usize] as isize;
        let next_ip = (patch_pos + 4) as isize;
        let rel = (tgt_off - next_ip) as i32;
        em.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let _ = HashMap::<u32, u32>::new();
    Ok((em.buf, ra.num_spills as usize, w32_cnt))
}
