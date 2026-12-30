use crate::ast::Expr;
use crate::jit_x64::{has_io_or_loop, match_dot_loop, uses_frame};

fn arm64_max_spill_depth(expr: &Expr) -> usize {
    match expr {
        Expr::Var(_) | Expr::Lit(_) | Expr::Recv(_) => 0,
        Expr::Add(e1, e2)
        | Expr::Sub(e1, e2)
        | Expr::Mul(e1, e2)
        | Expr::Store(e1, e2)
        | Expr::ArenaStore(e1, e2)
        | Expr::ArenaStore8(e1, e2)
        | Expr::FAdd(e1, e2)
        | Expr::FSub(e1, e2)
        | Expr::FMul(e1, e2)
        | Expr::FDiv(e1, e2)
        | Expr::FLt(e1, e2)
        | Expr::ArenaStore32(e1, e2)
        | Expr::OutStore32(e1, e2)
        | Expr::Eq(e1, e2)
        | Expr::Band(e1, e2)
        | Expr::Bor(e1, e2)
        | Expr::Shr(e1, e2)
        | Expr::Div(e1, e2)
        | Expr::Mod(e1, e2) => arm64_max_spill_depth(e1).max(1 + arm64_max_spill_depth(e2)),
        Expr::Ifz(c, t, f) => arm64_max_spill_depth(c)
            .max(arm64_max_spill_depth(t))
            .max(arm64_max_spill_depth(f)),
        Expr::Emit(_, e) | Expr::Load(e) | Expr::ArenaLoad(e) | Expr::ArenaLoad8(e) | Expr::FSqrt(e) | Expr::FFromI(e) | Expr::FToI(e) | Expr::ArenaLoad32(e) | Expr::WeightLoad32(e) | Expr::InLoad32(e) => {
            arm64_max_spill_depth(e)
        }
        Expr::App(f, a) => {
            if match_dot_loop(expr).is_some() {
                0
            } else if let Expr::Lam(_, _, body) = f.as_ref() {
                arm64_max_spill_depth(a).max(1 + arm64_max_spill_depth(body))
            } else {
                0
            }
        }
        Expr::Loop(n, init, body) | Expr::WhileBounded(n, init, body) => arm64_max_spill_depth(n)
            .max(1 + arm64_max_spill_depth(init))
            .max(2 + arm64_max_spill_depth(body)),
        Expr::ArenaDot(n, wb, xb)
        | Expr::F32DotW(n, wb, xb)
        | Expr::F32DotA(n, wb, xb)
        | Expr::I8DotW(n, wb, xb)
        | Expr::I8DotA(n, wb, xb) => arm64_max_spill_depth(n)
            .max(1 + arm64_max_spill_depth(wb))
            .max(3 + arm64_max_spill_depth(xb)),
        Expr::Lam(_, _, _) => 0,
    }
}

#[derive(Clone, Copy)]
pub enum ArmEnvLoc {
    RegX19,
    RegX22,
    StackSlot(usize),
}

pub struct Arm64Asm {
    pub words: Vec<u32>,
    env: Vec<ArmEnvLoc>,
    reg_loop_free: bool,
}

impl Arm64Asm {
    pub fn new(initial_env: Vec<ArmEnvLoc>) -> Self {
        Self {
            words: Vec::with_capacity(64),
            env: initial_env,
            reg_loop_free: true,
        }
    }

    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    fn emit_mov_reg(&mut self, rd: u8, rm: u8) {
        // ORR Xd, XZR, Xm
        self.emit(0xAA00_03E0 | ((rm as u32) << 16) | (rd as u32));
    }

    fn emit_mov_imm(&mut self, rd: u8, imm: u64) {
        let lo = (imm & 0xFFFF) as u32;
        self.emit(0xD280_0000 | (lo << 5) | (rd as u32)); // MOVZ Xd, #lo
        for shift in [16u32, 32, 48] {
            let chunk = ((imm >> shift) & 0xFFFF) as u32;
            if chunk != 0 {
                let hw = shift / 16;
                self.emit(0xF280_0000 | (hw << 21) | (chunk << 5) | (rd as u32)); // MOVK
            }
        }
    }

    fn emit_add_reg(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x8B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_add_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x9100_0000 | ((imm12 as u32) << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_sub_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0xD100_0000 | ((imm12 as u32) << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_and_arena_u32(&mut self, rd: u8, rn: u8) {
        // AND Xd, Xn, #0x1FFFFF (21-bit mask for 2M u32/f32 arena slots)
        self.emit(0x9240_5000 | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_ldr_idx4(&mut self, rt: u8, rn: u8, rm: u8) {
        // LDR Wt, [Xn, Xm, LSL #2] (zero-extends 32-bit load into Xt)
        self.emit(0xB860_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    fn emit_str_idx4(&mut self, rt: u8, rn: u8, rm: u8) {
        // STR Wt, [Xn, Xm, LSL #2]
        self.emit(0xB820_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    fn emit_add_lsl2(&mut self, rd: u8, rn: u8, rm: u8) {
        // ADD Xd, Xn, Xm, LSL #2
        self.emit(0x8B00_0800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_subs_reg(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0xEB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_cmp_reg(&mut self, rn: u8, rm: u8) {
        self.emit_subs_reg(31, rn, rm);
    }

    fn emit_cmp_imm(&mut self, rn: u8, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0xF100_001F | ((imm12 as u32) << 10) | ((rn as u32) << 5));
    }

    fn emit_mul_reg(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x9B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_madd_reg(&mut self, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.emit(
            0x9B00_0000
                | ((rm as u32) << 16)
                | ((ra as u32) << 10)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
    }

    fn emit_and_reg(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x8A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_and_255(&mut self, rd: u8, rn: u8) {
        self.emit(0x9240_1C00 | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_and_arena(&mut self, rd: u8, rn: u8) {
        // AND Xd, Xn, #0xFFFFF (N=1, immr=0, imms=19)
        self.emit(0x9240_4C00 | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_and_arena_bytes(&mut self, rd: u8, rn: u8) {
        // AND Xd, Xn, #0x7FFFFF (N=1, immr=0, imms=22)
        self.emit(0x9240_5800 | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_orr_reg(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0xAA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_lsrv_reg(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x9AC0_2400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_udiv_reg(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(0x9AC0_0800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn emit_msub_reg(&mut self, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.emit(
            0x9B00_8000
                | ((rm as u32) << 16)
                | ((ra as u32) << 10)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
    }

    fn emit_csel(&mut self, rd: u8, rn: u8, rm: u8, cond: u8) {
        self.emit(
            0x9A80_0000
                | ((rm as u32) << 16)
                | ((cond as u32) << 12)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
    }

    fn emit_cset(&mut self, rd: u8, cond: u8) {
        self.emit(0x9A9F_07E0 | (((cond ^ 1) as u32) << 12) | (rd as u32));
    }

    fn emit_ldr_uoff(&mut self, rt: u8, rn: u8, slot: usize) {
        debug_assert!(slot < 4096);
        self.emit(0xF940_0000 | ((slot as u32) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    fn emit_str_uoff(&mut self, rt: u8, rn: u8, slot: usize) {
        debug_assert!(slot < 4096);
        self.emit(0xF900_0000 | ((slot as u32) << 10) | ((rn as u32) << 5) | (rt as u32));
    }

    fn emit_ldr_idx8(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(0xF860_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    fn emit_str_idx8(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(0xF820_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    fn emit_ldrb_idx(&mut self, rt: u8, rn: u8, rm: u8) {
        // LDRB Wt, [Xn, Xm]
        self.emit(0x3860_6800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    fn emit_strb_idx(&mut self, rt: u8, rn: u8, rm: u8) {
        // STRB Wt, [Xn, Xm]
        self.emit(0x3820_6800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    fn emit_cbz_placeholder(&mut self, rt: u8) -> usize {
        let idx = self.words.len();
        self.emit(0xB400_0000 | (rt as u32));
        idx
    }

    fn emit_cbnz_placeholder(&mut self, rt: u8) -> usize {
        let idx = self.words.len();
        self.emit(0xB500_0000 | (rt as u32));
        idx
    }

    fn emit_b_placeholder(&mut self) -> usize {
        let idx = self.words.len();
        self.emit(0x1400_0000);
        idx
    }

    fn emit_b_to(&mut self, target_idx: usize) {
        let delta = (target_idx as isize) - (self.words.len() as isize);
        self.emit(0x1400_0000 | ((delta as i32 as u32) & 0x03FF_FFFF));
    }

    fn patch_cb(&mut self, idx: usize) {
        let delta = (self.words.len() as isize) - (idx as isize);
        self.words[idx] |= ((delta as i32 as u32) & 0x7_FFFF) << 5;
    }

    fn patch_b(&mut self, idx: usize) {
        let delta = (self.words.len() as isize) - (idx as isize);
        self.words[idx] |= (delta as i32 as u32) & 0x03FF_FFFF;
    }

    fn emit_blr(&mut self, rn: u8) {
        self.emit(0xD63F_0000 | ((rn as u32) << 5));
    }

    fn emit_ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    fn compile_expr(&mut self, expr: &Expr, spill_idx: usize) -> Result<(), String> {
        match expr {
            Expr::Var(idx) => {
                let i = *idx as usize;
                let loc = self
                    .env
                    .get(self.env.len().wrapping_sub(1 + i))
                    .copied()
                    .ok_or_else(|| format!("unbound variable @{idx} in ARM64 JIT"))?;
                match loc {
                    ArmEnvLoc::RegX19 => self.emit_mov_reg(0, 19),
                    ArmEnvLoc::RegX22 => self.emit_mov_reg(0, 22),
                    ArmEnvLoc::StackSlot(s) => self.emit_ldr_uoff(0, 31, s),
                }
                Ok(())
            }
            Expr::Lit(n) => {
                self.emit_mov_imm(0, *n);
                Ok(())
            }
            Expr::Add(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_add_reg(0, 1, 0);
                Ok(())
            }
            Expr::Sub(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_subs_reg(0, 1, 0); // x0 = x1 - x0, sets C=1 if x1 >= x0
                self.emit_csel(0, 0, 31, 0b0010); // HS (C==1) -> x0, else 0 (xzr)
                Ok(())
            }
            Expr::Mul(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_mul_reg(0, 1, 0);
                Ok(())
            }
            Expr::Eq(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_cmp_reg(1, 0);
                self.emit_cset(0, 0b0000); // EQ
                Ok(())
            }
            Expr::Band(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_and_reg(0, 1, 0);
                Ok(())
            }
            Expr::Bor(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_orr_reg(0, 1, 0);
                Ok(())
            }
            Expr::Shr(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_cmp_imm(0, 64);
                self.emit_lsrv_reg(0, 1, 0);
                self.emit_csel(0, 0, 31, 0b0011); // LO (< 64) -> x0, else 0
                Ok(())
            }
            Expr::Div(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_udiv_reg(0, 1, 0);
                Ok(())
            }
            Expr::Mod(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                let zero_patch = self.emit_cbz_placeholder(0);
                self.emit_udiv_reg(2, 1, 0);
                self.emit_msub_reg(0, 2, 0, 1);
                self.patch_cb(zero_patch);
                Ok(())
            }
            Expr::Ifz(c, t, f) => {
                self.compile_expr(c, spill_idx)?;
                let else_patch = self.emit_cbnz_placeholder(0);
                self.compile_expr(t, spill_idx)?;
                let end_patch = self.emit_b_placeholder();
                self.patch_cb(else_patch);
                self.compile_expr(f, spill_idx)?;
                self.patch_b(end_patch);
                Ok(())
            }
            Expr::Emit(ch, e) => {
                self.compile_expr(e, spill_idx)?;
                self.emit_mov_reg(2, 0); // x2 = payload
                self.emit_mov_imm(1, *ch); // x1 = channel
                self.emit_ldr_uoff(0, 20, 0); // x0 = ctx
                self.emit_ldr_uoff(9, 20, 2); // x9 = emit_fn
                self.emit_blr(9);
                Ok(())
            }
            Expr::Recv(ch) => {
                self.emit_mov_imm(1, *ch); // x1 = channel
                self.emit_ldr_uoff(0, 20, 0); // x0 = ctx
                self.emit_ldr_uoff(9, 20, 3); // x9 = recv_fn
                self.emit_blr(9);
                Ok(())
            }
            Expr::Load(idx) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_and_255(1, 0);
                self.emit_ldr_idx8(0, 21, 1);
                Ok(())
            }
            Expr::Store(idx, val) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(val, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_and_255(1, 1);
                self.emit_str_idx8(0, 21, 1);
                Ok(())
            }
            Expr::ArenaLoad(idx) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_and_arena(1, 0);
                self.emit_ldr_uoff(14, 20, 4); // x14 = vtable.arena ([x20, #32])
                self.emit_ldr_idx8(0, 14, 1);
                Ok(())
            }
            Expr::ArenaStore(idx, val) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(val, spill_idx + 1)?;
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_and_arena(1, 1);
                self.emit_ldr_uoff(14, 20, 4); // x14 = vtable.arena ([x20, #32])
                self.emit_str_idx8(0, 14, 1);
                Ok(())
            }
            Expr::ArenaLoad8(idx) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_and_arena_bytes(1, 0);
                self.emit_ldr_uoff(14, 20, 4);
                self.emit_ldrb_idx(0, 14, 1);
                Ok(())
            }
            Expr::ArenaStore8(idx, val) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(val, spill_idx + 1)?;
                self.emit_and_255(0, 0);
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_and_arena_bytes(1, 1);
                self.emit_ldr_uoff(14, 20, 4);
                self.emit_strb_idx(0, 14, 1);
                Ok(())
            }
            Expr::ArenaDot(n, wb, xb) => {
                self.compile_expr(n, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(wb, spill_idx + 1)?;
                self.emit_str_uoff(0, 31, spill_idx + 1);
                self.compile_expr(xb, spill_idx + 2)?;
                self.emit_and_arena(13, 0); // x13 = xb & 0xFFFFF
                self.emit_ldr_uoff(12, 31, spill_idx + 1);
                self.emit_and_arena(12, 12); // x12 = wb & 0xFFFFF
                self.emit_ldr_uoff(11, 31, spill_idx); // x11 = count
                self.emit_ldr_uoff(14, 20, 4); // x14 = vtable.arena
                self.emit_mov_imm(0, 0); // x0 = acc

                let head = self.words.len();
                let done = self.emit_cbz_placeholder(11);
                self.emit_ldr_idx8(9, 14, 12); // x9 = arena[x12]
                self.emit_ldr_idx8(10, 14, 13); // x10 = arena[x13]
                self.emit_madd_reg(0, 9, 10, 0); // x0 += x9 * x10
                self.emit_add_imm(12, 12, 1);
                self.emit_and_arena(12, 12);
                self.emit_add_imm(13, 13, 1);
                self.emit_and_arena(13, 13);
                self.emit_sub_imm(11, 11, 1);
                self.emit_b_to(head);
                self.patch_cb(done);
                Ok(())
            }
            Expr::App(f, a) => {
                if let Some((count, w_base, x_base)) = match_dot_loop(expr) {
                    self.emit_mov_imm(11, count); // x11 = count
                    self.emit_mov_imm(12, w_base & 255); // x12 = w_idx
                    self.emit_mov_imm(13, x_base & 255); // x13 = x_idx
                    self.emit_mov_imm(0, 0); // x0 = acc

                    let head = self.words.len();
                    let done = self.emit_cbz_placeholder(11);
                    self.emit_ldr_idx8(9, 21, 12); // x9 = mem[x12]
                    self.emit_ldr_idx8(10, 21, 13); // x10 = mem[x13]
                    self.emit_madd_reg(0, 9, 10, 0); // x0 = x0 + x9 * x10
                    self.emit_add_imm(12, 12, 1);
                    self.emit_and_255(12, 12);
                    self.emit_add_imm(13, 13, 1);
                    self.emit_and_255(13, 13);
                    self.emit_sub_imm(11, 11, 1);
                    self.emit_b_to(head);
                    self.patch_cb(done);
                    // Preserve VM mk_dot_loop side-effect: mem[254] = count
                    self.emit_mov_imm(9, count);
                    self.emit_str_uoff(9, 21, 254);
                    return Ok(());
                }
                match f.as_ref() {
                    Expr::Lam(_, _, body) => {
                        self.compile_expr(a, spill_idx)?;
                        self.emit_str_uoff(0, 31, spill_idx);
                        self.env.push(ArmEnvLoc::StackSlot(spill_idx));
                        let res = self.compile_expr(body, spill_idx + 1);
                        self.env.pop();
                        res
                    }
                    _ => Err("unexpected non-lambda application in ARM64 JIT".to_string()),
                }
            }
            Expr::Loop(n, init, body) => {
                if self.reg_loop_free && !has_io_or_loop(body) {
                    self.compile_expr(n, spill_idx)?;
                    self.emit_mov_reg(23, 0); // x23 = counter
                    self.compile_expr(init, spill_idx)?;
                    self.emit_mov_reg(22, 0); // x22 = acc

                    let head = self.words.len();
                    let done = self.emit_cbz_placeholder(23);
                    self.reg_loop_free = false;
                    self.env.push(ArmEnvLoc::RegX22);
                    let res = self.compile_expr(body, spill_idx);
                    self.env.pop();
                    self.reg_loop_free = true;
                    res?;

                    self.emit_mov_reg(22, 0);
                    self.emit_sub_imm(23, 23, 1);
                    self.emit_b_to(head);
                    self.patch_cb(done);
                    self.emit_mov_reg(0, 22);
                    return Ok(());
                }

                let cnt_slot = spill_idx;
                let acc_slot = spill_idx + 1;
                self.compile_expr(n, spill_idx)?;
                self.emit_str_uoff(0, 31, cnt_slot);
                self.compile_expr(init, spill_idx + 1)?;
                self.emit_str_uoff(0, 31, acc_slot);

                let head = self.words.len();
                self.emit_ldr_uoff(1, 31, cnt_slot);
                let done = self.emit_cbz_placeholder(1);

                self.env.push(ArmEnvLoc::StackSlot(acc_slot));
                let res = self.compile_expr(body, spill_idx + 2);
                self.env.pop();
                res?;

                self.emit_str_uoff(0, 31, acc_slot);
                self.emit_ldr_uoff(1, 31, cnt_slot);
                self.emit_sub_imm(1, 1, 1);
                self.emit_str_uoff(1, 31, cnt_slot);
                self.emit_b_to(head);
                self.patch_cb(done);
                self.emit_ldr_uoff(0, 31, acc_slot);
                Ok(())
            }
            Expr::WhileBounded(n, init, body) => {
                if self.reg_loop_free && !has_io_or_loop(body) {
                    self.compile_expr(n, spill_idx)?;
                    self.emit_mov_reg(23, 0); // x23 = counter
                    self.compile_expr(init, spill_idx)?;
                    self.emit_mov_reg(22, 0); // x22 = acc

                    let head = self.words.len();
                    let done = self.emit_cbz_placeholder(23);
                    self.reg_loop_free = false;
                    self.env.push(ArmEnvLoc::RegX22);
                    let res = self.compile_expr(body, spill_idx);
                    self.env.pop();
                    self.reg_loop_free = true;
                    res?;

                    self.emit_mov_reg(22, 0);
                    self.emit_mov_imm(9, 63);
                    self.emit_lsrv_reg(9, 22, 9);
                    let early = self.emit_cbz_placeholder(9);
                    self.emit_sub_imm(23, 23, 1);
                    self.emit_b_to(head);
                    self.patch_cb(done);
                    self.patch_cb(early);
                    self.emit_mov_reg(0, 22);
                    return Ok(());
                }

                let cnt_slot = spill_idx;
                let acc_slot = spill_idx + 1;
                self.compile_expr(n, spill_idx)?;
                self.emit_str_uoff(0, 31, cnt_slot);
                self.compile_expr(init, spill_idx + 1)?;
                self.emit_str_uoff(0, 31, acc_slot);

                let head = self.words.len();
                self.emit_ldr_uoff(1, 31, cnt_slot);
                let done = self.emit_cbz_placeholder(1);

                self.env.push(ArmEnvLoc::StackSlot(acc_slot));
                let res = self.compile_expr(body, spill_idx + 2);
                self.env.pop();
                res?;

                self.emit_str_uoff(0, 31, acc_slot);
                self.emit_mov_imm(9, 63);
                self.emit_lsrv_reg(9, 0, 9);
                let early = self.emit_cbz_placeholder(9);
                self.emit_ldr_uoff(1, 31, cnt_slot);
                self.emit_sub_imm(1, 1, 1);
                self.emit_str_uoff(1, 31, cnt_slot);
                self.emit_b_to(head);
                self.patch_cb(done);
                self.patch_cb(early);
                self.emit_ldr_uoff(0, 31, acc_slot);
                Ok(())
            }
            Expr::FAdd(a, b) | Expr::FSub(a, b) | Expr::FMul(a, b) | Expr::FDiv(a, b) | Expr::FLt(a, b) => {
                self.compile_expr(a, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(b, spill_idx + 1)?;
                self.emit_mov_reg(1, 0); // x1 = b
                self.emit_ldr_uoff(0, 31, spill_idx); // x0 = a
                self.emit(0x1E27_0000); // FMOV s0, w0
                self.emit(0x1E27_0021); // FMOV s1, w1
                match expr {
                    Expr::FAdd(_, _) => {
                        self.emit(0x1E21_2800); // FADD s0, s0, s1
                        self.emit(0x1E26_0000); // FMOV w0, s0
                    }
                    Expr::FSub(_, _) => {
                        self.emit(0x1E21_3800); // FSUB s0, s0, s1
                        self.emit(0x1E26_0000); // FMOV w0, s0
                    }
                    Expr::FMul(_, _) => {
                        self.emit(0x1E21_0800); // FMUL s0, s0, s1
                        self.emit(0x1E26_0000); // FMOV w0, s0
                    }
                    Expr::FDiv(_, _) => {
                        self.emit(0x1E21_1800); // FDIV s0, s0, s1
                        self.emit(0x1E26_0000); // FMOV w0, s0
                    }
                    Expr::FLt(_, _) => {
                        self.emit(0x1E21_2000); // FCMP s0, s1
                        self.emit(0x9A9F_57E0); // CSET x0, MI (strict <, false on NaN)
                    }
                    _ => unreachable!(),
                }
                Ok(())
            }
            Expr::FSqrt(a) => {
                self.compile_expr(a, spill_idx)?;
                self.emit(0x1E27_0000); // FMOV s0, w0
                self.emit(0x1E21_C000); // FSQRT s0, s0
                self.emit(0x1E26_0000); // FMOV w0, s0
                Ok(())
            }
            Expr::FFromI(a) => {
                self.compile_expr(a, spill_idx)?;
                self.emit(0x9E23_0000); // UCVTF s0, x0
                self.emit(0x1E26_0000); // FMOV w0, s0
                Ok(())
            }
            Expr::FToI(a) => {
                self.compile_expr(a, spill_idx)?;
                self.emit(0x1E27_0000); // FMOV s0, w0
                self.emit(0x9E39_0000); // FCVTZU x0, s0 (saturates <=0 & NaN to 0)
                Ok(())
            }
            Expr::ArenaLoad32(idx) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_and_arena_u32(1, 0);
                self.emit_ldr_uoff(14, 20, 4); // x14 = vtable.arena ([x20, #32])
                self.emit_ldr_idx4(0, 14, 1);
                Ok(())
            }
            Expr::ArenaStore32(idx, val) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(val, spill_idx + 1)?;
                self.emit(0x2A00_03E0); // MOV w0, w0 (zero-extend low 32 bits)
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_and_arena_u32(1, 1);
                self.emit_ldr_uoff(14, 20, 4); // x14 = vtable.arena ([x20, #32])
                self.emit_str_idx4(0, 14, 1);
                Ok(())
            }
            Expr::WeightLoad32(idx) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_ldr_uoff(14, 20, 5); // x14 = vtable.weights ([x20, #40])
                self.emit_ldr_idx4(0, 14, 0);
                Ok(())
            }
            Expr::InLoad32(idx) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_ldr_uoff(14, 20, 6); // x14 = vtable.in_ptr ([x20, #48])
                self.emit_ldr_idx4(0, 14, 0);
                Ok(())
            }
            Expr::OutStore32(idx, val) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(val, spill_idx + 1)?;
                self.emit(0x2A00_03E0); // MOV w0, w0
                self.emit_ldr_uoff(1, 31, spill_idx);
                self.emit_ldr_uoff(14, 20, 7); // x14 = vtable.out_ptr ([x20, #56])
                self.emit_str_idx4(0, 14, 1);
                Ok(())
            }
            Expr::F32DotW(n, wi, ai) | Expr::F32DotA(n, wi, ai) => {
                let is_w = matches!(expr, Expr::F32DotW(_, _, _));
                self.compile_expr(n, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(wi, spill_idx + 1)?;
                self.emit_str_uoff(0, 31, spill_idx + 1);
                self.compile_expr(ai, spill_idx + 2)?;
                self.emit_and_arena_u32(13, 0); // x13 = ai & 0x1FFFFF
                self.emit_ldr_uoff(12, 31, spill_idx + 1); // x12 = wi/a1
                self.emit_ldr_uoff(11, 31, spill_idx); // x11 = n
                self.emit_ldr_uoff(14, 20, 4); // x14 = arena
                if is_w {
                    self.emit_ldr_uoff(15, 20, 5); // x15 = weights
                    self.emit_add_lsl2(9, 15, 12); // x9 = weights + wi*4
                } else {
                    self.emit_and_arena_u32(12, 12);
                    self.emit_add_lsl2(9, 14, 12); // x9 = arena + a1*4
                }
                self.emit_add_lsl2(10, 14, 13); // x10 = arena + ai*4
                // 4-wide NEON FMLA loop
                self.emit(0x4F00_0400); // MOVI v0.4s, #0
                self.emit(0xD342_FC00 | (11 << 5) | 12); // LSR x12, x11, #2 (chunks)
                let skip_vec = self.emit_cbz_placeholder(12);
                let vloop = self.words.len();
                self.emit(0x3CC1_0521); // LDR q1, [x9], #16
                self.emit(0x3CC1_0542); // LDR q2, [x10], #16
                self.emit(0x4E22_CC20); // FMLA v0.4s, v1.4s, v2.4s
                self.emit_sub_imm(12, 12, 1);
                let back_vec = (vloop as isize) - (self.words.len() as isize);
                self.emit(0xB500_0000 | (((back_vec as u32) & 0x7FFFF) << 5) | 12); // CBNZ x12, vloop
                self.patch_cb(skip_vec);
                // Pairwise reduce: (acc[0]+acc[1]) + (acc[2]+acc[3])
                self.emit(0x6E20_D400); // FADDP v0.4s, v0.4s, v0.4s
                self.emit(0x7E30_D800); // FADDP s0, v0.2s
                // Scalar FMA tail (n & 3)
                self.emit(0x9240_0400 | (11 << 5) | 12); // AND x12, x11, #3
                let skip_tail = self.emit_cbz_placeholder(12);
                let tloop = self.words.len();
                self.emit(0xBC40_4521); // LDR s1, [x9], #4
                self.emit(0xBC40_4542); // LDR s2, [x10], #4
                self.emit(0x1F02_0020); // FMADD s0, s1, s2, s0
                self.emit_sub_imm(12, 12, 1);
                let back_tail = (tloop as isize) - (self.words.len() as isize);
                self.emit(0xB500_0000 | (((back_tail as u32) & 0x7FFFF) << 5) | 12); // CBNZ x12, tloop
                self.patch_cb(skip_tail);
                self.emit(0x1E26_0000); // FMOV w0, s0
                Ok(())
            }
            Expr::I8DotW(n, wi, ai) | Expr::I8DotA(n, wi, ai) => {
                let is_w = matches!(expr, Expr::I8DotW(_, _, _));
                self.compile_expr(n, spill_idx)?;
                self.emit_str_uoff(0, 31, spill_idx);
                self.compile_expr(wi, spill_idx + 1)?;
                self.emit_str_uoff(0, 31, spill_idx + 1);
                self.compile_expr(ai, spill_idx + 2)?;
                self.emit(0x9240_5800 | (0 << 5) | 13); // AND x13, x0, #0x7FFFFF
                self.emit_ldr_uoff(12, 31, spill_idx + 1); // x12 = wi/a1
                self.emit_ldr_uoff(11, 31, spill_idx); // x11 = n
                self.emit_ldr_uoff(14, 20, 4); // x14 = arena
                if is_w {
                    self.emit_ldr_uoff(15, 20, 5); // x15 = weights
                    self.emit(0x8B0C_01E9); // ADD x9, x15, x12
                } else {
                    self.emit(0x9240_5800 | (12 << 5) | 12); // AND x12, x12, #0x7FFFFF
                    self.emit(0x8B0C_01C9); // ADD x9, x14, x12
                }
                self.emit(0x8B0D_01CA); // ADD x10, x14, x13
                // 16-byte ARMv8.2-A NEON SDOT loop
                self.emit(0x4F00_0400); // MOVI v0.4s, #0
                self.emit(0xD344_FC00 | (11 << 5) | 12); // LSR x12, x11, #4
                let skip_vec = self.emit_cbz_placeholder(12);
                let vloop = self.words.len();
                self.emit(0x3CC1_0521); // LDR q1, [x9], #16
                self.emit(0x3CC1_0542); // LDR q2, [x10], #16
                self.emit(0x4E82_9420); // SDOT v0.4s, v1.16b, v2.16b
                self.emit_sub_imm(12, 12, 1);
                let back_vec = (vloop as isize) - (self.words.len() as isize);
                self.emit(0xB500_0000 | (((back_vec as u32) & 0x7FFFF) << 5) | 12); // CBNZ x12, vloop
                self.patch_cb(skip_vec);
                // Horizontal sum: ADDV s0, v0.4s; FMOV w8, s0
                self.emit(0x4EB1_B800); // ADDV s0, v0.4s
                self.emit(0x1E26_0008); // FMOV w8, s0
                // Scalar i8 tail (n & 15)
                self.emit(0x9240_0C00 | (11 << 5) | 14); // AND x14, x11, #15
                let skip_tail = self.emit_cbz_placeholder(14);
                let tloop = self.words.len();
                self.emit(0x3880_152C); // LDRSB w12, [x9], #1
                self.emit(0x3880_154D); // LDRSB w13, [x10], #1
                self.emit(0x1B0D_2188); // MADD w8, w12, w13, w8
                self.emit_sub_imm(14, 14, 1);
                let back_tail = (tloop as isize) - (self.words.len() as isize);
                self.emit(0xB500_0000 | (((back_tail as u32) & 0x7FFFF) << 5) | 14); // CBNZ x14, tloop
                self.patch_cb(skip_tail);
                self.emit(0x9340_7D00); // SXTW x0, w8
                Ok(())
            }
            Expr::Lam(_, _, _) => Err("unexpected nested lambda in ARM64 JIT".to_string()),
        }
    }
}

pub fn compile_to_arm64_words(expr: &Expr) -> Result<Vec<u32>, String> {
    let (body, initial_env) = match expr {
        Expr::Lam(_, _, b) => (b.as_ref(), vec![ArmEnvLoc::RegX19]),
        other => (other, Vec::new()),
    };

    let spills = arm64_max_spill_depth(body);
    let need_frame = spills > 0 || uses_frame(body) || matches!(expr, Expr::Lam(_, _, _));
    let mut asm = Arm64Asm::new(initial_env);

    if !need_frame {
        asm.compile_expr(body, 0)?;
        asm.emit_ret();
        return Ok(asm.words);
    }

    // Prologue: save x29/x30, x19/x20, x21/x22, x23 (64 bytes, 16B-aligned)
    asm.emit(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
    asm.emit(0xA9BF_53F3); // stp x19, x20, [sp, #-16]!
    asm.emit(0xA9BF_5BF5); // stp x21, x22, [sp, #-16]!
    asm.emit(0xF81F_0FF7); // str x23, [sp, #-16]!

    let spill_bytes = ((spills * 8 + 15) & !15) as u16;
    if spill_bytes > 0 {
        asm.emit_sub_imm(31, 31, spill_bytes);
    }
    asm.emit_mov_reg(19, 0);
    asm.emit_mov_reg(20, 1);
    asm.emit_ldr_uoff(21, 20, 1); // x21 = vtable.mem ([x20, #8])

    asm.compile_expr(body, 0)?;

    // Epilogue
    if spill_bytes > 0 {
        asm.emit_add_imm(31, 31, spill_bytes);
    }
    asm.emit(0xF841_07F7); // ldr x23, [sp], #16
    asm.emit(0xA8C1_5BF5); // ldp x21, x22, [sp], #16
    asm.emit(0xA8C1_53F3); // ldp x19, x20, [sp], #16
    asm.emit(0xA8C1_7BFD); // ldp x29, x30, [sp], #16
    asm.emit_ret();

    Ok(asm.words)
}

pub fn compile_to_arm64_bytes(expr: &Expr) -> Result<Vec<u8>, String> {
    let words = compile_to_arm64_words(expr)?;
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
pub fn run_arm64_native(
    expr: &Expr,
    arg0: u64,
    oracle_val: u64,
) -> Result<(u64, Vec<crate::ast::Event>, u64), String> {
    let mut mem = [0u64; 256];
    let mut arena = vec![0u64; crate::vm::ARENA_LEN];
    run_arm64_native_with_mem_arena(expr, arg0, oracle_val, &mut mem, &mut arena)
}

#[cfg(target_arch = "aarch64")]
#[repr(C)]
struct NativeHostVTable {
    ctx: *mut u64,
    mem: *mut u64,
    emit_fn: extern "C" fn(ctx: *mut u64, ch: u64, payload: u64) -> u64,
    recv_fn: extern "C" fn(ctx: *mut u64, ch: u64) -> u64,
    arena: *mut u64,
}

#[cfg(target_arch = "aarch64")]
struct NativeJitContext {
    events: Vec<crate::ast::Event>,
    oracle_val: u64,
}

#[cfg(target_arch = "aarch64")]
extern "C" fn native_emit(ctx: *mut u64, ch: u64, payload: u64) -> u64 {
    let ctx = unsafe { &mut *(ctx as *mut NativeJitContext) };
    ctx.events.push(crate::ast::Event::Emit {
        channel: ch,
        payload,
    });
    payload
}

#[cfg(target_arch = "aarch64")]
extern "C" fn native_recv(ctx: *mut u64, ch: u64) -> u64 {
    let ctx = unsafe { &mut *(ctx as *mut NativeJitContext) };
    let val = ctx.oracle_val;
    ctx.events
        .push(crate::ast::Event::Recv { channel: ch, val });
    val
}

#[cfg(target_arch = "aarch64")]
pub fn run_arm64_native_with_mem_arena(
    expr: &Expr,
    arg0: u64,
    oracle_val: u64,
    mem: &mut [u64; 256],
    arena: &mut [u64],
) -> Result<(u64, Vec<crate::ast::Event>, u64), String> {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::c_void;
        use std::ptr;

        const PROT_READ: i32 = 0x1;
        const PROT_WRITE: i32 = 0x2;
        const PROT_EXEC: i32 = 0x4;
        const MAP_PRIVATE: i32 = 0x02;
        const MAP_ANONYMOUS: i32 = 0x20;

        unsafe extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut c_void, len: usize) -> i32;
        }
        #[link(name = "gcc")]
        unsafe extern "C" {
            fn __clear_cache(begin: *mut u8, end: *mut u8);
        }

        struct ExecutableMemory {
            ptr: *mut u8,
            len: usize,
        }

        impl Drop for ExecutableMemory {
            fn drop(&mut self) {
                unsafe {
                    munmap(self.ptr.cast(), self.len);
                }
            }
        }

    let bytes = compile_to_arm64_bytes(expr)?;
        if bytes.is_empty() {
            return Err("cannot execute empty ARM64 code".to_string());
        }
        let len = bytes.len();
        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr as isize == -1 {
            return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
        }
        let code = ExecutableMemory {
            ptr: ptr.cast(),
            len,
        };
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), code.ptr, len);
            __clear_cache(code.ptr, code.ptr.add(len));
            if mprotect(code.ptr.cast(), len, PROT_READ | PROT_EXEC) != 0 {
                return Err(format!(
                    "mprotect(PROT_READ|PROT_EXEC) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
        }

        type NativeFn = unsafe extern "C" fn(u64, *mut NativeHostVTable) -> u64;
        let native_fn: NativeFn = unsafe { std::mem::transmute(code.ptr) };
        let mut ctx = NativeJitContext {
            events: Vec::new(),
            oracle_val,
        };
        let mut vtable = NativeHostVTable {
            ctx: (&mut ctx as *mut NativeJitContext).cast(),
            mem: mem.as_mut_ptr(),
            emit_fn: native_emit,
            recv_fn: native_recv,
            arena: arena.as_mut_ptr(),
        };
        let result = unsafe { native_fn(arg0, &mut vtable) };
        Ok((result, ctx.events, mem[0]))
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (expr, arg0, oracle_val, mem, arena);
        Err("native ARM64 execution is currently supported on Linux only".to_string())
    }
}
