use std::ffi::c_void;
use std::ptr;

use crate::ast::{Event, Expr};

#[repr(C)]
pub struct HostVTable {
    pub ctx: *mut u64,
    pub mem: *mut u64,
    pub emit_fn: extern "win64" fn(ctx: *mut u64, ch: u64, payload: u64) -> u64,
    pub recv_fn: extern "win64" fn(ctx: *mut u64, ch: u64) -> u64,
    pub arena: *mut u64,
}

pub type A0JitFn = unsafe extern "win64" fn(arg0: u64, vtable: *mut HostVTable) -> u64;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READ: u32 = 0x20;

#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualProtect(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32;
    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
}

pub struct JitBuffer {
    ptr: *mut u8,
}

impl JitBuffer {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("cannot allocate empty JIT buffer".to_string());
        }
        unsafe {
            let ptr = VirtualAlloc(
                ptr::null_mut(),
                bytes.len(),
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            ) as *mut u8;
            if ptr.is_null() {
                return Err("VirtualAlloc failed".to_string());
            }
            ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            let mut old_protect: u32 = 0;
            if VirtualProtect(ptr as *mut c_void, bytes.len(), PAGE_EXECUTE_READ, &mut old_protect)
                == 0
            {
                VirtualFree(ptr as *mut c_void, 0, MEM_RELEASE);
                return Err("VirtualProtect(PAGE_EXECUTE_READ) failed".to_string());
            }
            Ok(Self { ptr })
        }
    }

    pub fn as_fn(&self) -> A0JitFn {
        unsafe { std::mem::transmute::<*const u8, A0JitFn>(self.ptr) }
    }
}

impl Drop for JitBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }
}

pub struct JitCtx {
    pub events: Vec<Event>,
    pub oracle_val: u64,
}

pub extern "win64" fn host_emit_collect(ctx: *mut u64, ch: u64, payload: u64) -> u64 {
    unsafe {
        let jctx = &mut *(ctx as *mut JitCtx);
        jctx.events.push(Event::Emit {
            channel: ch,
            payload,
        });
    }
    payload
}

pub extern "win64" fn host_recv_collect(ctx: *mut u64, ch: u64) -> u64 {
    unsafe {
        let jctx = &mut *(ctx as *mut JitCtx);
        let v = jctx.oracle_val;
        jctx.events.push(Event::Recv {
            channel: ch,
            val: v,
        });
        v
    }
}

pub extern "win64" fn host_emit_count(ctx: *mut u64, _ch: u64, payload: u64) -> u64 {
    unsafe {
        *ctx += 1;
    }
    payload
}

pub extern "win64" fn host_recv_zero(_ctx: *mut u64, _ch: u64) -> u64 {
    0
}

pub(crate) fn match_dot_loop(expr: &Expr) -> Option<(u64, u64, u64)> {
    let Expr::App(lam_outer, init_store) = expr else {
        return None;
    };
    if !matches!(init_store.as_ref(), Expr::Store(i, v) if matches!((i.as_ref(), v.as_ref()), (Expr::Lit(254), Expr::Lit(0))))
    {
        return None;
    }
    let Expr::Lam(_, _, loop_expr) = lam_outer.as_ref() else {
        return None;
    };
    let Expr::Loop(cnt, init_acc, step_body) = loop_expr.as_ref() else {
        return None;
    };
    let (Expr::Lit(count), Expr::Lit(0)) = (cnt.as_ref(), init_acc.as_ref()) else {
        return None;
    };
    let Expr::App(lam_mid, prod) = step_body.as_ref() else {
        return None;
    };
    let Expr::Mul(load_w, load_x) = prod.as_ref() else {
        return None;
    };
    let Expr::Load(add_w) = load_w.as_ref() else {
        return None;
    };
    let Expr::Load(add_x) = load_x.as_ref() else {
        return None;
    };
    let Expr::Add(w_base, idx1) = add_w.as_ref() else {
        return None;
    };
    let Expr::Add(x_base, idx2) = add_x.as_ref() else {
        return None;
    };
    let (Expr::Lit(wb), Expr::Lit(xb)) = (w_base.as_ref(), x_base.as_ref()) else {
        return None;
    };
    if !matches!(idx1.as_ref(), Expr::Load(l) if matches!(l.as_ref(), Expr::Lit(254)))
        || !matches!(idx2.as_ref(), Expr::Load(l) if matches!(l.as_ref(), Expr::Lit(254)))
    {
        return None;
    }
    let Expr::Lam(_, _, inner_app) = lam_mid.as_ref() else {
        return None;
    };
    let Expr::App(lam_in, inc_store) = inner_app.as_ref() else {
        return None;
    };
    if !matches!(inc_store.as_ref(), Expr::Store(s, _) if matches!(s.as_ref(), Expr::Lit(254))) {
        return None;
    }
    let Expr::Lam(_, _, body_add) = lam_in.as_ref() else {
        return None;
    };
    if matches!(body_add.as_ref(), Expr::Add(a, b) if matches!((a.as_ref(), b.as_ref()), (Expr::Var(2), Expr::Var(1))))
    {
        Some((*count, *wb, *xb))
    } else {
        None
    }
}

pub(crate) fn has_io_or_loop(expr: &Expr) -> bool {
    match expr {
        Expr::Var(_) | Expr::Lit(_) => false,
        Expr::Emit(_, _) | Expr::Recv(_) | Expr::Loop(_, _, _) | Expr::WhileBounded(_, _, _) => true,
        Expr::Add(e1, e2)
        | Expr::Sub(e1, e2)
        | Expr::Mul(e1, e2)
        | Expr::Store(e1, e2)
        | Expr::ArenaStore(e1, e2)
        | Expr::Eq(e1, e2)
        | Expr::Band(e1, e2)
        | Expr::Bor(e1, e2)
        | Expr::Shr(e1, e2) => has_io_or_loop(e1) || has_io_or_loop(e2),
        Expr::Ifz(c, t, f) | Expr::ArenaDot(c, t, f) => {
            has_io_or_loop(c) || has_io_or_loop(t) || has_io_or_loop(f)
        }
        Expr::App(f, a) => has_io_or_loop(f) || has_io_or_loop(a),
        Expr::Load(idx) | Expr::ArenaLoad(idx) => has_io_or_loop(idx),
        Expr::Lam(_, _, body) => has_io_or_loop(body),
    }
}

pub(crate) fn max_spill_depth(expr: &Expr) -> usize {
    match expr {
        Expr::Var(_) | Expr::Lit(_) | Expr::Recv(_) => 0,
        Expr::Add(e1, e2) => match e2.as_ref() {
            Expr::Lit(n) if *n <= i32::MAX as u64 => max_spill_depth(e1),
            _ => max_spill_depth(e1).max(1 + max_spill_depth(e2)),
        },
        Expr::Sub(e1, e2)
        | Expr::Mul(e1, e2)
        | Expr::Store(e1, e2)
        | Expr::ArenaStore(e1, e2)
        | Expr::Eq(e1, e2)
        | Expr::Band(e1, e2)
        | Expr::Bor(e1, e2)
        | Expr::Shr(e1, e2) => max_spill_depth(e1).max(1 + max_spill_depth(e2)),
        Expr::Ifz(c, t, f) => max_spill_depth(c).max(max_spill_depth(t)).max(max_spill_depth(f)),
        Expr::Emit(_, e) | Expr::Load(e) | Expr::ArenaLoad(e) => max_spill_depth(e),
        Expr::App(f, a) => match f.as_ref() {
            Expr::Lam(_, _, body) => max_spill_depth(a).max(1 + max_spill_depth(body)),
            _ => 0,
        },
        Expr::Loop(n, init, body) | Expr::WhileBounded(n, init, body) => max_spill_depth(n)
            .max(1 + max_spill_depth(init))
            .max(2 + max_spill_depth(body)),
        Expr::ArenaDot(n, wb, xb) => max_spill_depth(n)
            .max(1 + max_spill_depth(wb))
            .max(3 + max_spill_depth(xb)),
        Expr::Lam(_, _, _) => 0,
    }
}

pub(crate) fn uses_frame(expr: &Expr) -> bool {
    match expr {
        Expr::Var(_)
        | Expr::Emit(_, _)
        | Expr::Recv(_)
        | Expr::Load(_)
        | Expr::Store(_, _)
        | Expr::ArenaLoad(_)
        | Expr::ArenaStore(_, _)
        | Expr::ArenaDot(_, _, _)
        | Expr::Loop(_, _, _)
        | Expr::WhileBounded(_, _, _) => true,
        Expr::Lit(_) => false,
        Expr::Add(e1, e2)
        | Expr::Sub(e1, e2)
        | Expr::Mul(e1, e2)
        | Expr::Eq(e1, e2)
        | Expr::Band(e1, e2)
        | Expr::Bor(e1, e2)
        | Expr::Shr(e1, e2) => uses_frame(e1) || uses_frame(e2),
        Expr::Ifz(c, t, f) => uses_frame(c) || uses_frame(t) || uses_frame(f),
        Expr::App(f, a) => uses_frame(f) || uses_frame(a),
        Expr::Lam(_, _, _) => false,
    }
}

#[derive(Clone, Copy)]
pub enum EnvLoc {
    RegR14,
    RegRbp,
    StackSlot(usize),
}

#[derive(Clone, Copy)]
pub struct DagBusCfg {
    pub bus_rsp_offset: u32,
    pub sink_mask: u64,
}

pub struct X64Asm {
    pub buf: Vec<u8>,
    env: Vec<EnvLoc>,
    reg_loop_free: bool,
    pub mem_offset: u32,
    pub enable_avx2: bool,
    pub dag_bus: Option<DagBusCfg>,
}

impl X64Asm {
    pub fn new(initial_env: Vec<EnvLoc>) -> Self {
        Self {
            buf: Vec::with_capacity(128),
            env: initial_env,
            reg_loop_free: true,
            mem_offset: 0,
            enable_avx2: std::arch::is_x86_feature_detected!("avx2"),
            dag_bus: None,
        }
    }

    pub fn new_scalar(initial_env: Vec<EnvLoc>) -> Self {
        Self {
            buf: Vec::with_capacity(128),
            env: initial_env,
            reg_loop_free: true,
            mem_offset: 0,
            enable_avx2: false,
            dag_bus: None,
        }
    }

    fn emit_vmovdqu_r15_disp(&mut self, reg: u8, disp: u32) {
        // vmovdqu ymm{reg}, [r15 + disp]
        // reg is 2 (ymm2) or 3 (ymm3)
        self.buf.extend_from_slice(&[0xC4, 0xC1, 0x7E, 0x6F]);
        if disp == 0 {
            self.emit_u8((reg << 3) | 0x07);
        } else if disp <= 127 {
            self.emit_u8(0x40 | (reg << 3) | 0x07);
            self.emit_u8(disp as u8);
        } else {
            self.emit_u8(0x80 | (reg << 3) | 0x07);
            self.emit_u32(disp);
        }
    }

    fn emit_dot_scalar(&mut self, count: u64, w_base: u64, x_base: u64) {
        if count <= u32::MAX as u64 {
            self.emit_u8(0xB9); // mov ecx, count
            self.emit_u32(count as u32);
        } else {
            self.buf.extend_from_slice(&[0x48, 0xB9]);
            self.emit_u64(count);
        }
        self.buf.extend_from_slice(&[0x41, 0xB9]); // mov r9d, w_base & 255
        self.emit_u32((w_base as u32) & 255);
        self.buf.extend_from_slice(&[0x41, 0xBA]); // mov r10d, x_base & 255
        self.emit_u32((x_base as u32) & 255);
        self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax

        let head = self.buf.len();
        self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
        let done = self.emit_jcc_placeholder(0x84); // jz done
        self.buf.extend_from_slice(&[0x4F, 0x8B, 0x04, 0xCF]); // mov r8, [r15 + r9*8]
        self.buf.extend_from_slice(&[0x4F, 0x0F, 0xAF, 0x04, 0xD7]); // imul r8, [r15 + r10*8]
        self.buf.extend_from_slice(&[0x4C, 0x01, 0xC0]); // add rax, r8
        self.buf.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
        self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0x00, 0x00, 0x00]); // and r9d, 255
        self.buf.extend_from_slice(&[0x49, 0xFF, 0xC2]); // inc r10
        self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0x00, 0x00, 0x00]); // and r10d, 255
        self.buf.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
        self.emit_jmp_to(head);
        self.patch_rel32(done);
    }

    fn emit_dot_avx2(&mut self, count: u64, w_base: u64, x_base: u64) {
        let chunks = count / 4;
        let rem = count % 4;

        // vpxor ymm0, ymm0, ymm0 (4x u64 accumulator)
        self.buf.extend_from_slice(&[0xC5, 0xFD, 0xEF, 0xC0]);
        // vpxor ymm1, ymm1, ymm1 (OR of all operands for >2^32 guard)
        self.buf.extend_from_slice(&[0xC5, 0xF5, 0xEF, 0xC9]);

        if chunks <= 4 {
            // Unrolled 4-lane AVX2 chunks for quant_dot4/8/16 (zero loop overhead)
            for c in 0..chunks {
                let w_disp = ((w_base + c * 4) * 8) as u32;
                let x_disp = ((x_base + c * 4) * 8) as u32;
                self.emit_vmovdqu_r15_disp(2, w_disp);
                self.emit_vmovdqu_r15_disp(3, x_disp);
                self.buf.extend_from_slice(&[0xC5, 0xF5, 0xEB, 0xCA]); // vpor ymm1, ymm1, ymm2
                self.buf.extend_from_slice(&[0xC5, 0xF5, 0xEB, 0xCB]); // vpor ymm1, ymm1, ymm3
                self.buf.extend_from_slice(&[0xC5, 0xED, 0xF4, 0xD3]); // vpmuludq ymm2, ymm2, ymm3
                self.buf.extend_from_slice(&[0xC5, 0xFD, 0xD4, 0xC2]); // vpaddq ymm0, ymm0, ymm2
            }
        } else {
            // Vectorized 4-lane loop for larger counts (e.g. quant_dot64)
            self.emit_u8(0xB9); // mov ecx, chunks
            self.emit_u32(chunks as u32);
            self.buf.extend_from_slice(&[0x41, 0xB9]); // mov r9d, w_base
            self.emit_u32(w_base as u32);
            self.buf.extend_from_slice(&[0x41, 0xBA]); // mov r10d, x_base
            self.emit_u32(x_base as u32);

            let vhead = self.buf.len();
            self.buf.extend_from_slice(&[0xC4, 0x81, 0x7E, 0x6F, 0x14, 0xCF]); // vmovdqu ymm2, [r15 + r9*8]
            self.buf.extend_from_slice(&[0xC4, 0x81, 0x7E, 0x6F, 0x1C, 0xD7]); // vmovdqu ymm3, [r15 + r10*8]
            self.buf.extend_from_slice(&[0xC5, 0xF5, 0xEB, 0xCA]); // vpor ymm1, ymm1, ymm2
            self.buf.extend_from_slice(&[0xC5, 0xF5, 0xEB, 0xCB]); // vpor ymm1, ymm1, ymm3
            self.buf.extend_from_slice(&[0xC5, 0xED, 0xF4, 0xD3]); // vpmuludq ymm2, ymm2, ymm3
            self.buf.extend_from_slice(&[0xC5, 0xFD, 0xD4, 0xC2]); // vpaddq ymm0, ymm0, ymm2
            self.buf.extend_from_slice(&[0x49, 0x83, 0xC1, 0x04]); // add r9, 4
            self.buf.extend_from_slice(&[0x49, 0x83, 0xC2, 0x04]); // add r10, 4
            self.buf.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
            let jnz_rel = (vhead as isize) - ((self.buf.len() + 2) as isize);
            if (-128..=127).contains(&jnz_rel) {
                self.buf.extend_from_slice(&[0x75, jnz_rel as i8 as u8]);
            } else {
                self.buf.extend_from_slice(&[0x0F, 0x85]);
                let rel32 = (vhead as isize) - ((self.buf.len() + 4) as isize);
                self.emit_u32(rel32 as i32 as u32);
            }
        }

        // Check if any loaded operand had bits >= 2^32
        self.buf.extend_from_slice(&[0xC5, 0xF5, 0x73, 0xD1, 0x20]); // vpsrlq ymm1, ymm1, 32
        self.buf.extend_from_slice(&[0xC4, 0xE2, 0x7D, 0x17, 0xC9]); // vptest ymm1, ymm1
        let fallback_patch = self.emit_jcc_placeholder(0x85); // jnz fallback

        // Horizontal 4-lane tree reduction: ymm0 -> xmm0 -> rax
        self.buf.extend_from_slice(&[0xC4, 0xE3, 0x7D, 0x39, 0xC1, 0x01]); // vextracti128 xmm1, ymm0, 1
        self.buf.extend_from_slice(&[0xC5, 0xF9, 0xD4, 0xC1]); // vpaddq xmm0, xmm0, xmm1
        self.buf.extend_from_slice(&[0xC5, 0xF9, 0x70, 0xC8, 0x4E]); // vpshufd xmm1, xmm0, 0x4E
        self.buf.extend_from_slice(&[0xC5, 0xF9, 0xD4, 0xC1]); // vpaddq xmm0, xmm0, xmm1
        self.buf.extend_from_slice(&[0xC4, 0xE1, 0xF9, 0x7E, 0xC0]); // vmovq rax, xmm0
        self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper

        // Scalar tail for count % 4 (if any)
        for r in 0..rem {
            let wi = w_base + chunks * 4 + r;
            let xi = x_base + chunks * 4 + r;
            // mov r8, [r15 + wi*8]
            self.buf.extend_from_slice(&[0x4D, 0x8B, 0x87]);
            self.emit_u32((wi * 8) as u32);
            // imul r8, [r15 + xi*8]
            self.buf.extend_from_slice(&[0x4D, 0x0F, 0xAF, 0x87]);
            self.emit_u32((xi * 8) as u32);
            // add rax, r8
            self.buf.extend_from_slice(&[0x4C, 0x01, 0xC0]);
        }
        let done_patch = self.emit_jmp_placeholder();

        // Fallback path for 64-bit operands >= 2^32
        self.patch_rel32(fallback_patch);
        self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
        self.emit_dot_scalar(count, w_base, x_base);
        self.patch_rel32(done_patch);
    }

    fn emit_u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    pub(crate) fn emit_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn emit_mov_rax_imm(&mut self, n: u64) {
        if n <= u32::MAX as u64 {
            self.emit_u8(0xB8);
            self.emit_u32(n as u32);
        } else {
            self.buf.extend_from_slice(&[0x48, 0xB8]);
            self.emit_u64(n);
        }
    }

    fn emit_mov_rdx_imm(&mut self, n: u64) {
        if n <= u32::MAX as u64 {
            self.emit_u8(0xBA);
            self.emit_u32(n as u32);
        } else {
            self.buf.extend_from_slice(&[0x48, 0xBA]);
            self.emit_u64(n);
        }
    }

    fn emit_add_rax_imm32(&mut self, n: i32) {
        if (-128..=127).contains(&n) {
            self.buf.extend_from_slice(&[0x48, 0x83, 0xC0, n as i8 as u8]);
        } else {
            self.buf.extend_from_slice(&[0x48, 0x05]);
            self.buf.extend_from_slice(&n.to_le_bytes());
        }
    }

    pub fn emit_sub_rsp(&mut self, bytes: u32) {
        if bytes <= 127 {
            self.buf.extend_from_slice(&[0x48, 0x83, 0xEC, bytes as u8]);
        } else {
            self.buf.extend_from_slice(&[0x48, 0x81, 0xEC]);
            self.emit_u32(bytes);
        }
    }

    pub fn emit_add_rsp(&mut self, bytes: u32) {
        if bytes <= 127 {
            self.buf.extend_from_slice(&[0x48, 0x83, 0xC4, bytes as u8]);
        } else {
            self.buf.extend_from_slice(&[0x48, 0x81, 0xC4]);
            self.emit_u32(bytes);
        }
    }

    fn emit_spill_rax(&mut self, slot: usize) {
        let disp = (32 + slot * 8) as u32;
        self.buf.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
        self.emit_u32(disp);
    }

    fn emit_load_rax(&mut self, slot: usize) {
        let disp = (32 + slot * 8) as u32;
        self.buf.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24]);
        self.emit_u32(disp);
    }

    fn emit_load_rcx(&mut self, slot: usize) {
        let disp = (32 + slot * 8) as u32;
        self.buf.extend_from_slice(&[0x48, 0x8B, 0x8C, 0x24]);
        self.emit_u32(disp);
    }

    fn emit_dec_slot(&mut self, slot: usize) {
        let disp = (32 + slot * 8) as u32;
        self.buf.extend_from_slice(&[0x48, 0xFF, 0x8C, 0x24]);
        self.emit_u32(disp);
    }

    pub(crate) fn emit_jcc_placeholder(&mut self, opcode2: u8) -> usize {
        self.buf.extend_from_slice(&[0x0F, opcode2, 0, 0, 0, 0]);
        self.buf.len() - 4
    }

    fn emit_jmp_placeholder(&mut self) -> usize {
        self.buf.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
        self.buf.len() - 4
    }

    fn emit_jmp_to(&mut self, target: usize) {
        self.buf.push(0xE9);
        let next_ip = (self.buf.len() + 4) as isize;
        let rel = (target as isize - next_ip) as i32;
        self.buf.extend_from_slice(&rel.to_le_bytes());
    }

    pub(crate) fn patch_rel32(&mut self, patch_pos: usize) {
        let target = self.buf.len() as isize;
        let next_ip = (patch_pos + 4) as isize;
        let rel = (target - next_ip) as i32;
        self.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }

    pub fn compile_expr(&mut self, expr: &Expr, spill_idx: usize) -> Result<(), String> {
        match expr {
            Expr::Lit(n) => {
                self.emit_mov_rax_imm(*n);
                Ok(())
            }
            Expr::Var(i) => {
                let idx = (*i as usize)
                    .checked_add(1)
                    .and_then(|k| self.env.len().checked_sub(k))
                    .ok_or_else(|| format!("unbound De Bruijn index @{i} in JIT"))?;
                match self.env[idx] {
                    EnvLoc::RegR14 => {
                        self.buf.extend_from_slice(&[0x4C, 0x89, 0xF0]); // mov rax, r14
                    }
                    EnvLoc::RegRbp => {
                        self.buf.extend_from_slice(&[0x48, 0x89, 0xE8]); // mov rax, rbp
                    }
                    EnvLoc::StackSlot(slot) => {
                        self.emit_load_rax(slot);
                    }
                }
                Ok(())
            }
            Expr::Add(e1, e2) => {
                if let Expr::Lit(n) = e2.as_ref() {
                    if *n <= i32::MAX as u64 {
                        self.compile_expr(e1, spill_idx)?;
                        self.emit_add_rax_imm32(*n as i32);
                        return Ok(());
                    }
                }
                self.compile_expr(e1, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x48, 0x01, 0xC8]); // add rax, rcx
                Ok(())
            }
            Expr::Sub(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.buf.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
                self.emit_load_rax(spill_idx);
                self.buf.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d (before sub so CF is preserved!)
                self.buf.extend_from_slice(&[0x48, 0x29, 0xC8]); // sub rax, rcx
                self.buf.extend_from_slice(&[0x49, 0x0F, 0x42, 0xC1]); // cmovb rax, r9
                Ok(())
            }
            Expr::Mul(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
                Ok(())
            }
            Expr::Eq(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x48, 0x39, 0xC1]); // cmp rcx, rax
                self.buf.extend_from_slice(&[0x0F, 0x94, 0xC0]); // sete al
                self.buf.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
                Ok(())
            }
            Expr::Band(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x48, 0x21, 0xC8]); // and rax, rcx
                Ok(())
            }
            Expr::Bor(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x48, 0x09, 0xC8]); // or rax, rcx
                Ok(())
            }
            Expr::Shr(e1, e2) => {
                self.compile_expr(e1, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(e2, spill_idx + 1)?;
                self.buf.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
                self.emit_load_rax(spill_idx);
                self.buf.extend_from_slice(&[0x48, 0x83, 0xF9, 0x40]); // cmp rcx, 64
                let do_shr = self.emit_jcc_placeholder(0x82); // jb do_shr
                self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                let done = self.emit_jmp_placeholder();
                self.patch_rel32(do_shr);
                self.buf.extend_from_slice(&[0x48, 0xD3, 0xE8]); // shr rax, cl
                self.patch_rel32(done);
                Ok(())
            }
            Expr::Ifz(c, t, f) => {
                self.compile_expr(c, spill_idx)?;
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                let else_patch = self.emit_jcc_placeholder(0x85); // jnz
                self.compile_expr(t, spill_idx)?;
                let end_patch = self.emit_jmp_placeholder();
                self.patch_rel32(else_patch);
                self.compile_expr(f, spill_idx)?;
                self.patch_rel32(end_patch);
                Ok(())
            }
            Expr::Emit(ch, e) => {
                self.compile_expr(e, spill_idx)?;
                if let Some(cfg) = self.dag_bus {
                    let disp = cfg.bus_rsp_offset + (*ch as u32) * 8;
                    self.buf.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]); // mov [rsp + disp], rax
                    self.emit_u32(disp);
                    self.buf.extend_from_slice(&[0x49, 0x0F, 0xBA, 0xED, *ch as u8]); // bts r13, ch
                    if (cfg.sink_mask & (1u64 << *ch)) == 0 {
                        return Ok(());
                    }
                }
                self.buf.extend_from_slice(&[0x49, 0x89, 0xC0]); // mov r8, rax
                self.buf.extend_from_slice(&[0x49, 0x8B, 0x0C, 0x24]); // mov rcx, [r12]
                self.emit_mov_rdx_imm(*ch);
                self.buf.extend_from_slice(&[0x41, 0xFF, 0x54, 0x24, 0x10]); // call [r12 + 16]
                Ok(())
            }
            Expr::Recv(ch) => {
                if let Some(cfg) = self.dag_bus {
                    let disp = cfg.bus_rsp_offset + (*ch as u32) * 8;
                    self.buf.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24]); // mov rax, [rsp + disp]
                    self.emit_u32(disp);
                    return Ok(());
                }
                self.buf.extend_from_slice(&[0x49, 0x8B, 0x0C, 0x24]); // mov rcx, [r12]
                self.emit_mov_rdx_imm(*ch);
                self.buf.extend_from_slice(&[0x41, 0xFF, 0x54, 0x24, 0x18]); // call [r12 + 24]
                Ok(())
            }
            Expr::Load(idx) => {
                self.compile_expr(idx, spill_idx)?;
                self.buf.extend_from_slice(&[0x25, 0xFF, 0x00, 0x00, 0x00]); // and eax, 255
                if self.mem_offset == 0 {
                    self.buf.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC7]); // mov rax, [r15 + rax*8]
                } else {
                    self.buf.extend_from_slice(&[0x49, 0x8B, 0x84, 0xC7]); // mov rax, [r15 + rax*8 + disp32]
                    self.emit_u32(self.mem_offset);
                }
                Ok(())
            }
            Expr::Store(idx, val) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(val, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x81, 0xE1, 0xFF, 0x00, 0x00, 0x00]); // and ecx, 255
                if self.mem_offset == 0 {
                    self.buf.extend_from_slice(&[0x49, 0x89, 0x04, 0xCF]); // mov [r15 + rcx*8], rax
                } else {
                    self.buf.extend_from_slice(&[0x49, 0x89, 0x84, 0xCF]); // mov [r15 + rcx*8 + disp32], rax
                    self.emit_u32(self.mem_offset);
                }
                Ok(())
            }
            Expr::ArenaLoad(idx) => {
                self.compile_expr(idx, spill_idx)?;
                self.buf.extend_from_slice(&[0x25, 0xFF, 0xFF, 0x0F, 0x00]); // and eax, 0xFFFFF
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                self.buf.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC3]); // mov rax, [r11 + rax*8]
                Ok(())
            }
            Expr::ArenaStore(idx, val) => {
                self.compile_expr(idx, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(val, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]); // and ecx, 0xFFFFF
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                self.buf.extend_from_slice(&[0x49, 0x89, 0x04, 0xCB]); // mov [r11 + rcx*8], rax
                Ok(())
            }
            Expr::ArenaDot(n, wb, xb) => {
                self.compile_expr(n, spill_idx)?;
                self.emit_spill_rax(spill_idx);
                self.compile_expr(wb, spill_idx + 1)?;
                self.emit_spill_rax(spill_idx + 1);
                self.compile_expr(xb, spill_idx + 2)?;
                self.emit_spill_rax(spill_idx + 2);
                self.buf.extend_from_slice(&[0x49, 0x89, 0xC2]); // mov r10, rax (xb)
                self.emit_load_rcx(spill_idx); // count
                // r9 = wb
                let wb_off = (32 + (spill_idx + 1) * 8) as u32;
                self.buf.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24]);
                self.emit_u32(wb_off);
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]); // and r9d, 0xFFFFF
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x0F, 0x00]); // and r10d, 0xFFFFF
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax

                let mut avx_done_patch = None;
                if self.enable_avx2 {
                    // Check rcx >= 4 && r9 + rcx <= 0x100000 && r10 + rcx <= 0x100000
                    self.buf.extend_from_slice(&[0x48, 0x83, 0xF9, 0x04]); // cmp rcx, 4
                    let s1 = self.emit_jcc_placeholder(0x82); // jb scalar
                    self.buf.extend_from_slice(&[0x4A, 0x8D, 0x04, 0x09]); // lea rax, [rcx + r9]
                    self.buf.extend_from_slice(&[0x48, 0x3D, 0x00, 0x00, 0x10, 0x00]); // cmp rax, 0x100000
                    let s2 = self.emit_jcc_placeholder(0x87); // ja scalar
                    self.buf.extend_from_slice(&[0x4B, 0x8D, 0x04, 0x11]); // lea rax, [r9*0? no: lea rax, [rcx + r10] -> 4A 8D 04 11]
                    // Fix: lea rax, [rcx + r10] = 4A 8D 04 11
                    let len_now = self.buf.len();
                    self.buf[len_now - 4] = 0x4A;
                    self.buf.extend_from_slice(&[0x48, 0x3D, 0x00, 0x00, 0x10, 0x00]); // cmp rax, 0x100000
                    let s3 = self.emit_jcc_placeholder(0x87); // ja scalar

                    // Save rcx in r8 for tail count
                    self.buf.extend_from_slice(&[0x49, 0x89, 0xC8]); // mov r8, rcx
                    self.buf.extend_from_slice(&[0x48, 0xC1, 0xE9, 0x02]); // shr rcx, 2 (chunks)
                    self.buf.extend_from_slice(&[0xC5, 0xFD, 0xEF, 0xC0]); // vpxor ymm0, ymm0, ymm0
                    self.buf.extend_from_slice(&[0xC5, 0xF5, 0xEF, 0xC9]); // vpxor ymm1, ymm1, ymm1

                    let vhead = self.buf.len();
                    self.buf.extend_from_slice(&[0xC4, 0x81, 0x7E, 0x6F, 0x14, 0xCB]); // vmovdqu ymm2, [r11 + r9*8]
                    self.buf.extend_from_slice(&[0xC4, 0x81, 0x7E, 0x6F, 0x1C, 0xD3]); // vmovdqu ymm3, [r11 + r10*8]
                    self.buf.extend_from_slice(&[0xC5, 0xF5, 0xEB, 0xCA]); // vpor ymm1, ymm1, ymm2
                    self.buf.extend_from_slice(&[0xC5, 0xF5, 0xEB, 0xCB]); // vpor ymm1, ymm1, ymm3
                    self.buf.extend_from_slice(&[0xC5, 0xED, 0xF4, 0xD3]); // vpmuludq ymm2, ymm2, ymm3
                    self.buf.extend_from_slice(&[0xC5, 0xFD, 0xD4, 0xC2]); // vpaddq ymm0, ymm0, ymm2
                    self.buf.extend_from_slice(&[0x49, 0x83, 0xC1, 0x04]); // add r9, 4
                    self.buf.extend_from_slice(&[0x49, 0x83, 0xC2, 0x04]); // add r10, 4
                    self.buf.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
                    let jnz_rel = (vhead as isize) - ((self.buf.len() + 2) as isize);
                    self.buf.extend_from_slice(&[0x75, jnz_rel as i8 as u8]);

                    // High-32 guard
                    self.buf.extend_from_slice(&[0xC5, 0xF5, 0x73, 0xD1, 0x20]); // vpsrlq ymm1, ymm1, 32
                    self.buf.extend_from_slice(&[0xC4, 0xE2, 0x7D, 0x17, 0xC9]); // vptest ymm1, ymm1
                    let fb_patch = self.emit_jcc_placeholder(0x85); // jnz fallback_restore

                    // Reduce ymm0 -> rax
                    self.buf.extend_from_slice(&[0xC4, 0xE3, 0x7D, 0x39, 0xC1, 0x01]); // vextracti128 xmm1, ymm0, 1
                    self.buf.extend_from_slice(&[0xC5, 0xF9, 0xD4, 0xC1]); // vpaddq xmm0, xmm0, xmm1
                    self.buf.extend_from_slice(&[0xC5, 0xF9, 0x70, 0xC8, 0x4E]); // vpshufd xmm1, xmm0, 0x4E
                    self.buf.extend_from_slice(&[0xC5, 0xF9, 0xD4, 0xC1]); // vpaddq xmm0, xmm0, xmm1
                    self.buf.extend_from_slice(&[0xC4, 0xE1, 0xF9, 0x7E, 0xC0]); // vmovq rax, xmm0
                    self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper

                    // Tail rcx = r8 & 3
                    self.buf.extend_from_slice(&[0x4C, 0x89, 0xC1]); // mov rcx, r8
                    self.buf.extend_from_slice(&[0x83, 0xE1, 0x03]); // and ecx, 3
                    let tail_jmp = self.emit_jmp_placeholder();

                    // Fallback restore rcx, r9, r10
                    self.patch_rel32(fb_patch);
                    self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
                    self.emit_load_rcx(spill_idx);
                    self.buf.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24]);
                    self.emit_u32(wb_off);
                    let xb_off = (32 + (spill_idx + 2) * 8) as u32;
                    self.buf.extend_from_slice(&[0x4C, 0x8B, 0x94, 0x24]); // mov r10, [rsp + xb_off]
                    self.emit_u32(xb_off);
                    self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]); // and r9d, 0xFFFFF
                    self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x0F, 0x00]); // and r10d, 0xFFFFF
                    self.patch_rel32(s1);
                    self.patch_rel32(s2);
                    self.patch_rel32(s3);
                    self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                    avx_done_patch = Some(tail_jmp);
                }

                if let Some(tj) = avx_done_patch {
                    self.patch_rel32(tj);
                }
                // Scalar loop (also handles tail when avx2 jumped here with rax != 0 and rcx = tail)
                let shead = self.buf.len();
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let sdone = self.emit_jcc_placeholder(0x84); // jz sdone
                self.buf.extend_from_slice(&[0x4F, 0x8B, 0x04, 0xCB]); // mov r8, [r11 + r9*8]
                self.buf.extend_from_slice(&[0x4F, 0x0F, 0xAF, 0x04, 0xD3]); // imul r8, [r11 + r10*8]
                self.buf.extend_from_slice(&[0x4C, 0x01, 0xC0]); // add rax, r8
                self.buf.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]); // and r9d, 0xFFFFF
                self.buf.extend_from_slice(&[0x49, 0xFF, 0xC2]); // inc r10
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x0F, 0x00]); // and r10d, 0xFFFFF
                self.buf.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
                self.emit_jmp_to(shead);
                self.patch_rel32(sdone);
                Ok(())
            }
            Expr::App(f, a) => {
                if let Some((count, w_base, x_base)) = match_dot_loop(expr) {
                    if self.enable_avx2
                        && self.mem_offset == 0
                        && count >= 4
                        && w_base + count <= 256
                        && x_base + count <= 256
                    {
                        self.emit_dot_avx2(count, w_base, x_base);
                    } else {
                        self.emit_dot_scalar(count, w_base, x_base);
                    }
                    return Ok(());
                }
                match f.as_ref() {
                    Expr::Lam(_, _, body) => {
                        self.compile_expr(a, spill_idx)?;
                        self.emit_spill_rax(spill_idx);
                        self.env.push(EnvLoc::StackSlot(spill_idx));
                        let res = self.compile_expr(body, spill_idx + 1);
                        self.env.pop();
                        res
                    }
                    _ => Err("unexpected non-lambda application in JIT lowering".to_string()),
                }
            }
            Expr::Loop(n, init, body) => {
                if self.reg_loop_free && !has_io_or_loop(body) {
                    self.compile_expr(n, spill_idx)?;
                    self.buf.extend_from_slice(&[0x48, 0x89, 0xC3]); // mov rbx, rax
                    self.compile_expr(init, spill_idx)?;
                    self.buf.extend_from_slice(&[0x48, 0x89, 0xC5]); // mov rbp, rax

                    let loop_start = self.buf.len();
                    self.buf.extend_from_slice(&[0x48, 0x85, 0xDB]); // test rbx, rbx
                    let done_patch = self.emit_jcc_placeholder(0x84); // jz

                    self.reg_loop_free = false;
                    self.env.push(EnvLoc::RegRbp);
                    let res = self.compile_expr(body, spill_idx);
                    self.env.pop();
                    self.reg_loop_free = true;
                    res?;

                    self.buf.extend_from_slice(&[0x48, 0x89, 0xC5]); // mov rbp, rax
                    self.buf.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
                    self.emit_jmp_to(loop_start);

                    self.patch_rel32(done_patch);
                    self.buf.extend_from_slice(&[0x48, 0x89, 0xE8]); // mov rax, rbp
                    return Ok(());
                }

                let cnt_slot = spill_idx;
                let acc_slot = spill_idx + 1;

                self.compile_expr(n, spill_idx)?;
                self.emit_spill_rax(cnt_slot);

                self.compile_expr(init, spill_idx + 1)?;
                self.emit_spill_rax(acc_slot);

                let loop_start = self.buf.len();
                self.emit_load_rcx(cnt_slot);
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let done_patch = self.emit_jcc_placeholder(0x84); // jz

                self.env.push(EnvLoc::StackSlot(acc_slot));
                let res = self.compile_expr(body, spill_idx + 2);
                self.env.pop();
                res?;

                self.emit_spill_rax(acc_slot);
                self.emit_dec_slot(cnt_slot);
                self.emit_jmp_to(loop_start);

                self.patch_rel32(done_patch);
                self.emit_load_rax(acc_slot);
                Ok(())
            }
            Expr::WhileBounded(n, init, body) => {
                if self.reg_loop_free && !has_io_or_loop(body) {
                    self.compile_expr(n, spill_idx)?;
                    self.buf.extend_from_slice(&[0x48, 0x89, 0xC3]); // mov rbx, rax
                    self.compile_expr(init, spill_idx)?;
                    self.buf.extend_from_slice(&[0x48, 0x89, 0xC5]); // mov rbp, rax

                    let loop_start = self.buf.len();
                    self.buf.extend_from_slice(&[0x48, 0x85, 0xDB]); // test rbx, rbx
                    let done1 = self.emit_jcc_placeholder(0x84); // jz
                    self.buf.extend_from_slice(&[0x48, 0x85, 0xED]); // test rbp, rbp
                    let done2 = self.emit_jcc_placeholder(0x89); // jns (bit 63 == 0 -> early exit!)

                    self.reg_loop_free = false;
                    self.env.push(EnvLoc::RegRbp);
                    let res = self.compile_expr(body, spill_idx);
                    self.env.pop();
                    self.reg_loop_free = true;
                    res?;

                    self.buf.extend_from_slice(&[0x48, 0x89, 0xC5]); // mov rbp, rax
                    self.buf.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
                    self.emit_jmp_to(loop_start);

                    self.patch_rel32(done1);
                    self.patch_rel32(done2);
                    self.buf.extend_from_slice(&[0x48, 0x89, 0xE8]); // mov rax, rbp
                    return Ok(());
                }

                let cnt_slot = spill_idx;
                let acc_slot = spill_idx + 1;

                self.compile_expr(n, spill_idx)?;
                self.emit_spill_rax(cnt_slot);
                self.compile_expr(init, spill_idx + 1)?;
                self.emit_spill_rax(acc_slot);

                let loop_start = self.buf.len();
                self.emit_load_rcx(cnt_slot);
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let done1 = self.emit_jcc_placeholder(0x84); // jz
                self.emit_load_rax(acc_slot);
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                let done2 = self.emit_jcc_placeholder(0x89); // jns (bit 63 == 0 -> early exit!)

                self.env.push(EnvLoc::StackSlot(acc_slot));
                let res = self.compile_expr(body, spill_idx + 2);
                self.env.pop();
                res?;

                self.emit_spill_rax(acc_slot);
                self.emit_dec_slot(cnt_slot);
                self.emit_jmp_to(loop_start);

                self.patch_rel32(done1);
                self.patch_rel32(done2);
                self.emit_load_rax(acc_slot);
                Ok(())
            }
            Expr::Lam(_, _, _) => Err("unexpected nested lambda in JIT lowering".to_string()),
        }
    }
}

pub fn compile_to_bytes(expr: &Expr) -> Result<Vec<u8>, String> {
    compile_to_bytes_impl(expr, std::arch::is_x86_feature_detected!("avx2"))
}

pub fn compile_to_bytes_scalar(expr: &Expr) -> Result<Vec<u8>, String> {
    compile_to_bytes_impl(expr, false)
}

fn compile_to_bytes_impl(expr: &Expr, enable_avx2: bool) -> Result<Vec<u8>, String> {
    let (body, initial_env) = match expr {
        Expr::Lam(_, _, b) => (b.as_ref(), vec![EnvLoc::RegR14]),
        other => (other, Vec::new()),
    };

    let spills = max_spill_depth(body);
    let need_frame = spills > 0 || uses_frame(body);

    let mut asm = if enable_avx2 {
        X64Asm::new(initial_env)
    } else {
        X64Asm::new_scalar(initial_env)
    };
    if !need_frame {
        asm.compile_expr(body, 0)?;
        asm.emit_u8(0xC3); // ret
        return Ok(asm.buf);
    }

    // Prologue: 5 pushes (40 bytes; entry rsp is 8 mod 16 -> now 0 mod 16)
    asm.buf.extend_from_slice(&[0x41, 0x54]); // push r12
    asm.buf.extend_from_slice(&[0x41, 0x56]); // push r14
    asm.buf.extend_from_slice(&[0x41, 0x57]); // push r15
    asm.buf.push(0x53); // push rbx
    asm.buf.push(0x55); // push rbp
    asm.buf.extend_from_slice(&[0x49, 0x89, 0xCE]); // mov r14, rcx (arg0)
    asm.buf.extend_from_slice(&[0x49, 0x89, 0xD4]); // mov r12, rdx (vtable)
    asm.buf.extend_from_slice(&[0x4D, 0x8B, 0x7C, 0x24, 0x08]); // mov r15, [r12 + 8] (mem)

    let spill_bytes = spills * 8;
    let frame_size = (32 + ((spill_bytes + 15) & !15)) as u32;
    asm.emit_sub_rsp(frame_size);

    asm.compile_expr(body, 0)?;

    // Epilogue
    asm.emit_add_rsp(frame_size);
    asm.buf.push(0x5D); // pop rbp
    asm.buf.push(0x5B); // pop rbx
    asm.buf.extend_from_slice(&[0x41, 0x5F]); // pop r15
    asm.buf.extend_from_slice(&[0x41, 0x5E]); // pop r14
    asm.buf.extend_from_slice(&[0x41, 0x5C]); // pop r12
    asm.emit_u8(0xC3); // ret

    Ok(asm.buf)
}

pub fn run_jit(expr: &Expr, arg0: u64, oracle_val: u64) -> Result<(u64, Vec<Event>, u64), String> {
    let bytes = compile_to_bytes(expr)?;
    let buf = JitBuffer::from_bytes(&bytes)?;
    let f = buf.as_fn();
    let mut mem = [0u64; 256];
    let mut arena = vec![0u64; crate::vm::ARENA_LEN];
    let mut ctx = JitCtx {
        events: Vec::new(),
        oracle_val,
    };
    let mut vtable = HostVTable {
        ctx: (&mut ctx as *mut JitCtx) as *mut u64,
        mem: mem.as_mut_ptr(),
        emit_fn: host_emit_collect,
        recv_fn: host_recv_collect,
        arena: arena.as_mut_ptr(),
    };
    let res = unsafe { f(arg0, &mut vtable as *mut HostVTable) };
    Ok((res, ctx.events, mem[0]))
}
