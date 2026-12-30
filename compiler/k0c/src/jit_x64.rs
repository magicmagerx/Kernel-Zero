#[cfg(any(windows, target_os = "linux"))]
use std::ffi::c_void;
#[cfg(any(windows, target_os = "linux"))]
use std::ptr;

use crate::ast::{Event, Expr};

#[repr(C)]
pub struct HostVTable {
    pub ctx: *mut u64,
    pub mem: *mut u64,
    pub emit_fn: HostEmitFn,
    pub recv_fn: HostRecvFn,
    pub arena: *mut u64,
}

/// Extended 64-byte DSP vtable (prefix-compatible with `HostVTable`).
/// Offsets: +0 ctx, +8 mem, +16 emit_fn, +24 recv_fn, +32 arena,
///          +40 weights, +48 in_ptr, +56 out_ptr.
#[allow(dead_code)]
#[repr(C)]
pub struct DspHostVTable {
    pub base: HostVTable,
    pub weights: *const u32,
    pub in_ptr: *const u32,
    pub out_ptr: *mut u32,
}

#[cfg(target_arch = "x86_64")]
pub type HostEmitFn = extern "win64" fn(ctx: *mut u64, ch: u64, payload: u64) -> u64;
#[cfg(not(target_arch = "x86_64"))]
pub type HostEmitFn = extern "C" fn(ctx: *mut u64, ch: u64, payload: u64) -> u64;
#[cfg(target_arch = "x86_64")]
pub type HostRecvFn = extern "win64" fn(ctx: *mut u64, ch: u64) -> u64;
#[cfg(not(target_arch = "x86_64"))]
pub type HostRecvFn = extern "C" fn(ctx: *mut u64, ch: u64) -> u64;

#[cfg(target_arch = "x86_64")]
pub type K0JitFn = unsafe extern "win64" fn(arg0: u64, vtable: *mut HostVTable) -> u64;
#[cfg(not(target_arch = "x86_64"))]
pub type K0JitFn = unsafe extern "C" fn(arg0: u64, vtable: *mut HostVTable) -> u64;
#[cfg(target_arch = "x86_64")]
pub type K0BatchFn =
    unsafe extern "win64" fn(arg0: u64, vtable: *mut HostVTable, iters: u64, out_chk: *mut u64) -> u64;
#[cfg(not(target_arch = "x86_64"))]
pub type K0BatchFn =
    unsafe extern "C" fn(arg0: u64, vtable: *mut HostVTable, iters: u64, out_chk: *mut u64) -> u64;

macro_rules! jit_callback {
    ($vis:vis fn $name:ident($($arg:ident: $arg_ty:ty),*) -> $ret:ty $body:block) => {
        #[cfg(target_arch = "x86_64")]
        $vis extern "win64" fn $name($($arg: $arg_ty),*) -> $ret $body
        #[cfg(not(target_arch = "x86_64"))]
        $vis extern "C" fn $name($($arg: $arg_ty),*) -> $ret $body
    };
}

#[cfg(windows)]
const MEM_COMMIT: u32 = 0x1000;
#[cfg(windows)]
const MEM_RESERVE: u32 = 0x2000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x8000;
#[cfg(windows)]
const PAGE_READWRITE: u32 = 0x04;
#[cfg(windows)]
const PAGE_EXECUTE_READ: u32 = 0x20;

#[cfg(windows)]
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
    #[cfg(target_os = "linux")]
    len: usize,
}

impl JitBuffer {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("cannot allocate empty JIT buffer".to_string());
        }
        #[cfg(windows)]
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

        #[cfg(target_os = "linux")]
        unsafe {
            const PROT_READ: i32 = 0x1;
            const PROT_WRITE: i32 = 0x2;
            const PROT_EXEC: i32 = 0x4;
            const MAP_PRIVATE: i32 = 0x02;
            const MAP_ANONYMOUS: i32 = 0x20;
            extern "C" {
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

            let len = bytes.len();
            let ptr = mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            );
            if ptr as isize == -1 {
                return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
            }
            ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast(), len);
            if mprotect(ptr, len, PROT_READ | PROT_EXEC) != 0 {
                let error = std::io::Error::last_os_error();
                munmap(ptr, len);
                return Err(format!("mprotect(PROT_READ|PROT_EXEC) failed: {error}"));
            }
            Ok(Self {
                ptr: ptr.cast(),
                len,
            })
        }

        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = bytes;
            Err("JIT memory is supported on Windows and Linux only".to_string())
        }
    }

    pub fn as_fn(&self) -> K0JitFn {
        unsafe { std::mem::transmute::<*const u8, K0JitFn>(self.ptr) }
    }

    pub fn as_batch_fn(&self) -> K0BatchFn {
        unsafe { std::mem::transmute::<*const u8, K0BatchFn>(self.ptr) }
    }
}

impl Drop for JitBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            #[cfg(windows)]
            unsafe {
                VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
            }
            #[cfg(target_os = "linux")]
            unsafe {
                extern "C" {
                    fn munmap(addr: *mut c_void, len: usize) -> i32;
                }
                munmap(self.ptr.cast(), self.len);
            }
        }
    }
}

pub struct JitCtx {
    pub events: Vec<Event>,
    pub oracle_val: u64,
}

jit_callback!(pub fn host_emit_collect(ctx: *mut u64, ch: u64, payload: u64) -> u64 {
    unsafe {
        let jctx = &mut *(ctx as *mut JitCtx);
        jctx.events.push(Event::Emit {
            channel: ch,
            payload,
        });
    }
    payload
});

jit_callback!(pub fn host_recv_collect(ctx: *mut u64, ch: u64) -> u64 {
    unsafe {
        let jctx = &mut *(ctx as *mut JitCtx);
        let v = jctx.oracle_val;
        jctx.events.push(Event::Recv {
            channel: ch,
            val: v,
        });
        v
    }
});

jit_callback!(pub fn host_emit_count(ctx: *mut u64, _ch: u64, payload: u64) -> u64 {
    unsafe {
        *ctx += 1;
    }
    payload
});

 jit_callback!(pub fn host_recv_zero(_ctx: *mut u64, _ch: u64) -> u64 {
    0
});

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
    let (wb, idx1) = match add_w.as_ref() {
        Expr::Add(w_base, idx1) => match w_base.as_ref() {
            Expr::Lit(wb) => (*wb, idx1.as_ref()),
            _ => return None,
        },
        Expr::Load(_) => (0u64, add_w.as_ref()),
        _ => return None,
    };
    let (xb, idx2) = match add_x.as_ref() {
        Expr::Add(x_base, idx2) => match x_base.as_ref() {
            Expr::Lit(xb) => (*xb, idx2.as_ref()),
            _ => return None,
        },
        Expr::Load(_) => (0u64, add_x.as_ref()),
        _ => return None,
    };
    if !matches!(idx1, Expr::Load(l) if matches!(l.as_ref(), Expr::Lit(254)))
        || !matches!(idx2, Expr::Load(l) if matches!(l.as_ref(), Expr::Lit(254)))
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
        Some((*count, wb, xb))
    } else {
        None
    }
}

fn is_cmov_leaf(e: &Expr) -> bool {
    matches!(e, Expr::Lit(_) | Expr::Var(_))
}

pub(crate) fn magic_u64(d: u64) -> Option<(u64, bool, u32)> {
    let two64: u128 = 1u128 << 64;
    let d128 = d as u128;
    let nc = two64 - 1 - (two64 % d128);
    for s in 0..64u32 {
        let two_p = 1u128 << (64 + s);
        let m = (two_p + d128 - 1) / d128;
        let e = m * d128 - two_p;
        if e == 0 || (two_p - 1) / e >= nc {
            if m < two64 {
                return Some((m as u64, false, s));
            } else if s >= 1 && m - two64 < two64 {
                return Some(((m - two64) as u64, true, s));
            }
        }
    }
    None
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
        | Expr::Mod(e1, e2) => has_io_or_loop(e1) || has_io_or_loop(e2),
        Expr::Ifz(c, t, f) | Expr::ArenaDot(c, t, f) | Expr::F32DotW(c, t, f) | Expr::F32DotA(c, t, f) | Expr::I8DotW(c, t, f) | Expr::I8DotA(c, t, f) => {
            has_io_or_loop(c) || has_io_or_loop(t) || has_io_or_loop(f)
        }
        Expr::App(f, a) => has_io_or_loop(f) || has_io_or_loop(a),
        Expr::Load(idx) | Expr::ArenaLoad(idx) | Expr::ArenaLoad8(idx) | Expr::FSqrt(idx) | Expr::FFromI(idx) | Expr::FToI(idx) | Expr::ArenaLoad32(idx) | Expr::WeightLoad32(idx) | Expr::InLoad32(idx) => has_io_or_loop(idx),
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
        | Expr::Mod(e1, e2) => max_spill_depth(e1).max(1 + max_spill_depth(e2)),
        Expr::Ifz(c, t, f) => max_spill_depth(c).max(max_spill_depth(t)).max(max_spill_depth(f)),
        Expr::Emit(_, e) | Expr::Load(e) | Expr::ArenaLoad(e) | Expr::ArenaLoad8(e) | Expr::FSqrt(e) | Expr::FFromI(e) | Expr::FToI(e) | Expr::ArenaLoad32(e) | Expr::WeightLoad32(e) | Expr::InLoad32(e) => max_spill_depth(e),
        Expr::App(f, a) => match f.as_ref() {
            Expr::Lam(_, _, body) => max_spill_depth(a).max(1 + max_spill_depth(body)),
            _ => 0,
        },
        Expr::Loop(n, init, body) | Expr::WhileBounded(n, init, body) => max_spill_depth(n)
            .max(1 + max_spill_depth(init))
            .max(2 + max_spill_depth(body)),
        Expr::ArenaDot(n, wb, xb) | Expr::F32DotW(n, wb, xb) | Expr::F32DotA(n, wb, xb) | Expr::I8DotW(n, wb, xb) | Expr::I8DotA(n, wb, xb) => max_spill_depth(n)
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
        | Expr::ArenaLoad8(_)
        | Expr::ArenaStore8(_, _)
        | Expr::ArenaDot(_, _, _)
        | Expr::ArenaLoad32(_)
        | Expr::ArenaStore32(_, _)
        | Expr::WeightLoad32(_)
        | Expr::InLoad32(_)
        | Expr::OutStore32(_, _)
        | Expr::F32DotW(_, _, _)
        | Expr::F32DotA(_, _, _)
        | Expr::I8DotW(_, _, _)
        | Expr::I8DotA(_, _, _)
        | Expr::Loop(_, _, _)
        | Expr::WhileBounded(_, _, _) => true,
        Expr::Lit(_) => false,
        Expr::FSqrt(e1) | Expr::FFromI(e1) | Expr::FToI(e1) => uses_frame(e1),
        Expr::Add(e1, e2)
        | Expr::Sub(e1, e2)
        | Expr::Mul(e1, e2)
        | Expr::FAdd(e1, e2)
        | Expr::FSub(e1, e2)
        | Expr::FMul(e1, e2)
        | Expr::FDiv(e1, e2)
        | Expr::FLt(e1, e2)
        | Expr::Eq(e1, e2)
        | Expr::Band(e1, e2)
        | Expr::Bor(e1, e2)
        | Expr::Shr(e1, e2)
        | Expr::Div(e1, e2)
        | Expr::Mod(e1, e2) => uses_frame(e1) || uses_frame(e2),
        Expr::Ifz(c, t, f) => uses_frame(c) || uses_frame(t) || uses_frame(f),
        Expr::App(f, a) => uses_frame(f) || uses_frame(a),
        Expr::Lam(_, _, _) => false,
    }
}

const REG_RAX: u8 = 0;
const REG_RCX: u8 = 1;
const REG_RDX: u8 = 2;
const REG_RBX: u8 = 3;
const REG_RSP: u8 = 4;
const REG_RBP: u8 = 5;
const REG_RSI: u8 = 6;
const REG_RDI: u8 = 7;
const REG_R8: u8 = 8;
const REG_R9: u8 = 9;
const REG_R10: u8 = 10;
const REG_R11: u8 = 11;
const REG_R13: u8 = 13;
const REG_R14: u8 = 14;
const REG_R15: u8 = 15;

const SCRATCH_POOL: u16 =
    (1 << REG_RAX) | (1 << REG_RCX) | (1 << REG_RDX) | (1 << REG_R8) | (1 << REG_R9) | (1 << REG_R10) | (1 << REG_R11);

fn alloc_reg(mask: u16) -> Option<u8> {
    if mask == 0 {
        None
    } else {
        Some(mask.trailing_zeros() as u8)
    }
}

fn has_arena_dot(e: &Expr) -> bool {
    match e {
        Expr::ArenaDot(_, _, _) => true,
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
        | Expr::ArenaStore8(a, b) => has_arena_dot(a) || has_arena_dot(b),
        Expr::Ifz(c, t, f) | Expr::Loop(c, t, f) | Expr::WhileBounded(c, t, f) => {
            has_arena_dot(c) || has_arena_dot(t) || has_arena_dot(f)
        }
        Expr::Emit(_, v) | Expr::Load(v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) | Expr::Lam(_, _, v) => {
            has_arena_dot(v)
        }
        _ => false,
    }
}

fn is_mem2reg_safe(e: &Expr) -> bool {
    match e {
        Expr::Var(_) | Expr::Lit(_) => true,
        Expr::Emit(_, _) | Expr::Recv(_) | Expr::Loop(_, _, _) | Expr::WhileBounded(_, _, _) => {
            false
        }
        Expr::Load(idx) => matches!(idx.as_ref(), Expr::Lit(_)),
        Expr::Store(idx, val) => matches!(idx.as_ref(), Expr::Lit(_)) && is_mem2reg_safe(val),
        Expr::ArenaLoad(idx) | Expr::ArenaLoad8(idx) | Expr::FSqrt(idx) | Expr::FFromI(idx) | Expr::FToI(idx) | Expr::ArenaLoad32(idx) | Expr::WeightLoad32(idx) | Expr::InLoad32(idx) => is_mem2reg_safe(idx),
        Expr::ArenaStore(idx, val) | Expr::ArenaStore8(idx, val) | Expr::ArenaStore32(idx, val) | Expr::OutStore32(idx, val) | Expr::FAdd(idx, val) | Expr::FSub(idx, val) | Expr::FMul(idx, val) | Expr::FDiv(idx, val) | Expr::FLt(idx, val) => is_mem2reg_safe(idx) && is_mem2reg_safe(val),
        Expr::ArenaDot(a, b, c) | Expr::F32DotW(a, b, c) | Expr::F32DotA(a, b, c) | Expr::I8DotW(a, b, c) | Expr::I8DotA(a, b, c) | Expr::Ifz(a, b, c) => {
            is_mem2reg_safe(a) && is_mem2reg_safe(b) && is_mem2reg_safe(c)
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
        | Expr::App(a, b) => is_mem2reg_safe(a) && is_mem2reg_safe(b),
        Expr::Lam(_, _, body) => is_mem2reg_safe(body),
    }
}

#[inline(never)]
fn select_hot_mem_slots(body: &Expr) -> Vec<(u64, bool)> {
    let mut counts = [(0u64, 0u32, false); 256];
    for (i, entry) in counts.iter_mut().enumerate() {
        entry.0 = i as u64;
    }
    collect_mem_slots(body, &mut counts);
    let mut hot: Vec<(u64, u32, bool)> = counts.into_iter().filter(|&(_, c, _)| c > 0).collect();
    hot.sort_by(|a, b| b.1.cmp(&a.1));
    hot.into_iter().take(4).map(|(s, _, w)| (s, w)).collect()
}

fn collect_mem_slots(e: &Expr, counts: &mut [(u64, u32, bool); 256]) {
    match e {
        Expr::Load(idx) => {
            if let Expr::Lit(k) = idx.as_ref() {
                let slot = (*k & 255) as usize;
                counts[slot].1 += 1;
            }
        }
        Expr::Store(idx, val) => {
            collect_mem_slots(val, counts);
            if let Expr::Lit(k) = idx.as_ref() {
                let slot = (*k & 255) as usize;
                counts[slot].1 += 1;
                counts[slot].2 = true;
            }
        }
        Expr::ArenaLoad(idx) | Expr::ArenaLoad8(idx) | Expr::FSqrt(idx) | Expr::FFromI(idx) | Expr::FToI(idx) | Expr::ArenaLoad32(idx) | Expr::WeightLoad32(idx) | Expr::InLoad32(idx) | Expr::Emit(_, idx) | Expr::Lam(_, _, idx) => {
            collect_mem_slots(idx, counts);
        }
        Expr::ArenaStore(a, b)
        | Expr::ArenaStore8(a, b)
        | Expr::ArenaStore32(a, b)
        | Expr::OutStore32(a, b)
        | Expr::FAdd(a, b)
        | Expr::FSub(a, b)
        | Expr::FMul(a, b)
        | Expr::FDiv(a, b)
        | Expr::FLt(a, b)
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
            collect_mem_slots(a, counts);
            collect_mem_slots(b, counts);
        }
        Expr::Ifz(a, b, c)
        | Expr::ArenaDot(a, b, c)
        | Expr::F32DotW(a, b, c)
        | Expr::F32DotA(a, b, c)
        | Expr::I8DotW(a, b, c)
        | Expr::I8DotA(a, b, c)
        | Expr::Loop(a, b, c)
        | Expr::WhileBounded(a, b, c) => {
            collect_mem_slots(a, counts);
            collect_mem_slots(b, counts);
            collect_mem_slots(c, counts);
        }
        Expr::Var(_) | Expr::Lit(_) | Expr::Recv(_) => {}
    }
}

#[derive(Clone, Copy)]
pub enum EnvLoc {
    RegR14,
    RegRbp,
    Reg(u8),
    StackSlot(usize),
}

#[derive(Clone, Copy)]
pub struct DagBusCfg {
    pub bus_rsp_offset: u32,
    pub sink_mask: u64,
}

fn avx2_available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

pub struct X64Asm {
    pub buf: Vec<u8>,
    env: Vec<EnvLoc>,
    reg_loop_free: bool,
    pub mem_offset: u32,
    pub enable_avx2: bool,
    pub dag_bus: Option<DagBusCfg>,
    mem_reg_map: Vec<(u64, u8)>,
    callee_saved_rsi_rdi: bool,
    pub spill_ops: usize,
    rsp_adjust: usize,
}

impl X64Asm {
    pub fn new(initial_env: Vec<EnvLoc>) -> Self {
        Self {
            buf: Vec::with_capacity(128),
            env: initial_env,
            reg_loop_free: true,
            mem_offset: 0,
            enable_avx2: avx2_available(),
            dag_bus: None,
            mem_reg_map: Vec::new(),
            callee_saved_rsi_rdi: false,
            spill_ops: 0,
            rsp_adjust: 0,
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
            mem_reg_map: Vec::new(),
            callee_saved_rsi_rdi: false,
            spill_ops: 0,
            rsp_adjust: 0,
        }
    }

    pub(crate) fn emit_dot_pub(&mut self, count: u64, w_base: u64, x_base: u64) {
        if self.enable_avx2 && self.mem_offset == 0 && count >= 4 && w_base + count <= 256 && x_base + count <= 256 {
            self.emit_dot_avx2(count, w_base, x_base);
        } else {
            self.emit_dot_scalar(count, w_base, x_base);
        }
    }

    pub(crate) fn emit_arena_dot_regs_pub(&mut self) {
        // Inputs: rcx = count, r9 = wb, r10 = xb, r13 = arena base. Output: rax.
        self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]); // and r9d, 0xFFFFF
        self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x0F, 0x00]); // and r10d, 0xFFFFF
        self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        let shead = self.buf.len();
        self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
        let sdone = self.emit_jcc_placeholder(0x84); // jz sdone
        self.buf.extend_from_slice(&[0x4F, 0x8B, 0x44, 0xCD, 0x00]); // mov r8, [r13 + r9*8 + 0]
        self.buf.extend_from_slice(&[0x4F, 0x0F, 0xAF, 0x44, 0xD5, 0x00]); // imul r8, [r13 + r10*8 + 0]
        self.buf.extend_from_slice(&[0x4C, 0x01, 0xC0]); // add rax, r8
        self.buf.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
        self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]);
        self.buf.extend_from_slice(&[0x49, 0xFF, 0xC2]); // inc r10
        self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x0F, 0x00]);
        self.buf.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
        self.emit_jmp_to(shead);
        self.patch_rel32(sdone);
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

    fn emit_mov_rdx_imm(&mut self, n: u64) {
        if n <= u32::MAX as u64 {
            self.emit_u8(0xBA);
            self.emit_u32(n as u32);
        } else {
            self.buf.extend_from_slice(&[0x48, 0xBA]);
            self.emit_u64(n);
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

    fn emit_load_rax(&mut self, slot: usize) {
        let disp = (32 + slot * 8 + self.rsp_adjust) as u32;
        self.buf.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24]);
        self.emit_u32(disp);
    }

    fn emit_load_rcx(&mut self, slot: usize) {
        let disp = (32 + slot * 8 + self.rsp_adjust) as u32;
        self.buf.extend_from_slice(&[0x48, 0x8B, 0x8C, 0x24]);
        self.emit_u32(disp);
    }

    fn emit_dec_slot(&mut self, slot: usize) {
        let disp = (32 + slot * 8 + self.rsp_adjust) as u32;
        self.buf.extend_from_slice(&[0x48, 0xFF, 0x8C, 0x24]);
        self.emit_u32(disp);
    }

    #[inline]
    fn rex(w: bool, r: u8, x: u8, b: u8) -> u8 {
        0x40 | (if w { 8 } else { 0 }) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3)
    }

    #[inline]
    fn modrm(m: u8, reg: u8, rm: u8) -> u8 {
        (m << 6) | ((reg & 7) << 3) | (rm & 7)
    }

    fn emit_push_reg(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 + (r & 7));
        self.rsp_adjust += 8;
    }

    fn emit_pop_reg(&mut self, r: u8) {
        if r >= 8 {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 + (r & 7));
        self.rsp_adjust -= 8;
    }

    fn emit_mov_rr(&mut self, dst: u8, src: u8) {
        if dst != src {
            self.emit_u8(Self::rex(true, src, 0, dst));
            self.emit_u8(0x89);
            self.emit_u8(Self::modrm(3, src, dst));
        }
    }

    fn emit_mov_ri(&mut self, dst: u8, imm: u64) {
        if imm == 0 {
            if dst >= 8 {
                self.emit_u8(Self::rex(false, dst, 0, dst));
            }
            self.emit_u8(0x31);
            self.emit_u8(Self::modrm(3, dst, dst));
        } else {
            self.emit_mov_ri_keep_flags(dst, imm);
        }
    }

    fn emit_mov_ri_keep_flags(&mut self, dst: u8, imm: u64) {
        if imm <= u32::MAX as u64 {
            if dst >= 8 {
                self.emit_u8(0x41);
            }
            self.emit_u8(0xB8 + (dst & 7));
            self.emit_u32(imm as u32);
        } else {
            self.emit_u8(Self::rex(true, 0, 0, dst));
            self.emit_u8(0xB8 + (dst & 7));
            self.emit_u64(imm);
        }
    }

    fn emit_alu_rr(&mut self, op: u8, dst: u8, src: u8) {
        self.emit_u8(Self::rex(true, src, 0, dst));
        self.emit_u8(op);
        self.emit_u8(Self::modrm(3, src, dst));
    }

    fn emit_alu_ri32(&mut self, ext: u8, dst: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.emit_u8(Self::rex(true, 0, 0, dst));
            self.emit_u8(0x83);
            self.emit_u8(Self::modrm(3, ext, dst));
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(Self::rex(true, 0, 0, dst));
            self.emit_u8(0x81);
            self.emit_u8(Self::modrm(3, ext, dst));
            self.emit_u32(imm as u32);
        }
    }

    fn emit_imul_rr(&mut self, dst: u8, src: u8) {
        self.emit_u8(Self::rex(true, dst, 0, src));
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_u8(Self::modrm(3, dst, src));
    }

    fn emit_imul_rri32(&mut self, dst: u8, src: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            self.emit_u8(Self::rex(true, dst, 0, src));
            self.emit_u8(0x6B);
            self.emit_u8(Self::modrm(3, dst, src));
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(Self::rex(true, dst, 0, src));
            self.emit_u8(0x69);
            self.emit_u8(Self::modrm(3, dst, src));
            self.emit_u32(imm as u32);
        }
    }

    fn emit_shift_ri(&mut self, ext: u8, dst: u8, imm: u8) {
        if imm == 0 {
            return;
        }
        self.emit_u8(Self::rex(true, 0, 0, dst));
        if imm == 1 {
            self.emit_u8(0xD1);
            self.emit_u8(Self::modrm(3, ext, dst));
        } else {
            self.emit_u8(0xC1);
            self.emit_u8(Self::modrm(3, ext, dst));
            self.emit_u8(imm);
        }
    }

    fn emit_lea_scale(&mut self, dst: u8, src: u8, scale_bits: u8) {
        self.emit_u8(Self::rex(true, dst, src, src));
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

    fn emit_test_rr(&mut self, a: u8, b: u8) {
        self.emit_u8(Self::rex(true, b, 0, a));
        self.emit_u8(0x85);
        self.emit_u8(Self::modrm(3, b, a));
    }

    fn emit_cmov(&mut self, cc: u8, dst: u8, src: u8) {
        self.emit_u8(Self::rex(true, dst, 0, src));
        self.emit_u8(0x0F);
        self.emit_u8(cc);
        self.emit_u8(Self::modrm(3, dst, src));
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

    fn emit_mov_load_r15(&mut self, dst: u8, disp: u32) {
        self.emit_u8(Self::rex(true, dst, 0, REG_R15));
        self.emit_u8(0x8B);
        self.emit_u8(0x87 | ((dst & 7) << 3));
        self.emit_u32(disp);
    }

    fn emit_mov_store_r15(&mut self, disp: u32, src: u8) {
        self.emit_u8(Self::rex(true, src, 0, REG_R15));
        self.emit_u8(0x89);
        self.emit_u8(0x87 | ((src & 7) << 3));
        self.emit_u32(disp);
    }

    fn emit_mov_load_r13(&mut self, dst: u8, disp: u32) {
        self.emit_u8(Self::rex(true, dst, 0, REG_R13));
        self.emit_u8(0x8B);
        self.emit_u8(0x85 | ((dst & 7) << 3));
        self.emit_u32(disp);
    }

    fn emit_mov_store_r13(&mut self, disp: u32, src: u8) {
        self.emit_u8(Self::rex(true, src, 0, REG_R13));
        self.emit_u8(0x89);
        self.emit_u8(0x85 | ((src & 7) << 3));
        self.emit_u32(disp);
    }

    fn emit_spill_reg(&mut self, reg: u8, slot: usize) {
        self.spill_ops += 1;
        let disp = (32 + slot * 8 + self.rsp_adjust) as u32;
        self.emit_u8(Self::rex(true, reg, 0, REG_RSP));
        self.emit_u8(0x89);
        self.emit_u8(0x84 | ((reg & 7) << 3));
        self.emit_u8(0x24);
        self.emit_u32(disp);
    }

    fn emit_load_reg(&mut self, reg: u8, slot: usize) {
        let disp = (32 + slot * 8 + self.rsp_adjust) as u32;
        self.emit_u8(Self::rex(true, reg, 0, REG_RSP));
        self.emit_u8(0x8B);
        self.emit_u8(0x84 | ((reg & 7) << 3));
        self.emit_u8(0x24);
        self.emit_u32(disp);
    }

    fn emit_magic_div_rax(&mut self, m: u64, add: bool, s: u32) {
        if !add {
            // mov rcx, m; mul rcx; mov rax, rdx; shr rax, s
            self.buf.extend_from_slice(&[0x48, 0xB9]);
            self.emit_u64(m);
            self.buf.extend_from_slice(&[0x48, 0xF7, 0xE1]); // mul rcx -> rdx:rax
            self.buf.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
            if s > 0 {
                self.buf.extend_from_slice(&[0x48, 0xC1, 0xE8, s as u8]); // shr rax, s
            }
        } else {
            // mov rcx, rax; mov rdx, m; mul rdx; sub rcx, rdx; shr rcx, 1; add rcx, rdx; shr rcx, (s-1); mov rax, rcx
            self.buf.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
            self.buf.extend_from_slice(&[0x48, 0xBA]); // mov rdx, m
            self.emit_u64(m);
            self.buf.extend_from_slice(&[0x48, 0xF7, 0xE2]); // mul rdx -> rdx:rax
            self.buf.extend_from_slice(&[0x48, 0x29, 0xD1]); // sub rcx, rdx
            self.buf.extend_from_slice(&[0x48, 0xD1, 0xE9]); // shr rcx, 1
            self.buf.extend_from_slice(&[0x48, 0x01, 0xD1]); // add rcx, rdx
            if s > 1 {
                self.buf.extend_from_slice(&[0x48, 0xC1, 0xE9, (s - 1) as u8]); // shr rcx, (s-1)
            }
            self.buf.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx
        }
    }

    fn emit_cmov_leaf_r9(&mut self, expr: &Expr) -> Result<(), String> {
        match expr {
            Expr::Lit(n) => {
                if *n == 0 {
                    self.buf.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d (WAIT: touches flags! Use mov r9d, 0!)
                    // Fix: xor touches flags! Overwrite with mov r9d, 0 (41 B9 00 00 00 00)
                    let len = self.buf.len();
                    self.buf.truncate(len - 3);
                    self.buf.extend_from_slice(&[0x41, 0xB9, 0, 0, 0, 0]);
                } else if *n <= u32::MAX as u64 {
                    self.buf.extend_from_slice(&[0x41, 0xB9]); // mov r9d, imm32
                    self.emit_u32(*n as u32);
                } else {
                    self.buf.extend_from_slice(&[0x49, 0xB9]); // mov r9, imm64
                    self.emit_u64(*n);
                }
                Ok(())
            }
            Expr::Var(idx) => {
                let pos = self
                    .env
                    .len()
                    .checked_sub(1 + (*idx as usize))
                    .ok_or_else(|| format!("unbound var @{idx} in cmov"))?;
                match self.env[pos] {
                    EnvLoc::RegR14 => self.buf.extend_from_slice(&[0x4D, 0x89, 0xF1]), // mov r9, r14
                    EnvLoc::RegRbp => self.buf.extend_from_slice(&[0x49, 0x89, 0xE9]), // mov r9, rbp
                    EnvLoc::Reg(r) => self.emit_mov_rr(REG_R9, r),
                    EnvLoc::StackSlot(slot) => {
                        let disp = (32 + slot * 8 + self.rsp_adjust) as u32;
                        self.buf.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24]); // mov r9, [rsp + disp]
                        self.emit_u32(disp);
                    }
                }
                Ok(())
            }
            _ => Err("non-leaf in emit_cmov_leaf_r9".to_string()),
        }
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

    fn emit_jcc_to(&mut self, opcode2: u8, target: usize) {
        let rel8 = (target as isize) - ((self.buf.len() + 2) as isize);
        if (-128..=127).contains(&rel8) {
            self.emit_u8(opcode2 - 0x10); // 0F 84 -> 74, 0F 85 -> 75, etc.
            self.emit_u8(rel8 as i8 as u8);
        } else {
            self.buf.extend_from_slice(&[0x0F, opcode2]);
            let next_ip = (self.buf.len() + 4) as isize;
            let rel = (target as isize - next_ip) as i32;
            self.buf.extend_from_slice(&rel.to_le_bytes());
        }
    }

    pub(crate) fn patch_rel32(&mut self, patch_pos: usize) {
        let target = self.buf.len() as isize;
        let next_ip = (patch_pos + 4) as isize;
        let rel = (target - next_ip) as i32;
        self.buf[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }

    pub fn compile_expr(&mut self, expr: &Expr, spill_idx: usize) -> Result<(), String> {
        self.compile_to_reg(expr, REG_RAX, SCRATCH_POOL, spill_idx)
    }

    fn emit_var_to_reg(&mut self, i: u64, dst: u8) -> Result<(), String> {
        let idx = (i as usize)
            .checked_add(1)
            .and_then(|k| self.env.len().checked_sub(k))
            .ok_or_else(|| format!("unbound De Bruijn index @{i} in JIT"))?;
        match self.env[idx] {
            EnvLoc::RegR14 => self.emit_mov_rr(dst, REG_R14),
            EnvLoc::RegRbp => self.emit_mov_rr(dst, REG_RBP),
            EnvLoc::Reg(r) => self.emit_mov_rr(dst, r),
            EnvLoc::StackSlot(slot) => self.emit_load_reg(dst, slot),
        }
        Ok(())
    }

    fn save_live_mask(&mut self, mask: u16) -> u16 {
        for r in 0..16u8 {
            if (mask & (1 << r)) != 0 {
                self.emit_push_reg(r);
            }
        }
        mask
    }

    fn restore_live_mask(&mut self, mask: u16) {
        for r in (0..16u8).rev() {
            if (mask & (1 << r)) != 0 {
                self.emit_pop_reg(r);
            }
        }
    }

    pub fn compile_to_reg(
        &mut self,
        expr: &Expr,
        dst: u8,
        free_mask: u16,
        spill_idx: usize,
    ) -> Result<(), String> {
        match expr {
            Expr::Lit(n) => {
                self.emit_mov_ri(dst, *n);
                Ok(())
            }
            Expr::Var(i) => self.emit_var_to_reg(*i, dst),
            Expr::Add(e1, e2) => {
                if let Expr::Lit(n) = e2.as_ref() {
                    if *n <= i32::MAX as u64 {
                        self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                        if *n != 0 {
                            self.emit_alu_ri32(0, dst, *n as i32);
                        }
                        return Ok(());
                    }
                }
                if let Expr::Lit(n) = e1.as_ref() {
                    if *n <= i32::MAX as u64 {
                        self.compile_to_reg(e2, dst, free_mask, spill_idx)?;
                        if *n != 0 {
                            self.emit_alu_ri32(0, dst, *n as i32);
                        }
                        return Ok(());
                    }
                }
                if let Some(tmp) = alloc_reg(free_mask & !(1 << dst)) {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.compile_to_reg(e2, tmp, free_mask & !(1 << dst), spill_idx)?;
                    self.emit_alu_rr(0x01, dst, tmp);
                } else {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.emit_spill_reg(dst, spill_idx);
                    self.compile_to_reg(e2, dst, free_mask, spill_idx + 1)?;
                    let tmp = if dst == REG_RCX { REG_RAX } else { REG_RCX };
                    self.emit_push_reg(tmp);
                    self.emit_load_reg(tmp, spill_idx);
                    self.emit_alu_rr(0x01, dst, tmp);
                    self.emit_pop_reg(tmp);
                }
                Ok(())
            }
            Expr::Sub(e1, e2) => {
                let mut pushed_zero = false;
                let zero_reg = if let Some(zr) = alloc_reg(free_mask & !(1 << dst)) {
                    zr
                } else {
                    pushed_zero = true;
                    if dst == REG_R9 { REG_R8 } else { REG_R9 }
                };
                if let Expr::Lit(n) = e2.as_ref() {
                    if *n <= i32::MAX as u64 {
                        self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                        if *n != 0 {
                            self.emit_alu_ri32(5, dst, *n as i32);
                            if pushed_zero {
                                self.emit_push_reg(zero_reg);
                            }
                            if zero_reg >= 8 {
                                self.emit_u8(0x41);
                            }
                            self.emit_u8(0xB8 + (zero_reg & 7));
                            self.emit_u32(0);
                            self.emit_cmov(0x42, dst, zero_reg);
                            if pushed_zero {
                                self.emit_pop_reg(zero_reg);
                            }
                        }
                        return Ok(());
                    }
                }
                if let Some(tmp) = alloc_reg(free_mask & !(1 << dst)) {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.compile_to_reg(e2, tmp, free_mask & !(1 << dst), spill_idx)?;
                    let zr = alloc_reg(free_mask & !(1 << dst) & !(1 << tmp));
                    let (zreg, need_push) = match zr {
                        Some(z) => (z, false),
                        None => (if dst != REG_R9 && tmp != REG_R9 { REG_R9 } else if dst != REG_R8 && tmp != REG_R8 { REG_R8 } else { REG_RDX }, true),
                    };
                    self.emit_alu_rr(0x29, dst, tmp); // sub dst, tmp
                    if need_push {
                        self.emit_push_reg(zreg);
                    }
                    if zreg >= 8 {
                        self.emit_u8(0x41);
                    }
                    self.emit_u8(0xB8 + (zreg & 7));
                    self.emit_u32(0);
                    self.emit_cmov(0x42, dst, zreg);
                    if need_push {
                        self.emit_pop_reg(zreg);
                    }
                } else {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.emit_spill_reg(dst, spill_idx);
                    let rhs_reg = if dst == REG_RCX { REG_RAX } else { REG_RCX };
                    self.emit_push_reg(rhs_reg);
                    self.compile_to_reg(e2, rhs_reg, free_mask, spill_idx + 1)?;
                    self.emit_load_reg(dst, spill_idx);
                    let zreg = if dst != REG_R9 && rhs_reg != REG_R9 { REG_R9 } else { REG_R8 };
                    self.emit_alu_rr(0x29, dst, rhs_reg);
                    self.emit_pop_reg(rhs_reg);
                    self.emit_push_reg(zreg);
                    if zreg >= 8 {
                        self.emit_u8(0x41);
                    }
                    self.emit_u8(0xB8 + (zreg & 7));
                    self.emit_u32(0);
                    self.emit_cmov(0x42, dst, zreg);
                    self.emit_pop_reg(zreg);
                }
                Ok(())
            }
            Expr::Mul(e1, e2) => {
                let imm_opt = match (e1.as_ref(), e2.as_ref()) {
                    (_, Expr::Lit(n)) if *n <= i32::MAX as u64 => Some((e1.as_ref(), *n)),
                    (Expr::Lit(n), _) if *n <= i32::MAX as u64 => Some((e2.as_ref(), *n)),
                    _ => None,
                };
                if let Some((other, n)) = imm_opt {
                    self.compile_to_reg(other, dst, free_mask, spill_idx)?;
                    match n {
                        0 => self.emit_mov_ri(dst, 0),
                        1 => {}
                        _ if n.is_power_of_two() => {
                            self.emit_shift_ri(4, dst, n.trailing_zeros() as u8)
                        }
                        3 => self.emit_lea_scale(dst, dst, 1),
                        5 => self.emit_lea_scale(dst, dst, 2),
                        9 => self.emit_lea_scale(dst, dst, 3),
                        _ => self.emit_imul_rri32(dst, dst, n as i32),
                    }
                    return Ok(());
                }
                if let Some(tmp) = alloc_reg(free_mask & !(1 << dst)) {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.compile_to_reg(e2, tmp, free_mask & !(1 << dst), spill_idx)?;
                    self.emit_imul_rr(dst, tmp);
                } else {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.emit_spill_reg(dst, spill_idx);
                    self.compile_to_reg(e2, dst, free_mask, spill_idx + 1)?;
                    let tmp = if dst == REG_RCX { REG_RAX } else { REG_RCX };
                    self.emit_push_reg(tmp);
                    self.emit_load_reg(tmp, spill_idx);
                    self.emit_imul_rr(dst, tmp);
                    self.emit_pop_reg(tmp);
                }
                Ok(())
            }
            Expr::Eq(e1, e2) => {
                if let Expr::Lit(n) = e2.as_ref() {
                    if *n <= i32::MAX as u64 {
                        self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                        self.emit_alu_ri32(7, dst, *n as i32);
                        self.emit_sete_reg(dst);
                        return Ok(());
                    }
                }
                if let Some(tmp) = alloc_reg(free_mask & !(1 << dst)) {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.compile_to_reg(e2, tmp, free_mask & !(1 << dst), spill_idx)?;
                    self.emit_alu_rr(0x39, dst, tmp);
                    self.emit_sete_reg(dst);
                } else {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.emit_spill_reg(dst, spill_idx);
                    self.compile_to_reg(e2, dst, free_mask, spill_idx + 1)?;
                    let tmp = if dst == REG_RCX { REG_RAX } else { REG_RCX };
                    self.emit_push_reg(tmp);
                    self.emit_load_reg(tmp, spill_idx);
                    self.emit_alu_rr(0x39, tmp, dst);
                    self.emit_pop_reg(tmp);
                    self.emit_sete_reg(dst);
                }
                Ok(())
            }
            Expr::Band(e1, e2) => {
                let imm_opt = match (e1.as_ref(), e2.as_ref()) {
                    (_, Expr::Lit(n)) if *n <= i32::MAX as u64 => Some((e1.as_ref(), *n)),
                    (Expr::Lit(n), _) if *n <= i32::MAX as u64 => Some((e2.as_ref(), *n)),
                    _ => None,
                };
                if let Some((other, n)) = imm_opt {
                    self.compile_to_reg(other, dst, free_mask, spill_idx)?;
                    self.emit_alu_ri32(4, dst, n as i32);
                    return Ok(());
                }
                if let Some(tmp) = alloc_reg(free_mask & !(1 << dst)) {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.compile_to_reg(e2, tmp, free_mask & !(1 << dst), spill_idx)?;
                    self.emit_alu_rr(0x21, dst, tmp);
                } else {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.emit_spill_reg(dst, spill_idx);
                    self.compile_to_reg(e2, dst, free_mask, spill_idx + 1)?;
                    let tmp = if dst == REG_RCX { REG_RAX } else { REG_RCX };
                    self.emit_push_reg(tmp);
                    self.emit_load_reg(tmp, spill_idx);
                    self.emit_alu_rr(0x21, dst, tmp);
                    self.emit_pop_reg(tmp);
                }
                Ok(())
            }
            Expr::Bor(e1, e2) => {
                let imm_opt = match (e1.as_ref(), e2.as_ref()) {
                    (_, Expr::Lit(n)) if *n <= i32::MAX as u64 => Some((e1.as_ref(), *n)),
                    (Expr::Lit(n), _) if *n <= i32::MAX as u64 => Some((e2.as_ref(), *n)),
                    _ => None,
                };
                if let Some((other, n)) = imm_opt {
                    self.compile_to_reg(other, dst, free_mask, spill_idx)?;
                    if n != 0 {
                        self.emit_alu_ri32(1, dst, n as i32);
                    }
                    return Ok(());
                }
                if let Some(tmp) = alloc_reg(free_mask & !(1 << dst)) {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.compile_to_reg(e2, tmp, free_mask & !(1 << dst), spill_idx)?;
                    self.emit_alu_rr(0x09, dst, tmp);
                } else {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    self.emit_spill_reg(dst, spill_idx);
                    self.compile_to_reg(e2, dst, free_mask, spill_idx + 1)?;
                    let tmp = if dst == REG_RCX { REG_RAX } else { REG_RCX };
                    self.emit_push_reg(tmp);
                    self.emit_load_reg(tmp, spill_idx);
                    self.emit_alu_rr(0x09, dst, tmp);
                    self.emit_pop_reg(tmp);
                }
                Ok(())
            }
            Expr::Shr(e1, e2) => {
                if let Expr::Lit(n) = e2.as_ref() {
                    self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                    if *n >= 64 {
                        self.emit_mov_ri(dst, 0);
                    } else if *n > 0 {
                        self.emit_shift_ri(5, dst, *n as u8);
                    }
                    return Ok(());
                }
                let clobber = (1 << REG_RAX) | (1 << REG_RCX);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(e1, REG_RAX, free_mask | clobber, spill_idx)?;
                self.compile_to_reg(e2, REG_RCX, (free_mask | clobber) & !(1 << REG_RAX), spill_idx)?;
                self.buf.extend_from_slice(&[0x48, 0x83, 0xF9, 0x40]); // cmp rcx, 64
                let do_shr = self.emit_jcc_placeholder(0x82); // jb do_shr
                self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                let done = self.emit_jmp_placeholder();
                self.patch_rel32(do_shr);
                self.buf.extend_from_slice(&[0x48, 0xD3, 0xE8]); // shr rax, cl
                self.patch_rel32(done);
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::Div(e1, e2) => {
                if let Expr::Lit(d) = e2.as_ref() {
                    if *d == 0 {
                        self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                        self.emit_mov_ri(dst, 0);
                        return Ok(());
                    }
                    if *d == 1 {
                        return self.compile_to_reg(e1, dst, free_mask, spill_idx);
                    }
                    if d.is_power_of_two() {
                        self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                        self.emit_shift_ri(5, dst, d.trailing_zeros() as u8);
                        return Ok(());
                    }
                    if let Some((m, add, s)) = magic_u64(*d) {
                        let clobber = (1 << REG_RAX) | (1 << REG_RCX) | (1 << REG_RDX);
                        let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                        self.compile_to_reg(e1, REG_RAX, free_mask | clobber, spill_idx)?;
                        self.emit_magic_div_rax(m, add, s);
                        self.emit_mov_rr(dst, REG_RAX);
                        self.restore_live_mask(saved);
                        return Ok(());
                    }
                }
                let clobber = (1 << REG_RAX) | (1 << REG_RCX) | (1 << REG_RDX);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(e1, REG_RAX, free_mask | clobber, spill_idx)?;
                self.compile_to_reg(e2, REG_RCX, (free_mask | clobber) & !(1 << REG_RAX), spill_idx)?;
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let div_zero = self.emit_jcc_placeholder(0x84); // jz div_zero
                self.buf.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
                self.buf.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx
                let done = self.emit_jmp_placeholder();
                self.patch_rel32(div_zero);
                self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                self.patch_rel32(done);
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::Mod(e1, e2) => {
                if let Expr::Lit(d) = e2.as_ref() {
                    if *d == 0 || *d == 1 {
                        self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                        self.emit_mov_ri(dst, 0);
                        return Ok(());
                    }
                    if d.is_power_of_two() {
                        self.compile_to_reg(e1, dst, free_mask, spill_idx)?;
                        let mask = d - 1;
                        if mask <= i32::MAX as u64 {
                            self.emit_alu_ri32(4, dst, mask as i32);
                        } else if let Some(tmp) = alloc_reg(free_mask & !(1 << dst)) {
                            self.emit_mov_ri(tmp, mask);
                            self.emit_alu_rr(0x21, dst, tmp);
                        } else {
                            let tmp = if dst == REG_RCX { REG_RAX } else { REG_RCX };
                            self.emit_push_reg(tmp);
                            self.emit_mov_ri(tmp, mask);
                            self.emit_alu_rr(0x21, dst, tmp);
                            self.emit_pop_reg(tmp);
                        }
                        return Ok(());
                    }
                    if let Some((m, add, s)) = magic_u64(*d) {
                        let clobber = (1 << REG_RAX) | (1 << REG_RCX) | (1 << REG_RDX) | (1 << REG_R9);
                        let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                        self.compile_to_reg(e1, REG_RAX, free_mask | clobber, spill_idx)?;
                        self.buf.extend_from_slice(&[0x49, 0x89, 0xC1]); // mov r9, rax
                        self.emit_magic_div_rax(m, add, s);
                        self.buf.extend_from_slice(&[0x48, 0xB9]); // mov rcx, d
                        self.emit_u64(*d);
                        self.buf.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
                        self.buf.extend_from_slice(&[0x49, 0x29, 0xC1]); // sub r9, rax
                        self.emit_mov_rr(dst, REG_R9);
                        self.restore_live_mask(saved);
                        return Ok(());
                    }
                }
                let clobber = (1 << REG_RAX) | (1 << REG_RCX) | (1 << REG_RDX);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(e1, REG_RAX, free_mask | clobber, spill_idx)?;
                self.compile_to_reg(e2, REG_RCX, (free_mask | clobber) & !(1 << REG_RAX), spill_idx)?;
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let div_zero = self.emit_jcc_placeholder(0x84); // jz div_zero
                self.buf.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
                self.buf.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx
                self.buf.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
                let done = self.emit_jmp_placeholder();
                self.patch_rel32(div_zero);
                self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                self.patch_rel32(done);
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::Ifz(c, t, f) => {
                // Branchless CMOV fast path for pure leaf expressions (Var/Lit)
                if is_cmov_leaf(t) && is_cmov_leaf(f) {
                    let r9_live = (free_mask & (1 << REG_R9)) == 0 && dst != REG_R9;
                    if let Expr::Eq(a, b) = c.as_ref() {
                        if let Expr::Lit(n) = b.as_ref() {
                            if *n <= i32::MAX as u64 {
                                let tmp = alloc_reg(free_mask).unwrap_or(dst);
                                self.compile_to_reg(a, tmp, free_mask | (1 << tmp), spill_idx)?;
                                self.emit_alu_ri32(7, tmp, *n as i32);
                            } else {
                                let tmp1 = alloc_reg(free_mask).unwrap_or(dst);
                                if let Some(tmp2) = alloc_reg(free_mask & !(1 << tmp1)) {
                                    self.compile_to_reg(a, tmp1, free_mask | (1 << tmp1), spill_idx)?;
                                    self.compile_to_reg(b, tmp2, (free_mask | (1 << tmp1)) & !(1 << tmp1), spill_idx)?;
                                    self.emit_alu_rr(0x39, tmp1, tmp2);
                                } else {
                                    self.compile_to_reg(a, tmp1, free_mask | (1 << tmp1), spill_idx)?;
                                    self.emit_spill_reg(tmp1, spill_idx);
                                    let tmp2 = if tmp1 == REG_RCX { REG_RAX } else { REG_RCX };
                                    self.emit_push_reg(tmp2);
                                    self.compile_to_reg(b, tmp2, free_mask | (1 << tmp2), spill_idx + 1)?;
                                    self.emit_load_reg(tmp1, spill_idx);
                                    self.emit_alu_rr(0x39, tmp1, tmp2);
                                    self.emit_pop_reg(tmp2);
                                }
                            }
                        } else if let Some(tmp1) = alloc_reg(free_mask) {
                            if let Some(tmp2) = alloc_reg(free_mask & !(1 << tmp1)) {
                                self.compile_to_reg(a, tmp1, free_mask, spill_idx)?;
                                self.compile_to_reg(b, tmp2, free_mask & !(1 << tmp1), spill_idx)?;
                                self.emit_alu_rr(0x39, tmp1, tmp2);
                            } else {
                                self.compile_to_reg(a, tmp1, free_mask, spill_idx)?;
                                self.emit_spill_reg(tmp1, spill_idx);
                                let tmp2 = if tmp1 == REG_RCX { REG_RAX } else { REG_RCX };
                                self.emit_push_reg(tmp2);
                                self.compile_to_reg(b, tmp2, free_mask | (1 << tmp2), spill_idx + 1)?;
                                self.emit_load_reg(tmp1, spill_idx);
                                self.emit_alu_rr(0x39, tmp1, tmp2);
                                self.emit_pop_reg(tmp2);
                            }
                        } else {
                            self.compile_to_reg(a, dst, free_mask | (1 << dst), spill_idx)?;
                            self.emit_spill_reg(dst, spill_idx);
                            let tmp2 = if dst == REG_RCX { REG_RAX } else { REG_RCX };
                            self.emit_push_reg(tmp2);
                            self.compile_to_reg(b, tmp2, free_mask | (1 << tmp2), spill_idx + 1)?;
                            self.emit_load_reg(dst, spill_idx);
                            self.emit_alu_rr(0x39, dst, tmp2);
                            self.emit_pop_reg(tmp2);
                        }
                        if r9_live {
                            self.emit_push_reg(REG_R9);
                        }
                        match f.as_ref() {
                            Expr::Lit(n) => self.emit_mov_ri_keep_flags(dst, *n),
                            Expr::Var(i) => self.emit_var_to_reg(*i, dst)?,
                            _ => unreachable!(),
                        }
                        self.emit_cmov_leaf_r9(t)?;
                        self.emit_cmov(0x45, dst, REG_R9); // cmovne dst, r9
                        if r9_live {
                            self.emit_pop_reg(REG_R9);
                        }
                        return Ok(());
                    }
                    let c_reg = alloc_reg(free_mask).unwrap_or(dst);
                    self.compile_to_reg(c, c_reg, free_mask | (1 << c_reg), spill_idx)?;
                    self.emit_test_rr(c_reg, c_reg);
                    if r9_live {
                        self.emit_push_reg(REG_R9);
                    }
                    match f.as_ref() {
                        Expr::Lit(n) => self.emit_mov_ri_keep_flags(dst, *n),
                        Expr::Var(i) => self.emit_var_to_reg(*i, dst)?,
                        _ => unreachable!(),
                    }
                    self.emit_cmov_leaf_r9(t)?;
                    self.emit_cmov(0x44, dst, REG_R9); // cmove dst, r9
                    if r9_live {
                        self.emit_pop_reg(REG_R9);
                    }
                    return Ok(());
                }
                // Fused compare-branch for Ifz(Eq(a, b), t, f)
                if let Expr::Eq(a, b) = c.as_ref() {
                    if let Expr::Lit(n) = b.as_ref() {
                        if *n <= i32::MAX as u64 {
                            let tmp = alloc_reg(free_mask).unwrap_or(dst);
                            self.compile_to_reg(a, tmp, free_mask | (1 << tmp), spill_idx)?;
                            self.emit_alu_ri32(7, tmp, *n as i32);
                            let else_patch = self.emit_jcc_placeholder(0x84); // je else
                            self.compile_to_reg(t, dst, free_mask, spill_idx)?;
                            let end_patch = self.emit_jmp_placeholder();
                            self.patch_rel32(else_patch);
                            self.compile_to_reg(f, dst, free_mask, spill_idx)?;
                            self.patch_rel32(end_patch);
                            return Ok(());
                        }
                    }
                    let tmp1 = alloc_reg(free_mask).unwrap_or(dst);
                    if let Some(tmp2) = alloc_reg(free_mask & !(1 << tmp1)) {
                        self.compile_to_reg(a, tmp1, free_mask | (1 << tmp1), spill_idx)?;
                        self.compile_to_reg(b, tmp2, (free_mask | (1 << tmp1)) & !(1 << tmp1), spill_idx)?;
                        self.emit_alu_rr(0x39, tmp1, tmp2);
                    } else {
                        self.compile_to_reg(a, tmp1, free_mask | (1 << tmp1), spill_idx)?;
                        self.emit_spill_reg(tmp1, spill_idx);
                        let tmp2 = if tmp1 == REG_RCX { REG_RAX } else { REG_RCX };
                        self.emit_push_reg(tmp2);
                        self.compile_to_reg(b, tmp2, free_mask | (1 << tmp2), spill_idx + 1)?;
                        self.emit_load_reg(tmp1, spill_idx);
                        self.emit_alu_rr(0x39, tmp1, tmp2);
                        self.emit_pop_reg(tmp2);
                    }
                    let else_patch = self.emit_jcc_placeholder(0x84); // je else
                    self.compile_to_reg(t, dst, free_mask, spill_idx)?;
                    let end_patch = self.emit_jmp_placeholder();
                    self.patch_rel32(else_patch);
                    self.compile_to_reg(f, dst, free_mask, spill_idx)?;
                    self.patch_rel32(end_patch);
                    return Ok(());
                }
                let c_reg = alloc_reg(free_mask).unwrap_or(dst);
                self.compile_to_reg(c, c_reg, free_mask | (1 << c_reg), spill_idx)?;
                self.emit_test_rr(c_reg, c_reg);
                let else_patch = self.emit_jcc_placeholder(0x85); // jnz
                self.compile_to_reg(t, dst, free_mask, spill_idx)?;
                let end_patch = self.emit_jmp_placeholder();
                self.patch_rel32(else_patch);
                self.compile_to_reg(f, dst, free_mask, spill_idx)?;
                self.patch_rel32(end_patch);
                Ok(())
            }
            Expr::Emit(ch, e) => {
                self.compile_to_reg(e, REG_RAX, free_mask | (1 << REG_RAX), spill_idx)?;
                if let Some(cfg) = self.dag_bus {
                    let disp = cfg.bus_rsp_offset + (*ch as u32) * 8;
                    self.buf.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]); // mov [rsp + disp], rax
                    self.emit_u32(disp);
                    self.buf.extend_from_slice(&[0x49, 0x0F, 0xBA, 0xED, *ch as u8]); // bts r13, ch
                    if (cfg.sink_mask & (1u64 << *ch)) == 0 {
                        self.emit_mov_rr(dst, REG_RAX);
                        return Ok(());
                    }
                }
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask) & !(1 << dst));
                let align_pad = (saved.count_ones() % 2) == 1;
                if align_pad {
                    self.emit_sub_rsp(8);
                }
                self.buf.extend_from_slice(&[0x49, 0x89, 0xC0]); // mov r8, rax
                self.buf.extend_from_slice(&[0x49, 0x8B, 0x0C, 0x24]); // mov rcx, [r12]
                self.emit_mov_rdx_imm(*ch);
                self.buf.extend_from_slice(&[0x41, 0xFF, 0x54, 0x24, 0x10]); // call [r12 + 16]
                if align_pad {
                    self.emit_add_rsp(8);
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::Recv(ch) => {
                if let Some(cfg) = self.dag_bus {
                    let disp = cfg.bus_rsp_offset + (*ch as u32) * 8;
                    self.buf.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24]); // mov rax, [rsp + disp]
                    self.emit_u32(disp);
                    self.emit_mov_rr(dst, REG_RAX);
                    return Ok(());
                }
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask) & !(1 << dst));
                let align_pad = (saved.count_ones() % 2) == 1;
                if align_pad {
                    self.emit_sub_rsp(8);
                }
                self.buf.extend_from_slice(&[0x49, 0x8B, 0x0C, 0x24]); // mov rcx, [r12]
                self.emit_mov_rdx_imm(*ch);
                self.buf.extend_from_slice(&[0x41, 0xFF, 0x54, 0x24, 0x18]); // call [r12 + 24]
                if align_pad {
                    self.emit_add_rsp(8);
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::Load(idx) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let slot = *k & 255;
                    if let Some(&(_, reg)) = self.mem_reg_map.iter().find(|&&(s, _)| s == slot) {
                        self.emit_mov_rr(dst, reg);
                        return Ok(());
                    }
                    let disp = (slot as u32) * 8 + self.mem_offset;
                    self.emit_mov_load_r15(dst, disp);
                    return Ok(());
                }
                let clobber = 1 << REG_RAX;
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0x25, 0xFF, 0x00, 0x00, 0x00]); // and eax, 255
                if self.mem_offset == 0 {
                    self.buf.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC7]); // mov rax, [r15 + rax*8]
                } else {
                    self.buf.extend_from_slice(&[0x49, 0x8B, 0x84, 0xC7]); // mov rax, [r15 + rax*8 + disp32]
                    self.emit_u32(self.mem_offset);
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::Store(idx, val) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let slot = *k & 255;
                    if let Some(&(_, reg)) = self.mem_reg_map.iter().find(|&&(s, _)| s == slot) {
                        self.compile_to_reg(val, dst, free_mask, spill_idx)?;
                        self.emit_mov_rr(reg, dst);
                        return Ok(());
                    }
                    self.compile_to_reg(val, dst, free_mask, spill_idx)?;
                    let disp = (slot as u32) * 8 + self.mem_offset;
                    self.emit_mov_store_r15(disp, dst);
                    return Ok(());
                }
                let clobber = (1 << REG_RAX) | (1 << REG_RCX);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RCX, free_mask | clobber, spill_idx)?;
                self.compile_to_reg(val, REG_RAX, (free_mask | clobber) & !(1 << REG_RCX), spill_idx)?;
                self.buf.extend_from_slice(&[0x81, 0xE1, 0xFF, 0x00, 0x00, 0x00]); // and ecx, 255
                if self.mem_offset == 0 {
                    self.buf.extend_from_slice(&[0x49, 0x89, 0x04, 0xCF]); // mov [r15 + rcx*8], rax
                } else {
                    self.buf.extend_from_slice(&[0x49, 0x89, 0x84, 0xCF]); // mov [r15 + rcx*8 + disp32], rax
                    self.emit_u32(self.mem_offset);
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::ArenaLoad(idx) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    let disp = ((*k & 0xFFFFF) as u32) * 8;
                    if self.dag_bus.is_none() {
                        self.emit_mov_load_r13(dst, disp);
                    } else {
                        self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                        self.buf.extend_from_slice(&[0x49, 0x8B, 0x83]); // mov rax, [r11 + disp32]
                        self.emit_u32(disp);
                        self.emit_mov_rr(dst, REG_RAX);
                    }
                    return Ok(());
                }
                let clobber = 1 << REG_RAX;
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0x25, 0xFF, 0xFF, 0x0F, 0x00]); // and eax, 0xFFFFF
                if self.dag_bus.is_none() {
                    self.buf.extend_from_slice(&[0x49, 0x8B, 0x44, 0xC5, 0x00]); // mov rax, [r13 + rax*8 + 0]
                } else {
                    self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                    self.buf.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC3]); // mov rax, [r11 + rax*8]
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::ArenaStore(idx, val) => {
                if let Expr::Lit(k) = idx.as_ref() {
                    self.compile_to_reg(val, dst, free_mask, spill_idx)?;
                    let disp = ((*k & 0xFFFFF) as u32) * 8;
                    if self.dag_bus.is_none() {
                        self.emit_mov_store_r13(disp, dst);
                    } else {
                        self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                        self.emit_mov_rr(REG_RAX, dst);
                        self.buf.extend_from_slice(&[0x49, 0x89, 0x83]); // mov [r11 + disp32], rax
                        self.emit_u32(disp);
                    }
                    return Ok(());
                }
                let clobber = (1 << REG_RAX) | (1 << REG_RCX);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RCX, free_mask | clobber, spill_idx)?;
                self.compile_to_reg(val, REG_RAX, (free_mask | clobber) & !(1 << REG_RCX), spill_idx)?;
                self.buf.extend_from_slice(&[0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]); // and ecx, 0xFFFFF
                if self.dag_bus.is_none() {
                    self.buf.extend_from_slice(&[0x49, 0x89, 0x44, 0xCD, 0x00]); // mov [r13 + rcx*8 + 0], rax
                } else {
                    self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                    self.buf.extend_from_slice(&[0x49, 0x89, 0x04, 0xCB]); // mov [r11 + rcx*8], rax
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::ArenaLoad8(idx) => {
                let clobber = 1 << REG_RAX;
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0x25, 0xFF, 0xFF, 0x7F, 0x00]); // and eax, 0x7FFFFF
                if self.dag_bus.is_none() {
                    self.buf.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x44, 0x05, 0x00]); // movzx eax, byte [r13 + rax + 0]
                } else {
                    self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                    self.buf.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x04, 0x03]); // movzx eax, byte [r11 + rax]
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::ArenaStore8(idx, val) => {
                let clobber = (1 << REG_RAX) | (1 << REG_RCX);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RCX, free_mask | clobber, spill_idx)?;
                self.compile_to_reg(val, REG_RAX, (free_mask | clobber) & !(1 << REG_RCX), spill_idx)?;
                self.buf.extend_from_slice(&[0x81, 0xE1, 0xFF, 0xFF, 0x7F, 0x00]); // and ecx, 0x7FFFFF
                self.buf.extend_from_slice(&[0x25, 0xFF, 0x00, 0x00, 0x00]); // and eax, 0xFF
                if self.dag_bus.is_none() {
                    self.buf.extend_from_slice(&[0x41, 0x88, 0x44, 0x0D, 0x00]); // mov byte [r13 + rcx + 0], al
                } else {
                    self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                    self.buf.extend_from_slice(&[0x41, 0x88, 0x04, 0x0B]); // mov byte [r11 + rcx], al
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::ArenaDot(n, wb, xb) => {
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask) & !(1 << dst));
                self.compile_to_reg(n, REG_RAX, SCRATCH_POOL, spill_idx)?;
                self.emit_spill_reg(REG_RAX, spill_idx);
                self.compile_to_reg(wb, REG_RAX, SCRATCH_POOL, spill_idx + 1)?;
                self.emit_spill_reg(REG_RAX, spill_idx + 1);
                self.compile_to_reg(xb, REG_RAX, SCRATCH_POOL, spill_idx + 2)?;
                self.emit_spill_reg(REG_RAX, spill_idx + 2);
                self.buf.extend_from_slice(&[0x49, 0x89, 0xC2]); // mov r10, rax (xb)
                self.emit_load_rcx(spill_idx); // count
                let wb_off = (32 + (spill_idx + 1) * 8 + self.rsp_adjust) as u32;
                self.buf.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24]);
                self.emit_u32(wb_off);
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]); // and r9d, 0xFFFFF
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x0F, 0x00]); // and r10d, 0xFFFFF
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax

                let mut avx_done_patch = None;
                if self.enable_avx2 {
                    self.buf.extend_from_slice(&[0x48, 0x83, 0xF9, 0x04]); // cmp rcx, 4
                    let s1 = self.emit_jcc_placeholder(0x82); // jb scalar
                    self.buf.extend_from_slice(&[0x4A, 0x8D, 0x04, 0x09]); // lea rax, [rcx + r9]
                    self.buf.extend_from_slice(&[0x48, 0x3D, 0x00, 0x00, 0x10, 0x00]); // cmp rax, 0x100000
                    let s2 = self.emit_jcc_placeholder(0x87); // ja scalar
                    self.buf.extend_from_slice(&[0x4A, 0x8D, 0x04, 0x11]); // lea rax, [rcx + r10]
                    self.buf.extend_from_slice(&[0x48, 0x3D, 0x00, 0x00, 0x10, 0x00]); // cmp rax, 0x100000
                    let s3 = self.emit_jcc_placeholder(0x87); // ja scalar

                    self.buf.extend_from_slice(&[0x49, 0x89, 0xC8]); // mov r8, rcx
                    self.buf.extend_from_slice(&[0x48, 0xC1, 0xE9, 0x02]); // shr rcx, 2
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

                    self.buf.extend_from_slice(&[0xC5, 0xF5, 0x73, 0xD1, 0x20]); // vpsrlq ymm1, ymm1, 32
                    self.buf.extend_from_slice(&[0xC4, 0xE2, 0x7D, 0x17, 0xC9]); // vptest ymm1, ymm1
                    let fb_patch = self.emit_jcc_placeholder(0x85); // jnz fallback_restore

                    self.buf.extend_from_slice(&[0xC4, 0xE3, 0x7D, 0x39, 0xC1, 0x01]); // vextracti128 xmm1, ymm0, 1
                    self.buf.extend_from_slice(&[0xC5, 0xF9, 0xD4, 0xC1]); // vpaddq xmm0, xmm0, xmm1
                    self.buf.extend_from_slice(&[0xC5, 0xF9, 0x70, 0xC8, 0x4E]); // vpshufd xmm1, xmm0, 0x4E
                    self.buf.extend_from_slice(&[0xC5, 0xF9, 0xD4, 0xC1]); // vpaddq xmm0, xmm0, xmm1
                    self.buf.extend_from_slice(&[0xC4, 0xE1, 0xF9, 0x7E, 0xC0]); // vmovq rax, xmm0
                    self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper

                    self.buf.extend_from_slice(&[0x4C, 0x89, 0xC1]); // mov rcx, r8
                    self.buf.extend_from_slice(&[0x83, 0xE1, 0x03]); // and ecx, 3
                    let tail_jmp = self.emit_jmp_placeholder();

                    self.patch_rel32(fb_patch);
                    self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
                    self.emit_load_rcx(spill_idx);
                    self.buf.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24]);
                    self.emit_u32(wb_off);
                    let xb_off = (32 + (spill_idx + 2) * 8 + self.rsp_adjust) as u32;
                    self.buf.extend_from_slice(&[0x4C, 0x8B, 0x94, 0x24]); // mov r10, [rsp + xb_off]
                    self.emit_u32(xb_off);
                    self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]);
                    self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x0F, 0x00]);
                    self.patch_rel32(s1);
                    self.patch_rel32(s2);
                    self.patch_rel32(s3);
                    self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                    avx_done_patch = Some(tail_jmp);
                }

                if let Some(tj) = avx_done_patch {
                    self.patch_rel32(tj);
                }
                let shead = self.buf.len();
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let sdone = self.emit_jcc_placeholder(0x84); // jz sdone
                self.buf.extend_from_slice(&[0x4F, 0x8B, 0x04, 0xCB]); // mov r8, [r11 + r9*8]
                self.buf.extend_from_slice(&[0x4F, 0x0F, 0xAF, 0x04, 0xD3]); // imul r8, [r11 + r10*8]
                self.buf.extend_from_slice(&[0x4C, 0x01, 0xC0]); // add rax, r8
                self.buf.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x0F, 0x00]);
                self.buf.extend_from_slice(&[0x49, 0xFF, 0xC2]); // inc r10
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x0F, 0x00]);
                self.buf.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
                self.emit_jmp_to(shead);
                self.patch_rel32(sdone);
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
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
                    self.emit_mov_rr(dst, REG_RAX);
                    return Ok(());
                }
                match f.as_ref() {
                    Expr::Lam(_, _, body) => {
                        // Pin Let-bound variables in scratch registers not clobbered by Div/Mod/Shr.
                        let safe_pin_mask =
                            free_mask & ((1 << REG_R8) | (1 << REG_R10) | (1 << REG_R11)) & !(1 << dst);
                        if !has_io_or_loop(body) && !has_arena_dot(body) {
                            if let Some(pin_reg) = alloc_reg(safe_pin_mask) {
                                self.compile_to_reg(a, pin_reg, free_mask, spill_idx)?;
                                self.env.push(EnvLoc::Reg(pin_reg));
                                let res = self.compile_to_reg(
                                    body,
                                    dst,
                                    free_mask & !(1 << pin_reg),
                                    spill_idx,
                                );
                                self.env.pop();
                                return res;
                            }
                        }
                        let val_reg = alloc_reg(free_mask).unwrap_or(dst);
                        self.compile_to_reg(a, val_reg, free_mask, spill_idx)?;
                        self.emit_spill_reg(val_reg, spill_idx);
                        self.env.push(EnvLoc::StackSlot(spill_idx));
                        let res = self.compile_to_reg(body, dst, free_mask, spill_idx + 1);
                        self.env.pop();
                        res
                    }
                    _ => Err("unexpected non-lambda application in JIT lowering".to_string()),
                }
            }
            Expr::Loop(n, init, body) | Expr::WhileBounded(n, init, body) => {
                let is_while = matches!(expr, Expr::WhileBounded(_, _, _));
                if self.reg_loop_free && !has_io_or_loop(body) {
                    self.compile_to_reg(n, REG_RBX, free_mask, spill_idx)?;
                    self.compile_to_reg(init, REG_RBP, free_mask, spill_idx)?;

                    // Loop-local Mem2Reg promotion for hot constant mem[k] slots
                    let mut promoted: Vec<(u64, u8, bool)> = Vec::new();
                    let mut body_free_mask = free_mask;
                    if self.mem_reg_map.is_empty()
                        && self.dag_bus.is_none()
                        && self.mem_offset == 0
                        && is_mem2reg_safe(body)
                    {
                        let hot = select_hot_mem_slots(body);
                        let mut pool_buf = [0u8; 4];
                        let mut pool_len = 0usize;
                        if self.callee_saved_rsi_rdi {
                            pool_buf[pool_len] = REG_RSI;
                            pool_len += 1;
                            pool_buf[pool_len] = REG_RDI;
                            pool_len += 1;
                        }
                        if !has_arena_dot(body) {
                            if (body_free_mask & (1 << REG_R10)) != 0 {
                                pool_buf[pool_len] = REG_R10;
                                pool_len += 1;
                            }
                            if (body_free_mask & (1 << REG_R11)) != 0 {
                                pool_buf[pool_len] = REG_R11;
                                pool_len += 1;
                            }
                        }
                        for ((slot, written), &reg) in hot.into_iter().zip(pool_buf[..pool_len].iter()) {
                            self.emit_mov_load_r15(reg, (slot as u32) * 8);
                            self.mem_reg_map.push((slot, reg));
                            body_free_mask &= !(1 << reg);
                            promoted.push((slot, reg, written));
                        }
                    }

                    // Cost-gated 4x loop unrolling (Section 2.2) + macro-fused dec/jnz (Section 2.1)
                    let eligible_unroll4 = !is_while
                        && ast_node_count(body) <= 16
                        && !has_io_jit(body)
                        && !has_loop_jit(body)
                        && !has_arena_dot(body)
                        && !has_dynamic_div_mod(body);
                    let mut do_unroll4 = false;
                    if eligible_unroll4 {
                        let mut probe = X64Asm::new(self.env.clone());
                        probe.enable_avx2 = self.enable_avx2;
                        probe.mem_offset = self.mem_offset;
                        probe.dag_bus = self.dag_bus;
                        probe.mem_reg_map = self.mem_reg_map.clone();
                        probe.callee_saved_rsi_rdi = self.callee_saved_rsi_rdi;
                        probe.reg_loop_free = false;
                        probe.env.push(EnvLoc::RegRbp);
                        if probe.compile_to_reg(body, REG_RAX, body_free_mask, spill_idx).is_ok()
                            && probe.buf.len() <= 48
                            && probe.spill_ops == 0
                        {
                            do_unroll4 = true;
                        }
                    }

                    self.buf.extend_from_slice(&[0x48, 0x85, 0xDB]); // test rbx, rbx
                    let done1 = self.emit_jcc_placeholder(0x84); // jz done1
                    let done2 = if is_while {
                        self.buf.extend_from_slice(&[0x48, 0x85, 0xED]); // test rbp, rbp
                        Some(self.emit_jcc_placeholder(0x89)) // jns done2
                    } else {
                        None
                    };

                    if do_unroll4 {
                        // Save rem = rbx & 3 on stack, rbx = rbx >> 2
                        self.buf.extend_from_slice(&[0x48, 0x89, 0xD8]); // mov rax, rbx
                        self.buf.extend_from_slice(&[0x83, 0xE0, 0x03]); // and eax, 3
                        self.emit_push_reg(REG_RAX);
                        self.buf.extend_from_slice(&[0x48, 0xC1, 0xEB, 0x02]); // shr rbx, 2
                        let tail_check = self.emit_jcc_placeholder(0x84); // jz tail_check

                        let loop4_head = self.buf.len();
                        self.reg_loop_free = false;
                        self.env.push(EnvLoc::RegRbp);
                        for _ in 0..4 {
                            self.compile_to_reg(body, REG_RAX, body_free_mask, spill_idx)?;
                            self.emit_mov_rr(REG_RBP, REG_RAX);
                        }
                        self.env.pop();
                        self.reg_loop_free = true;
                        self.buf.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
                        self.emit_jcc_to(0x85, loop4_head); // jnz loop4_head (macro-fused!)

                        self.patch_rel32(tail_check);
                        self.emit_pop_reg(REG_RBX); // rbx = rem (0..3)
                        self.buf.extend_from_slice(&[0x48, 0x85, 0xDB]); // test rbx, rbx
                        let tail_done = self.emit_jcc_placeholder(0x84); // jz tail_done

                        let tail_head = self.buf.len();
                        self.reg_loop_free = false;
                        self.env.push(EnvLoc::RegRbp);
                        self.compile_to_reg(body, REG_RAX, body_free_mask, spill_idx)?;
                        self.env.pop();
                        self.reg_loop_free = true;
                        self.emit_mov_rr(REG_RBP, REG_RAX);
                        self.buf.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
                        self.emit_jcc_to(0x85, tail_head); // jnz tail_head (macro-fused!)
                        self.patch_rel32(tail_done);
                    } else {
                        let loop_start = self.buf.len();
                        self.reg_loop_free = false;
                        self.env.push(EnvLoc::RegRbp);
                        let res = self.compile_to_reg(body, REG_RAX, body_free_mask, spill_idx);
                        self.env.pop();
                        self.reg_loop_free = true;
                        res?;

                        self.emit_mov_rr(REG_RBP, REG_RAX);
                        self.buf.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
                        if is_while {
                            let d_end = self.emit_jcc_placeholder(0x84); // jz d_end
                            self.buf.extend_from_slice(&[0x48, 0x85, 0xED]); // test rbp, rbp
                            self.emit_jcc_to(0x88, loop_start); // js loop_start
                            self.patch_rel32(d_end);
                        } else {
                            self.emit_jcc_to(0x85, loop_start); // jnz loop_start (macro-fused!)
                        }
                    }

                    self.patch_rel32(done1);
                    if let Some(d2) = done2 {
                        self.patch_rel32(d2);
                    }
                    for &(slot, reg, written) in &promoted {
                        if written {
                            self.emit_mov_store_r15((slot as u32) * 8, reg);
                        }
                    }
                    self.mem_reg_map.clear();
                    self.emit_mov_rr(dst, REG_RBP);
                    return Ok(());
                }

                let cnt_slot = spill_idx;
                let acc_slot = spill_idx + 1;

                self.compile_to_reg(n, REG_RAX, free_mask, spill_idx)?;
                self.emit_spill_reg(REG_RAX, cnt_slot);

                self.compile_to_reg(init, REG_RAX, free_mask, spill_idx + 1)?;
                self.emit_spill_reg(REG_RAX, acc_slot);

                let loop_start = self.buf.len();
                self.emit_load_rcx(cnt_slot);
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let done1 = self.emit_jcc_placeholder(0x84); // jz
                let done2 = if is_while {
                    self.emit_load_rax(acc_slot);
                    self.buf.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                    Some(self.emit_jcc_placeholder(0x89)) // jns
                } else {
                    None
                };

                self.env.push(EnvLoc::StackSlot(acc_slot));
                let res = self.compile_to_reg(body, REG_RAX, free_mask, spill_idx + 2);
                self.env.pop();
                res?;

                self.emit_spill_reg(REG_RAX, acc_slot);
                self.emit_dec_slot(cnt_slot);
                self.emit_jmp_to(loop_start);

                self.patch_rel32(done1);
                if let Some(d2) = done2 {
                    self.patch_rel32(d2);
                }
                self.emit_load_reg(dst, acc_slot);
                Ok(())
            }
            Expr::FAdd(a, b) | Expr::FSub(a, b) | Expr::FMul(a, b) | Expr::FDiv(a, b) | Expr::FLt(a, b) => {
                let clobber = (1 << REG_RAX) | (1 << REG_RCX);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(a, REG_RAX, free_mask | clobber, spill_idx)?;
                self.emit_spill_reg(REG_RAX, spill_idx);
                self.compile_to_reg(b, REG_RCX, free_mask | clobber, spill_idx + 1)?;
                self.emit_load_rax(spill_idx);
                self.buf.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0]); // movd xmm0, eax
                self.buf.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC9]); // movd xmm1, ecx
                match expr {
                    Expr::FAdd(_, _) => {
                        self.buf.extend_from_slice(&[0xF3, 0x0F, 0x58, 0xC1]); // addss xmm0, xmm1
                        self.buf.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                    }
                    Expr::FSub(_, _) => {
                        self.buf.extend_from_slice(&[0xF3, 0x0F, 0x5C, 0xC1]); // subss xmm0, xmm1
                        self.buf.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                    }
                    Expr::FMul(_, _) => {
                        self.buf.extend_from_slice(&[0xF3, 0x0F, 0x59, 0xC1]); // mulss xmm0, xmm1
                        self.buf.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                    }
                    Expr::FDiv(_, _) => {
                        self.buf.extend_from_slice(&[0xF3, 0x0F, 0x5E, 0xC1]); // divss xmm0, xmm1
                        self.buf.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                    }
                    Expr::FLt(_, _) => {
                        self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                        self.buf.extend_from_slice(&[0x0F, 0x2E, 0xC8]); // ucomiss xmm1, xmm0
                        self.buf.extend_from_slice(&[0x0F, 0x97, 0xC0]); // seta al (b > a, false on NaN)
                    }
                    _ => unreachable!(),
                }
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::FSqrt(a) => {
                let clobber = 1 << REG_RAX;
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(a, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0]); // movd xmm0, eax
                self.buf.extend_from_slice(&[0xF3, 0x0F, 0x51, 0xC0]); // sqrtss xmm0, xmm0
                self.buf.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::FFromI(a) => {
                let clobber = 1 << REG_RAX;
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(a, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0xF3, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2ss xmm0, rax
                self.buf.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::FToI(a) => {
                let clobber = 1 << REG_RAX;
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(a, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0]); // movd xmm0, eax
                self.buf.extend_from_slice(&[0x0F, 0x57, 0xC9]); // xorps xmm1, xmm1
                self.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
                self.buf.extend_from_slice(&[0x0F, 0x2E, 0xC1]); // ucomiss xmm0, xmm1
                self.buf.extend_from_slice(&[0x76, 0x05]); // jbe +5 (skip if <=0 or NaN)
                self.buf.extend_from_slice(&[0xF3, 0x48, 0x0F, 0x2C, 0xC0]); // cvttss2si rax, xmm0
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::ArenaLoad32(idx) => {
                let clobber = (1 << REG_RAX) | (1 << REG_R11);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0x25, 0xFF, 0xFF, 0x1F, 0x00]); // and eax, 0x1FFFFF
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                self.buf.extend_from_slice(&[0x41, 0x8B, 0x04, 0x83]); // mov eax, dword [r11 + rax*4]
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::ArenaStore32(idx, val) => {
                let clobber = (1 << REG_RAX) | (1 << REG_RCX) | (1 << REG_R11);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RCX, free_mask | clobber, spill_idx)?;
                self.emit_spill_reg(REG_RCX, spill_idx);
                self.compile_to_reg(val, REG_RAX, free_mask | clobber, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x81, 0xE1, 0xFF, 0xFF, 0x1F, 0x00]); // and ecx, 0x1FFFFF
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32]
                self.buf.extend_from_slice(&[0x41, 0x89, 0x04, 0x8B]); // mov dword [r11 + rcx*4], eax
                self.buf.extend_from_slice(&[0x89, 0xC0]); // mov eax, eax
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::WeightLoad32(idx) => {
                let clobber = (1 << REG_RAX) | (1 << REG_R11);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x28]); // mov r11, [r12 + 40]
                self.buf.extend_from_slice(&[0x41, 0x8B, 0x04, 0x83]); // mov eax, dword [r11 + rax*4]
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::InLoad32(idx) => {
                let clobber = (1 << REG_RAX) | (1 << REG_R11);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RAX, free_mask | clobber, spill_idx)?;
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x30]); // mov r11, [r12 + 48]
                self.buf.extend_from_slice(&[0x41, 0x8B, 0x04, 0x83]); // mov eax, dword [r11 + rax*4]
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::OutStore32(idx, val) => {
                let clobber = (1 << REG_RAX) | (1 << REG_RCX) | (1 << REG_R11);
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask & clobber) & !(1 << dst));
                self.compile_to_reg(idx, REG_RCX, free_mask | clobber, spill_idx)?;
                self.emit_spill_reg(REG_RCX, spill_idx);
                self.compile_to_reg(val, REG_RAX, free_mask | clobber, spill_idx + 1)?;
                self.emit_load_rcx(spill_idx);
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x38]); // mov r11, [r12 + 56]
                self.buf.extend_from_slice(&[0x41, 0x89, 0x04, 0x8B]); // mov dword [r11 + rcx*4], eax
                self.buf.extend_from_slice(&[0x89, 0xC0]); // mov eax, eax
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::F32DotW(n, wi, ai) | Expr::F32DotA(n, wi, ai) => {
                let is_w = matches!(expr, Expr::F32DotW(_, _, _));
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask) & !(1 << dst));
                self.compile_to_reg(n, REG_RAX, SCRATCH_POOL, spill_idx)?;
                self.emit_spill_reg(REG_RAX, spill_idx);
                self.compile_to_reg(wi, REG_RAX, SCRATCH_POOL, spill_idx + 1)?;
                self.emit_spill_reg(REG_RAX, spill_idx + 1);
                self.compile_to_reg(ai, REG_RAX, SCRATCH_POOL, spill_idx + 2)?;
                self.buf.extend_from_slice(&[0x49, 0x89, 0xC2]); // mov r10, rax (ai/a2)
                self.emit_load_rcx(spill_idx); // rcx = n
                let wi_off = (32 + (spill_idx + 1) * 8 + self.rsp_adjust) as u32;
                self.buf.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24]); // mov r9, [rsp + wi_off]
                self.emit_u32(wi_off);
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32] (arena)
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x1F, 0x00]); // and r10d, 0x1FFFFF
                if is_w {
                    self.buf.extend_from_slice(&[0x4D, 0x8B, 0x44, 0x24, 0x28]); // mov r8, [r12 + 40] (weights)
                    self.buf.extend_from_slice(&[0x4F, 0x8D, 0x0C, 0x88]); // lea r9, [r8 + r9*4]
                } else {
                    self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x1F, 0x00]); // and r9d, 0x1FFFFF
                    self.buf.extend_from_slice(&[0x4F, 0x8D, 0x0C, 0x8B]); // lea r9, [r11 + r9*4]
                }
                self.buf.extend_from_slice(&[0x4F, 0x8D, 0x14, 0x93]); // lea r10, [r11 + r10*4]
                self.buf.extend_from_slice(&[0x0F, 0x57, 0xC0]); // xorps xmm0, xmm0
                self.buf.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx (save n)
                self.buf.extend_from_slice(&[0x48, 0xC1, 0xE9, 0x02]); // shr rcx, 2
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let skip_vec = self.emit_jcc_placeholder(0x84); // jz reduce
                let vloop = self.buf.len();
                self.buf.extend_from_slice(&[0x41, 0x0F, 0x10, 0x09]); // movups xmm1, [r9]
                self.buf.extend_from_slice(&[0x41, 0x0F, 0x10, 0x12]); // movups xmm2, [r10]
                self.buf.extend_from_slice(&[0x0F, 0x59, 0xCA]); // mulps xmm1, xmm2
                self.buf.extend_from_slice(&[0x0F, 0x58, 0xC1]); // addps xmm0, xmm1
                self.buf.extend_from_slice(&[0x49, 0x83, 0xC1, 0x10]); // add r9, 16
                self.buf.extend_from_slice(&[0x49, 0x83, 0xC2, 0x10]); // add r10, 16
                self.buf.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
                let jnz_rel = (vloop as isize) - ((self.buf.len() + 2) as isize);
                self.buf.extend_from_slice(&[0x75, jnz_rel as i8 as u8]);
                self.patch_rel32(skip_vec);
                // Pairwise reduce: (a0+a1) + (a2+a3)
                self.buf.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC8, 0xB1]); // pshufd xmm1, xmm0, 0xB1
                self.buf.extend_from_slice(&[0x0F, 0x58, 0xC1]); // addps xmm0, xmm1
                self.buf.extend_from_slice(&[0x0F, 0x12, 0xC8]); // movhlps xmm1, xmm0
                self.buf.extend_from_slice(&[0xF3, 0x0F, 0x58, 0xC1]); // addss xmm0, xmm1
                // Scalar tail (rax & 3)
                self.buf.extend_from_slice(&[0x83, 0xE0, 0x03]); // and eax, 3
                let skip_tail = self.emit_jcc_placeholder(0x84); // jz done
                let tloop = self.buf.len();
                self.buf.extend_from_slice(&[0xF3, 0x41, 0x0F, 0x10, 0x09]); // movss xmm1, [r9]
                self.buf.extend_from_slice(&[0xF3, 0x41, 0x0F, 0x10, 0x12]); // movss xmm2, [r10]
                self.buf.extend_from_slice(&[0xF3, 0x0F, 0x59, 0xCA]); // mulss xmm1, xmm2
                self.buf.extend_from_slice(&[0xF3, 0x0F, 0x58, 0xC1]); // addss xmm0, xmm1
                self.buf.extend_from_slice(&[0x49, 0x83, 0xC1, 0x04]); // add r9, 4
                self.buf.extend_from_slice(&[0x49, 0x83, 0xC2, 0x04]); // add r10, 4
                self.buf.extend_from_slice(&[0x48, 0xFF, 0xC8]); // dec rax
                let tjnz = (tloop as isize) - ((self.buf.len() + 2) as isize);
                self.buf.extend_from_slice(&[0x75, tjnz as i8 as u8]);
                self.patch_rel32(skip_tail);
                self.buf.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::I8DotW(n, wi, ai) | Expr::I8DotA(n, wi, ai) => {
                let is_w = matches!(expr, Expr::I8DotW(_, _, _));
                let saved = self.save_live_mask((SCRATCH_POOL & !free_mask) & !(1 << dst));
                self.compile_to_reg(n, REG_RAX, SCRATCH_POOL, spill_idx)?;
                self.emit_spill_reg(REG_RAX, spill_idx);
                self.compile_to_reg(wi, REG_RAX, SCRATCH_POOL, spill_idx + 1)?;
                self.emit_spill_reg(REG_RAX, spill_idx + 1);
                self.compile_to_reg(ai, REG_RAX, SCRATCH_POOL, spill_idx + 2)?;
                self.buf.extend_from_slice(&[0x49, 0x89, 0xC2]); // mov r10, rax (ai/a2)
                self.emit_load_rcx(spill_idx); // rcx = n
                let wi_off = (32 + (spill_idx + 1) * 8 + self.rsp_adjust) as u32;
                self.buf.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24]); // mov r9, [rsp + wi_off]
                self.emit_u32(wi_off);
                self.buf.extend_from_slice(&[0x4D, 0x8B, 0x5C, 0x24, 0x20]); // mov r11, [r12 + 32] (arena)
                self.buf.extend_from_slice(&[0x41, 0x81, 0xE2, 0xFF, 0xFF, 0x7F, 0x00]); // and r10d, 0x7FFFFF
                if is_w {
                    self.buf.extend_from_slice(&[0x4D, 0x8B, 0x44, 0x24, 0x28]); // mov r8, [r12 + 40] (weights)
                    self.buf.extend_from_slice(&[0x4D, 0x01, 0xC1]); // add r9, r8
                } else {
                    self.buf.extend_from_slice(&[0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x7F, 0x00]); // and r9d, 0x7FFFFF
                    self.buf.extend_from_slice(&[0x4D, 0x01, 0xD9]); // add r9, r11
                }
                self.buf.extend_from_slice(&[0x4D, 0x01, 0xDA]); // add r10, r11
                self.buf.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (acc: i32)
                self.buf.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
                let skip_loop = self.emit_jcc_placeholder(0x84); // jz done
                let bloop = self.buf.len();
                self.buf.extend_from_slice(&[0x41, 0x0F, 0xBE, 0x01]); // movsx eax, byte ptr [r9]
                self.buf.extend_from_slice(&[0x41, 0x0F, 0xBE, 0x12]); // movsx edx, byte ptr [r10]
                self.buf.extend_from_slice(&[0x0F, 0xAF, 0xC2]); // imul eax, edx
                self.buf.extend_from_slice(&[0x41, 0x01, 0xC0]); // add r8d, eax
                self.buf.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
                self.buf.extend_from_slice(&[0x49, 0xFF, 0xC2]); // inc r10
                self.buf.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
                let jnz_rel = (bloop as isize) - ((self.buf.len() + 2) as isize);
                self.buf.extend_from_slice(&[0x75, jnz_rel as i8 as u8]);
                self.patch_rel32(skip_loop);
                self.buf.extend_from_slice(&[0x49, 0x63, 0xC0]); // movsxd rax, r8d
                self.emit_mov_rr(dst, REG_RAX);
                self.restore_live_mask(saved);
                Ok(())
            }
            Expr::Lam(_, _, _) => Err("unexpected nested lambda in JIT lowering".to_string()),
        }
    }
}

pub fn compile_to_bytes(expr: &Expr) -> Result<Vec<u8>, String> {
    crate::jit_x64_ssa::compile_to_bytes_ssa(expr).or_else(|_| compile_to_bytes_tree(expr))
}

#[allow(dead_code)]
pub fn compile_to_bytes_tree(expr: &Expr) -> Result<Vec<u8>, String> {
    compile_to_bytes_impl(expr, avx2_available()).map(|(b, _)| b)
}

pub fn compile_to_bytes_scalar(expr: &Expr) -> Result<Vec<u8>, String> {
    compile_to_bytes_impl(expr, false).map(|(b, _)| b)
}

fn ast_node_count(e: &Expr) -> usize {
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
        | Expr::OutStore32(a, b) => 1 + ast_node_count(a) + ast_node_count(b),
        Expr::Ifz(a, b, c)
        | Expr::Loop(a, b, c)
        | Expr::WhileBounded(a, b, c)
        | Expr::ArenaDot(a, b, c) | Expr::F32DotW(a, b, c) | Expr::F32DotA(a, b, c) | Expr::I8DotW(a, b, c) | Expr::I8DotA(a, b, c) => 1 + ast_node_count(a) + ast_node_count(b) + ast_node_count(c),
        Expr::Emit(_, v) | Expr::Load(v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) | Expr::FSqrt(v) | Expr::FFromI(v) | Expr::FToI(v) | Expr::ArenaLoad32(v) | Expr::WeightLoad32(v) | Expr::InLoad32(v) | Expr::Lam(_, _, v) => {
            1 + ast_node_count(v)
        }
    }
}

fn has_dynamic_div_mod(e: &Expr) -> bool {
    match e {
        Expr::Div(a, b) | Expr::Mod(a, b) => {
            let const_ok = matches!(b.as_ref(), Expr::Lit(d) if *d == 0 || *d == 1 || d.is_power_of_two() || magic_u64(*d).is_some());
            !const_ok || has_dynamic_div_mod(a) || has_dynamic_div_mod(b)
        }
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b)
        | Expr::App(a, b)
        | Expr::Store(a, b)
        | Expr::ArenaStore(a, b)
        | Expr::ArenaStore8(a, b) => has_dynamic_div_mod(a) || has_dynamic_div_mod(b),
        Expr::Ifz(a, b, c)
        | Expr::Loop(a, b, c)
        | Expr::WhileBounded(a, b, c)
        | Expr::ArenaDot(a, b, c) => {
            has_dynamic_div_mod(a) || has_dynamic_div_mod(b) || has_dynamic_div_mod(c)
        }
        Expr::Emit(_, v) | Expr::Load(v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) | Expr::Lam(_, _, v) => {
            has_dynamic_div_mod(v)
        }
        _ => false,
    }
}

#[allow(dead_code)]
pub fn jit_codegen_stats(expr: &Expr) -> Result<(usize, usize), String> {
    compile_to_bytes_impl(expr, avx2_available())
        .map(|(b, spills)| (b.len(), spills))
}

/// Compile a Pure/State Kern0 expression into a fused native batch-loop function:
/// `fn(arg0: u64, vtable: *mut HostVTable, iters: u64, out_chk: *mut u64) -> u64` (returns `last`).
/// Emits callee-saved prologue/epilogue and base pointer pinning once per batch,
/// loops inline via macro-fused `dec/jnz`, and applies cost-gated 4x unrolling on eligible kernels.
pub fn compile_batch_x64(expr: &Expr) -> Result<Vec<u8>, String> {
    let enable_avx2 = avx2_available();
    let (body, initial_env) = match expr {
        Expr::Lam(_, _, b) => (b.as_ref(), vec![EnvLoc::RegR14]),
        other => (other, Vec::new()),
    };
    if has_io_jit(body) {
        return Err("compile_batch_x64 requires Pure or State kernel (no Agent I/O)".to_string());
    }

    let inner_loops = has_loop_jit(body);
    let spills = max_spill_depth(body);
    let need_r13 = uses_arena_jit(body);
    let need_r14 = !initial_env.is_empty() && uses_var_jit(body);
    let need_r15 = uses_mem_jit(body);

    // Probe single-body size for Section 2.2 cost-gated 4x batch unrolling
    let eligible_unroll4 = !inner_loops
        && ast_node_count(body) <= 16
        && !has_arena_dot(body)
        && !has_dynamic_div_mod(body);
    let mut do_unroll4 = false;
    if eligible_unroll4 {
        let mut probe = if enable_avx2 {
            X64Asm::new(initial_env.clone())
        } else {
            X64Asm::new_scalar(initial_env.clone())
        };
        probe.callee_saved_rsi_rdi = false;
        if probe.compile_to_reg(body, REG_RAX, SCRATCH_POOL, 3).is_ok()
            && probe.buf.len() <= 48
            && probe.spill_ops == 0
        {
            do_unroll4 = true;
        }
    }

    let mut asm = if enable_avx2 {
        X64Asm::new(initial_env)
    } else {
        X64Asm::new_scalar(initial_env)
    };
    asm.callee_saved_rsi_rdi = inner_loops;

    // Minimal callee-saved prologue once for the entire batch
    let mut pushed: Vec<u8> = Vec::with_capacity(7);
    if need_r13 { pushed.push(13); }
    if need_r14 { pushed.push(14); }
    if need_r15 { pushed.push(15); }
    pushed.push(REG_RBX);
    pushed.push(REG_RBP);
    if inner_loops {
        pushed.push(REG_RSI);
        pushed.push(REG_RDI);
    }
    for &r in &pushed {
        asm.emit_push_reg(r);
    }

    if need_r14 {
        asm.buf.extend_from_slice(&[0x49, 0x89, 0xCE]); // mov r14, rcx (arg0)
    }
    if need_r15 {
        asm.buf.extend_from_slice(&[0x4C, 0x8B, 0x7A, 0x08]); // mov r15, [rdx + 8] (mem)
    }
    if need_r13 {
        asm.buf.extend_from_slice(&[0x4C, 0x8B, 0x6A, 0x20]); // mov r13, [rdx + 32] (arena)
    }

    // Reserve frame: slot 0 = out_chk (r9), slot 1 = iters (when inner_loops), slot 2 = chk (when inner_loops), slot 3+ = spills
    let spill_bytes = (spills + 3) * 8;
    let align_extra = if (pushed.len() % 2) == 0 { 8 } else { 0 };
    let frame_size = (32 + ((spill_bytes + 15) & !15) + align_extra) as u32;
    asm.emit_sub_rsp(frame_size);

    // Save out_chk (r9) at [rsp + 32]
    asm.buf.extend_from_slice(&[0x4C, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp + 32], r9

    if inner_loops {
        // Store iters (r8) at [rsp + 40], chk=0 at [rsp + 48], last=0 in [rsp + 56]
        asm.buf.extend_from_slice(&[0x4C, 0x89, 0x44, 0x24, 0x28]); // mov [rsp + 40], r8
        asm.buf.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]); // mov qword [rsp + 48], 0
        asm.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (last = 0)
        asm.buf.extend_from_slice(&[0x4D, 0x85, 0xC0]); // test r8, r8
        let done_patch = asm.emit_jcc_placeholder(0x84); // jz done

        let loop_head = asm.buf.len();
        asm.compile_to_reg(body, REG_RAX, SCRATCH_POOL, 3)?;
        asm.buf.extend_from_slice(&[0x48, 0x01, 0x44, 0x24, 0x30]); // add [rsp + 48], rax
        asm.buf.extend_from_slice(&[0x48, 0xFF, 0x4C, 0x24, 0x28]); // dec qword [rsp + 40]
        asm.emit_jcc_to(0x85, loop_head); // jnz loop_head

        asm.patch_rel32(done_patch);
        // Load chk -> rcx, out_chk -> rdx, store [rdx] = rcx (rax already holds last!)
        asm.buf.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x30]); // mov rcx, [rsp + 48]
        asm.buf.extend_from_slice(&[0x48, 0x8B, 0x54, 0x24, 0x20]); // mov rdx, [rsp + 32]
        asm.buf.extend_from_slice(&[0x48, 0x89, 0x0A]); // mov [rdx], rcx
    } else {
        // Use rbx = iters, rbp = chk (both free across body!)
        asm.buf.extend_from_slice(&[0x4C, 0x89, 0xC3]); // mov rbx, r8 (iters)
        asm.buf.extend_from_slice(&[0x31, 0xED]); // xor ebp, ebp (chk = 0)
        asm.buf.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (last = 0)
        asm.buf.extend_from_slice(&[0x48, 0x85, 0xDB]); // test rbx, rbx
        let done_patch = asm.emit_jcc_placeholder(0x84); // jz done

        if do_unroll4 {
            asm.buf.extend_from_slice(&[0x48, 0x89, 0xD8]); // mov rax, rbx
            asm.buf.extend_from_slice(&[0x83, 0xE0, 0x03]); // and eax, 3
            asm.emit_push_reg(REG_RAX);
            asm.buf.extend_from_slice(&[0x48, 0xC1, 0xEB, 0x02]); // shr rbx, 2
            let tail_check = asm.emit_jcc_placeholder(0x84); // jz tail_check

            let loop4_head = asm.buf.len();
            for _ in 0..4 {
                asm.compile_to_reg(body, REG_RAX, SCRATCH_POOL, 3)?;
                asm.buf.extend_from_slice(&[0x48, 0x01, 0xC5]); // add rbp, rax
            }
            asm.buf.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
            asm.emit_jcc_to(0x85, loop4_head); // jnz loop4_head

            asm.patch_rel32(tail_check);
            asm.emit_pop_reg(REG_RBX); // rem (0..3)
            asm.buf.extend_from_slice(&[0x48, 0x85, 0xDB]); // test rbx, rbx
            let tail_done = asm.emit_jcc_placeholder(0x84); // jz tail_done

            let tail_head = asm.buf.len();
            asm.compile_to_reg(body, REG_RAX, SCRATCH_POOL, 3)?;
            asm.buf.extend_from_slice(&[0x48, 0x01, 0xC5]); // add rbp, rax
            asm.buf.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
            asm.emit_jcc_to(0x85, tail_head); // jnz tail_head
            asm.patch_rel32(tail_done);
        } else {
            let loop_head = asm.buf.len();
            asm.compile_to_reg(body, REG_RAX, SCRATCH_POOL, 3)?;
            asm.buf.extend_from_slice(&[0x48, 0x01, 0xC5]); // add rbp, rax
            asm.buf.extend_from_slice(&[0x48, 0xFF, 0xCB]); // dec rbx
            asm.emit_jcc_to(0x85, loop_head); // jnz loop_head
        }

        asm.patch_rel32(done_patch);
        asm.buf.extend_from_slice(&[0x48, 0x8B, 0x54, 0x24, 0x20]); // mov rdx, [rsp + 32]
        asm.buf.extend_from_slice(&[0x48, 0x89, 0x2A]); // mov [rdx], rbp
    }

    asm.emit_add_rsp(frame_size);
    for &r in pushed.iter().rev() {
        asm.emit_pop_reg(r);
    }
    asm.emit_u8(0xC3); // ret
    Ok(asm.buf)
}

fn has_io_jit(e: &Expr) -> bool {
    match e {
        Expr::Emit(_, _) | Expr::Recv(_) => true,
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
        | Expr::ArenaStore8(a, b) => has_io_jit(a) || has_io_jit(b),
        Expr::Ifz(c, t, f) | Expr::Loop(c, t, f) | Expr::WhileBounded(c, t, f) | Expr::ArenaDot(c, t, f) => {
            has_io_jit(c) || has_io_jit(t) || has_io_jit(f)
        }
        Expr::Load(v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) | Expr::Lam(_, _, v) => has_io_jit(v),
        _ => false,
    }
}

fn has_loop_jit(e: &Expr) -> bool {
    if match_dot_loop(e).is_some() {
        return false;
    }
    match e {
        Expr::Loop(_, _, _) | Expr::WhileBounded(_, _, _) => true,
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
        | Expr::ArenaStore8(a, b) | Expr::FAdd(a, b) | Expr::FSub(a, b) | Expr::FMul(a, b) | Expr::FDiv(a, b) | Expr::FLt(a, b) | Expr::ArenaStore32(a, b) | Expr::OutStore32(a, b) => has_loop_jit(a) || has_loop_jit(b),
        Expr::Ifz(c, t, f) | Expr::ArenaDot(c, t, f) | Expr::F32DotW(c, t, f) | Expr::F32DotA(c, t, f) | Expr::I8DotW(c, t, f) | Expr::I8DotA(c, t, f) => {
            has_loop_jit(c) || has_loop_jit(t) || has_loop_jit(f)
        }
        Expr::Emit(_, v) | Expr::Load(v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) | Expr::FSqrt(v) | Expr::FFromI(v) | Expr::FToI(v) | Expr::ArenaLoad32(v) | Expr::WeightLoad32(v) | Expr::InLoad32(v) | Expr::Lam(_, _, v) => {
            has_loop_jit(v)
        }
        _ => false,
    }
}

fn uses_mem_jit(e: &Expr) -> bool {
    if match_dot_loop(e).is_some() {
        return true;
    }
    match e {
        Expr::Load(_) | Expr::Store(_, _) => true,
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
        | Expr::ArenaStore(a, b)
        | Expr::ArenaStore8(a, b) | Expr::FAdd(a, b) | Expr::FSub(a, b) | Expr::FMul(a, b) | Expr::FDiv(a, b) | Expr::FLt(a, b) | Expr::ArenaStore32(a, b) | Expr::OutStore32(a, b) => uses_mem_jit(a) || uses_mem_jit(b),
        Expr::Ifz(c, t, f) | Expr::Loop(c, t, f) | Expr::WhileBounded(c, t, f) | Expr::ArenaDot(c, t, f) | Expr::F32DotW(c, t, f) | Expr::F32DotA(c, t, f) | Expr::I8DotW(c, t, f) | Expr::I8DotA(c, t, f) => {
            uses_mem_jit(c) || uses_mem_jit(t) || uses_mem_jit(f)
        }
        Expr::Emit(_, v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) | Expr::FSqrt(v) | Expr::FFromI(v) | Expr::FToI(v) | Expr::ArenaLoad32(v) | Expr::WeightLoad32(v) | Expr::InLoad32(v) | Expr::Lam(_, _, v) => uses_mem_jit(v),
        _ => false,
    }
}

fn uses_arena_jit(e: &Expr) -> bool {
    match e {
        Expr::ArenaLoad(_) | Expr::ArenaStore(_, _) | Expr::ArenaLoad8(_) | Expr::ArenaStore8(_, _) | Expr::ArenaDot(_, _, _) | Expr::ArenaLoad32(_) | Expr::ArenaStore32(_, _) | Expr::WeightLoad32(_) | Expr::InLoad32(_) | Expr::OutStore32(_, _) | Expr::F32DotW(_, _, _) | Expr::F32DotA(_, _, _) | Expr::I8DotW(_, _, _) | Expr::I8DotA(_, _, _) => true,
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
        | Expr::Store(a, b) | Expr::FAdd(a, b) | Expr::FSub(a, b) | Expr::FMul(a, b) | Expr::FDiv(a, b) | Expr::FLt(a, b) => uses_arena_jit(a) || uses_arena_jit(b),
        Expr::Ifz(c, t, f) | Expr::Loop(c, t, f) | Expr::WhileBounded(c, t, f) => {
            uses_arena_jit(c) || uses_arena_jit(t) || uses_arena_jit(f)
        }
        Expr::Emit(_, v) | Expr::Load(v) | Expr::FSqrt(v) | Expr::FFromI(v) | Expr::FToI(v) | Expr::Lam(_, _, v) => uses_arena_jit(v),
        _ => false,
    }
}

fn uses_var_jit(e: &Expr) -> bool {
    if match_dot_loop(e).is_some() {
        return false;
    }
    match e {
        Expr::Var(_) => true,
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
        | Expr::ArenaStore8(a, b) | Expr::FAdd(a, b) | Expr::FSub(a, b) | Expr::FMul(a, b) | Expr::FDiv(a, b) | Expr::FLt(a, b) | Expr::ArenaStore32(a, b) | Expr::OutStore32(a, b) => uses_var_jit(a) || uses_var_jit(b),
        Expr::Ifz(c, t, f) | Expr::Loop(c, t, f) | Expr::WhileBounded(c, t, f) | Expr::ArenaDot(c, t, f) | Expr::F32DotW(c, t, f) | Expr::F32DotA(c, t, f) | Expr::I8DotW(c, t, f) | Expr::I8DotA(c, t, f) => {
            uses_var_jit(c) || uses_var_jit(t) || uses_var_jit(f)
        }
        Expr::Emit(_, v) | Expr::Load(v) | Expr::ArenaLoad(v) | Expr::ArenaLoad8(v) | Expr::FSqrt(v) | Expr::FFromI(v) | Expr::FToI(v) | Expr::ArenaLoad32(v) | Expr::WeightLoad32(v) | Expr::InLoad32(v) | Expr::Lam(_, _, v) => {
            uses_var_jit(v)
        }
        _ => false,
    }
}

fn compile_to_bytes_impl(expr: &Expr, enable_avx2: bool) -> Result<(Vec<u8>, usize), String> {
    let (body, initial_env) = match expr {
        Expr::Lam(_, _, b) => (b.as_ref(), vec![EnvLoc::RegR14]),
        other => (other, Vec::new()),
    };

    let spills = max_spill_depth(body);
    let need_r12 = has_io_jit(body) || uses_arena_jit(body);
    let need_r13 = uses_arena_jit(body);
    let need_r14 = !initial_env.is_empty() && uses_var_jit(body);
    let need_r15 = uses_mem_jit(body);
    let need_loop_regs = has_loop_jit(body);

    let mut body_asm = if enable_avx2 {
        X64Asm::new(initial_env)
    } else {
        X64Asm::new_scalar(initial_env)
    };
    body_asm.callee_saved_rsi_rdi = need_loop_regs;
    body_asm.compile_expr(body, 0)?;

    let need_stack_frame = body_asm.spill_ops > 0 || has_io_jit(body);
    if !need_stack_frame && !need_r12 && !need_r13 && !need_r14 && !need_r15 && !need_loop_regs {
        body_asm.emit_u8(0xC3); // ret
        return Ok((body_asm.buf, body_asm.spill_ops));
    }

    let mut asm = X64Asm::new(Vec::new());
    let mut pushed: Vec<u8> = Vec::with_capacity(8);
    if need_r12 { pushed.push(12); }
    if need_r13 { pushed.push(13); }
    if need_r14 { pushed.push(14); }
    if need_r15 { pushed.push(15); }
    if need_loop_regs {
        pushed.push(REG_RBX);
        pushed.push(REG_RBP);
        pushed.push(REG_RSI);
        pushed.push(REG_RDI);
    }

    for &r in &pushed {
        asm.emit_push_reg(r);
    }
    if need_r14 {
        asm.buf.extend_from_slice(&[0x49, 0x89, 0xCE]); // mov r14, rcx (arg0)
    }
    if need_r12 {
        asm.buf.extend_from_slice(&[0x49, 0x89, 0xD4]); // mov r12, rdx (vtable)
    }
    if need_r15 {
        // rdx still holds vtable!
        asm.buf.extend_from_slice(&[0x4C, 0x8B, 0x7A, 0x08]); // mov r15, [rdx + 8] (mem)
    }
    if need_r13 {
        asm.buf.extend_from_slice(&[0x4C, 0x8B, 0x6A, 0x20]); // mov r13, [rdx + 32] (arena)
    }

    let frame_size = if need_stack_frame {
        let spill_bytes = spills * 8;
        let align_extra = if (pushed.len() % 2) == 0 { 8 } else { 0 };
        (32 + ((spill_bytes + 15) & !15) + align_extra) as u32
    } else {
        0
    };
    if frame_size > 0 {
        asm.emit_sub_rsp(frame_size);
    }

    asm.buf.extend_from_slice(&body_asm.buf);

    if frame_size > 0 {
        asm.emit_add_rsp(frame_size);
    }
    for &r in pushed.iter().rev() {
        asm.emit_pop_reg(r);
    }
    asm.emit_u8(0xC3); // ret

    Ok((asm.buf, body_asm.spill_ops))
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

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
pub fn run_jit_dsp(
    expr: &Expr,
    arg0: u64,
    mem: &mut [u64; 256],
    arena: &mut [u64],
    weights: &[u32],
    in_buf: &[u32],
    out_buf: &mut [u32],
) -> Result<u64, String> {
    let bytes = compile_to_bytes(expr)?;
    let jit = JitBuffer::from_bytes(&bytes)?;
    let mut ctx_val = 0u64;
    let mut vt = DspHostVTable {
        base: HostVTable {
            ctx: &mut ctx_val as *mut u64,
            mem: mem.as_mut_ptr(),
            emit_fn: noop_emit,
            recv_fn: noop_recv,
            arena: arena.as_mut_ptr(),
        },
        weights: weights.as_ptr(),
        in_ptr: in_buf.as_ptr(),
        out_ptr: out_buf.as_mut_ptr(),
    };
    let f = jit.as_fn();
    Ok(unsafe { f(arg0, (&mut vt as *mut DspHostVTable) as *mut HostVTable) })
}

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
extern "win64" fn noop_emit(_ctx: *mut u64, _ch: u64, payload: u64) -> u64 {
    payload
}

#[allow(dead_code)]
#[cfg(target_arch = "x86_64")]
extern "win64" fn noop_recv(_ctx: *mut u64, _ch: u64) -> u64 {
    0
}
