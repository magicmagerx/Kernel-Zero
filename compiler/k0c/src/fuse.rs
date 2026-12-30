use crate::ast::Expr;
use crate::jit_x64::{EnvLoc, X64Asm};

pub fn rewrite_recv_to_var0(expr: &Expr, ch: u64, depth: u64) -> Expr {
    match expr {
        Expr::Var(i) => Expr::Var(*i),
        Expr::Lit(n) => Expr::Lit(*n),
        Expr::Add(a, b) => Expr::Add(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Sub(a, b) => Expr::Sub(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Mul(a, b) => Expr::Mul(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Eq(a, b) => Expr::Eq(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Band(a, b) => Expr::Band(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Bor(a, b) => Expr::Bor(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Shr(a, b) => Expr::Shr(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Div(a, b) => Expr::Div(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Mod(a, b) => Expr::Mod(
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth)),
        ),
        Expr::Ifz(c, t, f) => Expr::Ifz(
            Box::new(rewrite_recv_to_var0(c, ch, depth)),
            Box::new(rewrite_recv_to_var0(t, ch, depth)),
            Box::new(rewrite_recv_to_var0(f, ch, depth)),
        ),
        Expr::Lam(ty, eff, body) => {
            Expr::Lam(ty.clone(), *eff, Box::new(rewrite_recv_to_var0(body, ch, depth + 1)))
        }
        Expr::App(f, a) => Expr::App(
            Box::new(rewrite_recv_to_var0(f, ch, depth)),
            Box::new(rewrite_recv_to_var0(a, ch, depth)),
        ),
        Expr::Emit(c, e) => Expr::Emit(*c, Box::new(rewrite_recv_to_var0(e, ch, depth))),
        Expr::Recv(c) if *c == ch => Expr::Var(depth),
        Expr::Recv(c) => Expr::Recv(*c),
        Expr::Loop(n, i, b) => Expr::Loop(
            Box::new(rewrite_recv_to_var0(n, ch, depth)),
            Box::new(rewrite_recv_to_var0(i, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth + 1)),
        ),
        Expr::Load(idx) => Expr::Load(Box::new(rewrite_recv_to_var0(idx, ch, depth))),
        Expr::Store(i, v) => Expr::Store(
            Box::new(rewrite_recv_to_var0(i, ch, depth)),
            Box::new(rewrite_recv_to_var0(v, ch, depth)),
        ),
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(rewrite_recv_to_var0(idx, ch, depth))),
        Expr::ArenaStore(i, v) => Expr::ArenaStore(
            Box::new(rewrite_recv_to_var0(i, ch, depth)),
            Box::new(rewrite_recv_to_var0(v, ch, depth)),
        ),
        Expr::ArenaLoad8(idx) => Expr::ArenaLoad8(Box::new(rewrite_recv_to_var0(idx, ch, depth))),
        Expr::ArenaStore8(i, v) => Expr::ArenaStore8(
            Box::new(rewrite_recv_to_var0(i, ch, depth)),
            Box::new(rewrite_recv_to_var0(v, ch, depth)),
        ),
        Expr::FAdd(a, b) => Expr::FAdd(Box::new(rewrite_recv_to_var0(a, ch, depth)), Box::new(rewrite_recv_to_var0(b, ch, depth))),
        Expr::FSub(a, b) => Expr::FSub(Box::new(rewrite_recv_to_var0(a, ch, depth)), Box::new(rewrite_recv_to_var0(b, ch, depth))),
        Expr::FMul(a, b) => Expr::FMul(Box::new(rewrite_recv_to_var0(a, ch, depth)), Box::new(rewrite_recv_to_var0(b, ch, depth))),
        Expr::FDiv(a, b) => Expr::FDiv(Box::new(rewrite_recv_to_var0(a, ch, depth)), Box::new(rewrite_recv_to_var0(b, ch, depth))),
        Expr::FSqrt(a) => Expr::FSqrt(Box::new(rewrite_recv_to_var0(a, ch, depth))),
        Expr::FLt(a, b) => Expr::FLt(Box::new(rewrite_recv_to_var0(a, ch, depth)), Box::new(rewrite_recv_to_var0(b, ch, depth))),
        Expr::FFromI(a) => Expr::FFromI(Box::new(rewrite_recv_to_var0(a, ch, depth))),
        Expr::FToI(a) => Expr::FToI(Box::new(rewrite_recv_to_var0(a, ch, depth))),
        Expr::ArenaLoad32(i) => Expr::ArenaLoad32(Box::new(rewrite_recv_to_var0(i, ch, depth))),
        Expr::ArenaStore32(i, v) => Expr::ArenaStore32(Box::new(rewrite_recv_to_var0(i, ch, depth)), Box::new(rewrite_recv_to_var0(v, ch, depth))),
        Expr::WeightLoad32(i) => Expr::WeightLoad32(Box::new(rewrite_recv_to_var0(i, ch, depth))),
        Expr::InLoad32(i) => Expr::InLoad32(Box::new(rewrite_recv_to_var0(i, ch, depth))),
        Expr::OutStore32(i, v) => Expr::OutStore32(Box::new(rewrite_recv_to_var0(i, ch, depth)), Box::new(rewrite_recv_to_var0(v, ch, depth))),
        Expr::F32DotW(n, wi, ai) => Expr::F32DotW(Box::new(rewrite_recv_to_var0(n, ch, depth)), Box::new(rewrite_recv_to_var0(wi, ch, depth)), Box::new(rewrite_recv_to_var0(ai, ch, depth))),
        Expr::F32DotA(n, a1, a2) => Expr::F32DotA(Box::new(rewrite_recv_to_var0(n, ch, depth)), Box::new(rewrite_recv_to_var0(a1, ch, depth)), Box::new(rewrite_recv_to_var0(a2, ch, depth))),
        Expr::I8DotW(n, wi, ai) => Expr::I8DotW(Box::new(rewrite_recv_to_var0(n, ch, depth)), Box::new(rewrite_recv_to_var0(wi, ch, depth)), Box::new(rewrite_recv_to_var0(ai, ch, depth))),
        Expr::I8DotA(n, a1, a2) => Expr::I8DotA(Box::new(rewrite_recv_to_var0(n, ch, depth)), Box::new(rewrite_recv_to_var0(a1, ch, depth)), Box::new(rewrite_recv_to_var0(a2, ch, depth))),
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(rewrite_recv_to_var0(n, ch, depth)),
            Box::new(rewrite_recv_to_var0(wb, ch, depth)),
            Box::new(rewrite_recv_to_var0(xb, ch, depth)),
        ),
        Expr::WhileBounded(n, i, b) => Expr::WhileBounded(
            Box::new(rewrite_recv_to_var0(n, ch, depth)),
            Box::new(rewrite_recv_to_var0(i, ch, depth)),
            Box::new(rewrite_recv_to_var0(b, ch, depth + 1)),
        ),
    }
}

pub fn rewrite_emit_to_val(expr: &Expr, ch: u64) -> Expr {
    match expr {
        Expr::Emit(c, e) if *c == ch => rewrite_emit_to_val(e, ch),
        Expr::Emit(c, e) => Expr::Emit(*c, Box::new(rewrite_emit_to_val(e, ch))),
        Expr::Add(a, b) => Expr::Add(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Sub(a, b) => Expr::Sub(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Mul(a, b) => Expr::Mul(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Eq(a, b) => Expr::Eq(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Band(a, b) => Expr::Band(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Bor(a, b) => Expr::Bor(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Shr(a, b) => Expr::Shr(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Div(a, b) => Expr::Div(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Mod(a, b) => Expr::Mod(
            Box::new(rewrite_emit_to_val(a, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Ifz(c, t, f) => Expr::Ifz(
            Box::new(rewrite_emit_to_val(c, ch)),
            Box::new(rewrite_emit_to_val(t, ch)),
            Box::new(rewrite_emit_to_val(f, ch)),
        ),
        Expr::Lam(ty, eff, body) => {
            Expr::Lam(ty.clone(), *eff, Box::new(rewrite_emit_to_val(body, ch)))
        }
        Expr::App(f, a) => Expr::App(
            Box::new(rewrite_emit_to_val(f, ch)),
            Box::new(rewrite_emit_to_val(a, ch)),
        ),
        Expr::Loop(n, i, b) => Expr::Loop(
            Box::new(rewrite_emit_to_val(n, ch)),
            Box::new(rewrite_emit_to_val(i, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        Expr::Load(idx) => Expr::Load(Box::new(rewrite_emit_to_val(idx, ch))),
        Expr::Store(i, v) => Expr::Store(
            Box::new(rewrite_emit_to_val(i, ch)),
            Box::new(rewrite_emit_to_val(v, ch)),
        ),
        Expr::ArenaLoad(idx) => Expr::ArenaLoad(Box::new(rewrite_emit_to_val(idx, ch))),
        Expr::ArenaStore(i, v) => Expr::ArenaStore(
            Box::new(rewrite_emit_to_val(i, ch)),
            Box::new(rewrite_emit_to_val(v, ch)),
        ),
        Expr::ArenaLoad8(idx) => Expr::ArenaLoad8(Box::new(rewrite_emit_to_val(idx, ch))),
        Expr::ArenaStore8(i, v) => Expr::ArenaStore8(
            Box::new(rewrite_emit_to_val(i, ch)),
            Box::new(rewrite_emit_to_val(v, ch)),
        ),
        Expr::FAdd(a, b) => Expr::FAdd(Box::new(rewrite_emit_to_val(a, ch)), Box::new(rewrite_emit_to_val(b, ch))),
        Expr::FSub(a, b) => Expr::FSub(Box::new(rewrite_emit_to_val(a, ch)), Box::new(rewrite_emit_to_val(b, ch))),
        Expr::FMul(a, b) => Expr::FMul(Box::new(rewrite_emit_to_val(a, ch)), Box::new(rewrite_emit_to_val(b, ch))),
        Expr::FDiv(a, b) => Expr::FDiv(Box::new(rewrite_emit_to_val(a, ch)), Box::new(rewrite_emit_to_val(b, ch))),
        Expr::FSqrt(a) => Expr::FSqrt(Box::new(rewrite_emit_to_val(a, ch))),
        Expr::FLt(a, b) => Expr::FLt(Box::new(rewrite_emit_to_val(a, ch)), Box::new(rewrite_emit_to_val(b, ch))),
        Expr::FFromI(a) => Expr::FFromI(Box::new(rewrite_emit_to_val(a, ch))),
        Expr::FToI(a) => Expr::FToI(Box::new(rewrite_emit_to_val(a, ch))),
        Expr::ArenaLoad32(i) => Expr::ArenaLoad32(Box::new(rewrite_emit_to_val(i, ch))),
        Expr::ArenaStore32(i, v) => Expr::ArenaStore32(Box::new(rewrite_emit_to_val(i, ch)), Box::new(rewrite_emit_to_val(v, ch))),
        Expr::WeightLoad32(i) => Expr::WeightLoad32(Box::new(rewrite_emit_to_val(i, ch))),
        Expr::InLoad32(i) => Expr::InLoad32(Box::new(rewrite_emit_to_val(i, ch))),
        Expr::OutStore32(i, v) => Expr::OutStore32(Box::new(rewrite_emit_to_val(i, ch)), Box::new(rewrite_emit_to_val(v, ch))),
        Expr::F32DotW(n, wi, ai) => Expr::F32DotW(Box::new(rewrite_emit_to_val(n, ch)), Box::new(rewrite_emit_to_val(wi, ch)), Box::new(rewrite_emit_to_val(ai, ch))),
        Expr::F32DotA(n, a1, a2) => Expr::F32DotA(Box::new(rewrite_emit_to_val(n, ch)), Box::new(rewrite_emit_to_val(a1, ch)), Box::new(rewrite_emit_to_val(a2, ch))),
        Expr::I8DotW(n, wi, ai) => Expr::I8DotW(Box::new(rewrite_emit_to_val(n, ch)), Box::new(rewrite_emit_to_val(wi, ch)), Box::new(rewrite_emit_to_val(ai, ch))),
        Expr::I8DotA(n, a1, a2) => Expr::I8DotA(Box::new(rewrite_emit_to_val(n, ch)), Box::new(rewrite_emit_to_val(a1, ch)), Box::new(rewrite_emit_to_val(a2, ch))),
        Expr::ArenaDot(n, wb, xb) => Expr::ArenaDot(
            Box::new(rewrite_emit_to_val(n, ch)),
            Box::new(rewrite_emit_to_val(wb, ch)),
            Box::new(rewrite_emit_to_val(xb, ch)),
        ),
        Expr::WhileBounded(n, i, b) => Expr::WhileBounded(
            Box::new(rewrite_emit_to_val(n, ch)),
            Box::new(rewrite_emit_to_val(i, ch)),
            Box::new(rewrite_emit_to_val(b, ch)),
        ),
        other => other.clone(),
    }
}

pub fn max_spill_depth(expr: &Expr) -> usize {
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
        | Expr::FLt(e1, e2)
        | Expr::ArenaStore32(e1, e2)
        | Expr::OutStore32(e1, e2) => max_spill_depth(e1).max(1 + max_spill_depth(e2)),
        Expr::Ifz(c, t, f) => max_spill_depth(c).max(max_spill_depth(t)).max(max_spill_depth(f)),
        Expr::Emit(_, e)
        | Expr::Load(e)
        | Expr::ArenaLoad(e)
        | Expr::ArenaLoad8(e)
        | Expr::FSqrt(e)
        | Expr::FFromI(e)
        | Expr::FToI(e)
        | Expr::ArenaLoad32(e)
        | Expr::WeightLoad32(e)
        | Expr::InLoad32(e) => max_spill_depth(e),
        Expr::App(f, a) => match f.as_ref() {
            Expr::Lam(_, _, body) => max_spill_depth(a).max(1 + max_spill_depth(body)),
            _ => 0,
        },
        Expr::Loop(n, init, body) | Expr::WhileBounded(n, init, body) => max_spill_depth(n)
            .max(1 + max_spill_depth(init))
            .max(2 + max_spill_depth(body)),
        Expr::ArenaDot(n, wb, xb)
        | Expr::F32DotW(n, wb, xb)
        | Expr::F32DotA(n, wb, xb)
        | Expr::I8DotW(n, wb, xb)
        | Expr::I8DotA(n, wb, xb) => max_spill_depth(n)
            .max(1 + max_spill_depth(wb))
            .max(2 + max_spill_depth(xb)),
        Expr::Lam(_, _, _) => 0,
    }
}

/// Fuse Agent A (reading arg0/ch0, emitting pipe_ch) and Agent B (reading pipe_ch)
/// into a single zero-hop x86-64 machine-code kernel with disjoint L1 scratchpads:
/// Agent A uses [r15 + 0..2040], Agent B uses [r15 + 2048..4088], handoff via r14.
pub fn compile_fused_to_bytes(
    agent_a: &Expr,
    agent_b: &Expr,
    in_ch: u64,
    pipe_ch: u64,
) -> Result<Vec<u8>, String> {
    let fused_a = rewrite_emit_to_val(&rewrite_recv_to_var0(agent_a, in_ch, 0), pipe_ch);
    let fused_b = rewrite_recv_to_var0(agent_b, pipe_ch, 0);

    let spills = max_spill_depth(&fused_a).max(max_spill_depth(&fused_b));
    let frame_size = (32 + ((spills * 8 + 15) & !15)) as u32;

    let mut asm = X64Asm::new(vec![EnvLoc::RegR14]);
    // Prologue: 5 pushes (40 bytes; entry rsp is 8 mod 16 -> now 0 mod 16)
    asm.buf.extend_from_slice(&[0x41, 0x54]); // push r12
    asm.buf.extend_from_slice(&[0x41, 0x56]); // push r14
    asm.buf.extend_from_slice(&[0x41, 0x57]); // push r15
    asm.buf.push(0x53); // push rbx
    asm.buf.push(0x55); // push rbp
    asm.buf.extend_from_slice(&[0x49, 0x89, 0xCE]); // mov r14, rcx (arg0)
    asm.buf.extend_from_slice(&[0x49, 0x89, 0xD4]); // mov r12, rdx (vtable)
    asm.buf.extend_from_slice(&[0x4D, 0x8B, 0x7C, 0x24, 0x08]); // mov r15, [r12 + 8] (mem)
    asm.emit_sub_rsp(frame_size);

    // Agent A: mem_offset = 0, input in r14, output in rax
    asm.mem_offset = 0;
    asm.compile_expr(&fused_a, 0)?;

    // Zero-hop register handoff: mov r14, rax
    asm.buf.extend_from_slice(&[0x49, 0x89, 0xC6]);

    // Agent B: mem_offset = 2048, input in r14, output in rax
    asm.mem_offset = 2048;
    asm.compile_expr(&fused_b, 0)?;

    // Epilogue
    asm.emit_add_rsp(frame_size);
    asm.buf.push(0x5D); // pop rbp
    asm.buf.push(0x5B); // pop rbx
    asm.buf.extend_from_slice(&[0x41, 0x5F]); // pop r15
    asm.buf.extend_from_slice(&[0x41, 0x5E]); // pop r14
    asm.buf.extend_from_slice(&[0x41, 0x5C]); // pop r12
    asm.buf.push(0xC3); // ret

    Ok(asm.buf)
}
