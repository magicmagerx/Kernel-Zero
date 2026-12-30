use crate::ast::Expr;
use crate::fuse::max_spill_depth;
use crate::jit_x64::{DagBusCfg, EnvLoc, X64Asm};

fn collect_channels(expr: &Expr, in_mask: &mut u64, out_mask: &mut u64) -> Result<(), String> {
    match expr {
        Expr::Var(_) | Expr::Lit(_) => Ok(()),
        Expr::Add(a, b)
        | Expr::Sub(a, b)
        | Expr::Mul(a, b)
        | Expr::Eq(a, b)
        | Expr::Band(a, b)
        | Expr::Bor(a, b)
        | Expr::Shr(a, b)
        | Expr::Div(a, b)
        | Expr::Mod(a, b)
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
        | Expr::OutStore32(a, b) => {
            collect_channels(a, in_mask, out_mask)?;
            collect_channels(b, in_mask, out_mask)
        }
        Expr::Ifz(c, t, f)
        | Expr::Loop(c, t, f)
        | Expr::ArenaDot(c, t, f)
        | Expr::F32DotW(c, t, f)
        | Expr::F32DotA(c, t, f)
        | Expr::I8DotW(c, t, f)
        | Expr::I8DotA(c, t, f)
        | Expr::WhileBounded(c, t, f) => {
            collect_channels(c, in_mask, out_mask)?;
            collect_channels(t, in_mask, out_mask)?;
            collect_channels(f, in_mask, out_mask)
        }
        Expr::Lam(_, _, body)
        | Expr::Load(body)
        | Expr::ArenaLoad(body)
        | Expr::ArenaLoad8(body)
        | Expr::FSqrt(body)
        | Expr::FFromI(body)
        | Expr::FToI(body)
        | Expr::ArenaLoad32(body)
        | Expr::WeightLoad32(body)
        | Expr::InLoad32(body) => {
            collect_channels(body, in_mask, out_mask)
        }
        Expr::Recv(ch) => {
            if *ch >= 16 {
                return Err(format!("dag channel ~{ch} out of range (must be 0..15)"));
            }
            *in_mask |= 1u64 << *ch;
            Ok(())
        }
        Expr::Emit(ch, e) => {
            if *ch >= 16 {
                return Err(format!("dag channel !{ch} out of range (must be 0..15)"));
            }
            *out_mask |= 1u64 << *ch;
            collect_channels(e, in_mask, out_mask)
        }
    }
}

/// Compile a topological multi-agent DAG `[N_0, N_1, ..., N_{K-1}]` into a single
/// zero-callback x86-64 machine-code kernel with L1 channel bus and 1-cycle branch skips.
pub fn compile_dag_to_bytes(nodes: &[Expr]) -> Result<Vec<u8>, String> {
    if nodes.is_empty() {
        return Err("cannot fuse empty agent DAG".to_string());
    }

    let n = nodes.len();
    let mut in_masks = vec![0u64; n];
    let mut out_masks = vec![0u64; n];
    let mut avail_mask = 1u64 << 0; // ch 0 is external entry input
    let mut max_spills = 0usize;

    for (k, node) in nodes.iter().enumerate() {
        collect_channels(node, &mut in_masks[k], &mut out_masks[k])?;
        let missing = in_masks[k] & !avail_mask;
        if missing != 0 {
            let bad_ch = missing.trailing_zeros();
            return Err(format!(
                "dag_cycle_or_order: node {k} reads ~{bad_ch} before any earlier node emits !{bad_ch}"
            ));
        }
        avail_mask |= out_masks[k];
        max_spills = max_spills.max(max_spill_depth(node));
    }

    // Channels consumed by any later node are internal; remaining emitted channels are external sinks.
    let mut consumed_internal = 0u64;
    for (k, _) in nodes.iter().enumerate() {
        if k > 0 {
            consumed_internal |= in_masks[k];
        }
    }
    let mut all_out = 0u64;
    for m in &out_masks {
        all_out |= *m;
    }
    let sink_mask = all_out & !consumed_internal;

    let spill_bytes = (max_spills * 8 + 15) & !15;
    let bus_rsp_offset = (32 + spill_bytes) as u32;
    // 6 pushes (48B) -> +8B pad so total frame_size + 48 + 8(ret) is 0 mod 16
    let frame_size = bus_rsp_offset + 128 + 8;

    let mut asm = X64Asm::new(vec![EnvLoc::RegR14]);
    asm.dag_bus = Some(DagBusCfg {
        bus_rsp_offset,
        sink_mask,
    });

    // Prologue: 6 pushes (r12, r13, r14, r15, rbx, rbp)
    asm.buf.extend_from_slice(&[0x41, 0x54]); // push r12
    asm.buf.extend_from_slice(&[0x41, 0x55]); // push r13
    asm.buf.extend_from_slice(&[0x41, 0x56]); // push r14
    asm.buf.extend_from_slice(&[0x41, 0x57]); // push r15
    asm.buf.push(0x53); // push rbx
    asm.buf.push(0x55); // push rbp
    asm.buf.extend_from_slice(&[0x49, 0x89, 0xCE]); // mov r14, rcx (arg0)
    asm.buf.extend_from_slice(&[0x49, 0x89, 0xD4]); // mov r12, rdx (vtable)
    asm.buf.extend_from_slice(&[0x4D, 0x8B, 0x7C, 0x24, 0x08]); // mov r15, [r12 + 8] (mem)
    asm.emit_sub_rsp(frame_size);

    // Entry: ch_val[0] = arg0; ch_mask (r13) = 1
    asm.buf.extend_from_slice(&[0x4C, 0x89, 0xB4, 0x24]); // mov [rsp + bus_rsp_offset], r14
    asm.emit_u32(bus_rsp_offset);
    asm.buf.extend_from_slice(&[0x41, 0xBD, 0x01, 0x00, 0x00, 0x00]); // mov r13d, 1

    for (k, node) in nodes.iter().enumerate() {
        let in_m = in_masks[k];
        let skip_patch = if in_m != 0 {
            // test r13, in_m; jz skip_k
            asm.buf.extend_from_slice(&[0x49, 0xF7, 0xC5]);
            asm.emit_u32(in_m as u32);
            Some(asm.emit_jcc_placeholder(0x84))
        } else {
            None
        };

        asm.mem_offset = (k * 2048) as u32;
        asm.compile_expr(node, 0)?;

        if let Some(patch) = skip_patch {
            asm.patch_rel32(patch);
        }
    }

    // Epilogue
    asm.emit_add_rsp(frame_size);
    asm.buf.push(0x5D); // pop rbp
    asm.buf.push(0x5B); // pop rbx
    asm.buf.extend_from_slice(&[0x41, 0x5F]); // pop r15
    asm.buf.extend_from_slice(&[0x41, 0x5E]); // pop r14
    asm.buf.extend_from_slice(&[0x41, 0x5D]); // pop r13
    asm.buf.extend_from_slice(&[0x41, 0x5C]); // pop r12
    asm.buf.push(0xC3); // ret

    Ok(asm.buf)
}
