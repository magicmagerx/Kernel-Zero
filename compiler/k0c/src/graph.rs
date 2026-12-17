use crate::ast::Expr;
use crate::fuse::{max_spill_depth, rewrite_emit_to_val, rewrite_recv_to_var0};
use crate::jit_x64::{EnvLoc, X64Asm};

/// Fuse an arbitrary N-agent linear pipeline `[A_0, A_1, ..., A_{N-1}]` connected
/// sequentially on channels `1 .. N-1` (with external input on `0` and final output on `N`)
/// into a single zero-hop x86-64 machine-code kernel.
/// Each agent `k` accesses disjoint L1 scratchpad `[r15 + k*2048 + (idx & 255)*8]`.
pub fn compile_graph_to_bytes(agents: &[Expr]) -> Result<Vec<u8>, String> {
    if agents.is_empty() {
        return Err("cannot fuse empty agent graph".to_string());
    }

    let n = agents.len();
    let mut lowered = Vec::with_capacity(n);
    let mut max_spills = 0usize;

    for (k, agent) in agents.iter().enumerate() {
        let in_ch = k as u64;
        let out_ch = (k + 1) as u64;
        let mut stage = rewrite_recv_to_var0(agent, in_ch, 0);
        if k + 1 < n {
            stage = rewrite_emit_to_val(&stage, out_ch);
        }
        max_spills = max_spills.max(max_spill_depth(&stage));
        lowered.push(stage);
    }

    let frame_size = (32 + ((max_spills * 8 + 15) & !15)) as u32;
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

    for (k, stage) in lowered.iter().enumerate() {
        asm.mem_offset = (k * 2048) as u32;
        asm.compile_expr(stage, 0)?;
        if k + 1 < n {
            // Zero-hop register handoff to next stage: mov r14, rax
            asm.buf.extend_from_slice(&[0x49, 0x89, 0xC6]);
        }
    }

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
