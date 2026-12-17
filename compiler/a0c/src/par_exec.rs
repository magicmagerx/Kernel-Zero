use std::sync::Barrier;
use std::time::Instant;

use crate::jit_x64::{host_emit_count, host_recv_zero, A0JitFn, HostVTable};

#[derive(Debug, Clone, Copy)]
pub struct ParStats {
    pub threads: usize,
    pub total_calls: u64,
    pub elapsed_ns: u64,
    pub last_result: u64,
    pub checksum: u64,
}

/// Execute a Pure or State A0 JIT kernel across `threads` OS threads with zero locks.
/// Each worker receives an isolated `[u64; 256]` scratchpad and optional arena clone.
pub fn run_parallel_jit(
    jit_fn: A0JitFn,
    initial_mem: &[u64; 256],
    initial_arena: Option<&[u64]>,
    arg: u64,
    threads: usize,
    total_calls: u64,
) -> ParStats {
    let max_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let t_count = threads.clamp(1, max_cores);
    if total_calls == 0 {
        return ParStats {
            threads: t_count,
            total_calls: 0,
            elapsed_ns: 0,
            last_result: 0,
            checksum: 0,
        };
    }

    let base_chunk = total_calls / (t_count as u64);
    let rem = total_calls % (t_count as u64);
    let start_barrier = Barrier::new(t_count);
    let end_barrier = Barrier::new(t_count);

    let mut worker_results: Vec<(u64, u64, u64)> = vec![(0, 0, 0); t_count];

    std::thread::scope(|s| {
        for (tid, out_slot) in worker_results.iter_mut().enumerate() {
            let chunk = base_chunk + if (tid as u64) < rem { 1 } else { 0 };
            let start_b = &start_barrier;
            let end_b = &end_barrier;
            s.spawn(move || {
                let mut mem = *initial_mem;
                let mut arena_vec = initial_arena.map(|a| a.to_vec());
                let arena_ptr = arena_vec
                    .as_mut()
                    .map(|v| v.as_mut_ptr())
                    .unwrap_or(std::ptr::null_mut());
                let mut dummy_ctx = 0u64;
                let mut vt = HostVTable {
                    ctx: &mut dummy_ctx as *mut u64,
                    mem: mem.as_mut_ptr(),
                    emit_fn: host_emit_count,
                    recv_fn: host_recv_zero,
                    arena: arena_ptr,
                };

                start_b.wait();
                let t0 = Instant::now();
                let mut chk = 0u64;
                let mut last = 0u64;
                for _ in 0..chunk {
                    let res = unsafe { jit_fn(arg, &mut vt as *mut HostVTable) };
                    chk = chk.wrapping_add(res);
                    last = res;
                }
                end_b.wait();
                let dt_ns = t0.elapsed().as_nanos() as u64;
                *out_slot = (chk, last, dt_ns);
            });
        }
    });

    let mut checksum = 0u64;
    let mut last_result = 0u64;
    let mut elapsed_ns = 0u64;
    for &(chk, last, dt) in &worker_results {
        checksum = checksum.wrapping_add(chk);
        last_result = last;
        if dt > elapsed_ns {
            elapsed_ns = dt;
        }
    }

    ParStats {
        threads: t_count,
        total_calls,
        elapsed_ns,
        last_result,
        checksum,
    }
}
