use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

use crate::jit_x64::{host_emit_count, host_recv_zero, HostVTable, K0BatchFn, K0JitFn};
use crate::vm::ARENA_LEN;

#[derive(Debug, Clone, Copy)]
pub struct ParStats {
    pub threads: usize,
    pub total_calls: u64,
    pub elapsed_ns: u64,
    pub last_result: u64,
    pub checksum: u64,
}

#[repr(align(64))]
#[derive(Clone, Copy, Default)]
struct AlignedSlot<T>(T);

#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

#[repr(align(64))]
#[derive(Clone, Copy)]
struct JobDesc {
    jit_fn_addr: usize,
    batch_fn_addr: usize,
    init_mem: [u64; 256],
    arena_ptr: *const u64,
    arena_len: usize,
    has_arena: bool,
    arg: u64,
    t_count: usize,
    base_chunk: u64,
    rem: u64,
}

impl Default for JobDesc {
    fn default() -> Self {
        Self {
            jit_fn_addr: 0,
            batch_fn_addr: 0,
            init_mem: [0u64; 256],
            arena_ptr: std::ptr::null(),
            arena_len: 0,
            has_arena: false,
            arg: 0,
            t_count: 1,
            base_chunk: 0,
            rem: 0,
        }
    }
}

unsafe impl Send for JobDesc {}
unsafe impl Sync for JobDesc {}

struct WorkerPool {
    num_threads: usize,
    dispatch_lock: Mutex<()>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
    parked: AlignedAtomicUsize,
    epoch: AlignedAtomicU64,
    done: AlignedAtomicUsize,
    cur_job: UnsafeCell<JobDesc>,
    results: UnsafeCell<Vec<AlignedSlot<(u64, u64, u64)>>>,
    w0_arena: UnsafeCell<Vec<u64>>,
    w0_prev_arena_len: UnsafeCell<usize>,
}

unsafe impl Sync for WorkerPool {}

static POOL: OnceLock<WorkerPool> = OnceLock::new();

#[inline]
unsafe fn exec_worker_slice(
    job: &JobDesc,
    tid: usize,
    mem: &mut [u64; 256],
    arena: &mut Vec<u64>,
    prev_arena_len: &mut usize,
) -> (u64, u64, u64) {
    let chunk = job.base_chunk + if (tid as u64) < job.rem { 1 } else { 0 };
    if chunk == 0 {
        return (0, 0, 0);
    }

    mem.copy_from_slice(&job.init_mem);
    let arena_ptr = if job.has_arena {
        if job.arena_len > 0 && !job.arena_ptr.is_null() {
            let src = std::slice::from_raw_parts(job.arena_ptr, job.arena_len);
            arena[..job.arena_len].copy_from_slice(src);
        }
        if *prev_arena_len > job.arena_len {
            arena[job.arena_len..*prev_arena_len].fill(0);
        }
        *prev_arena_len = (*prev_arena_len).max(job.arena_len);
        arena.as_mut_ptr()
    } else {
        std::ptr::null_mut()
    };

    let mut dummy_ctx = 0u64;
    let mut vt = HostVTable {
        ctx: &mut dummy_ctx as *mut u64,
        mem: mem.as_mut_ptr(),
        emit_fn: host_emit_count,
        recv_fn: host_recv_zero,
        arena: arena_ptr,
    };

    let arg = job.arg;
    let t0 = Instant::now();
    let (chk, last) = if job.batch_fn_addr != 0 {
        let batch_fn: K0BatchFn = std::mem::transmute(job.batch_fn_addr);
        let mut chk_out = 0u64;
        let last_out = batch_fn(arg, &mut vt as *mut HostVTable, chunk, &mut chk_out as *mut u64);
        (chk_out, last_out)
    } else {
        let jit_fn: K0JitFn = std::mem::transmute(job.jit_fn_addr);
        let mut chk = 0u64;
        let mut last = 0u64;
        for _ in 0..chunk {
            let res = jit_fn(arg, &mut vt as *mut HostVTable);
            chk = chk.wrapping_add(res);
            last = res;
        }
        (chk, last)
    };
    let dt_ns = t0.elapsed().as_nanos() as u64;
    (chk, last, dt_ns)
}

fn worker_loop(pool: &'static WorkerPool, tid: usize) {
    let mut mem = [0u64; 256];
    let mut arena = vec![0u64; ARENA_LEN];
    let mut prev_arena_len = 0usize;
    let mut seen_epoch = 0u64;

    loop {
        let mut next_epoch = pool.epoch.0.load(Ordering::Acquire);
        if next_epoch == seen_epoch {
            for _ in 0..4096 {
                std::hint::spin_loop();
                next_epoch = pool.epoch.0.load(Ordering::Acquire);
                if next_epoch != seen_epoch {
                    break;
                }
            }
        }
        if next_epoch == seen_epoch {
            let mut guard = pool.park_lock.lock().unwrap();
            pool.parked.0.fetch_add(1, Ordering::SeqCst);
            loop {
                next_epoch = pool.epoch.0.load(Ordering::SeqCst);
                if next_epoch != seen_epoch {
                    break;
                }
                guard = pool.park_cv.wait(guard).unwrap();
            }
            pool.parked.0.fetch_sub(1, Ordering::SeqCst);
        }
        seen_epoch = next_epoch;

        unsafe {
            let job = &*pool.cur_job.get();
            if tid < job.t_count {
                let res = exec_worker_slice(job, tid, &mut mem, &mut arena, &mut prev_arena_len);
                let out = &mut *pool.results.get();
                out[tid] = AlignedSlot(res);
                pool.done.0.fetch_add(1, Ordering::Release);
            }
        }
    }
}

fn get_pool() -> &'static WorkerPool {
    POOL.get_or_init(|| {
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        WorkerPool {
            num_threads,
            dispatch_lock: Mutex::new(()),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            parked: AlignedAtomicUsize(AtomicUsize::new(0)),
            epoch: AlignedAtomicU64(AtomicU64::new(0)),
            done: AlignedAtomicUsize(AtomicUsize::new(0)),
            cur_job: UnsafeCell::new(JobDesc::default()),
            results: UnsafeCell::new(vec![AlignedSlot((0, 0, 0)); num_threads]),
            w0_arena: UnsafeCell::new(vec![0u64; ARENA_LEN]),
            w0_prev_arena_len: UnsafeCell::new(0),
        }
    })
}

static WORKERS_SPAWNED: OnceLock<()> = OnceLock::new();

fn ensure_workers(pool: &'static WorkerPool) {
    WORKERS_SPAWNED.get_or_init(|| {
        for tid in 1..pool.num_threads {
            std::thread::Builder::new()
                .name(format!("k0-worker-{tid}"))
                .spawn(move || worker_loop(pool, tid))
                .expect("failed to spawn persistent Kern0 worker");
        }
    });
}

#[allow(dead_code)]
pub fn run_parallel_jit(
    jit_fn: K0JitFn,
    initial_mem: &[u64; 256],
    initial_arena: Option<&[u64]>,
    arg: u64,
    threads: usize,
    total_calls: u64,
) -> ParStats {
    run_parallel_batch_jit(
        jit_fn,
        None,
        initial_mem,
        initial_arena,
        arg,
        threads,
        total_calls,
    )
}

/// Execute a Pure or State Kern0 JIT kernel across `threads` OS threads with a 64B-aligned
/// persistent worker pool and optional inlined native batch entry (`K0BatchFn`).
pub fn run_parallel_batch_jit(
    jit_fn: K0JitFn,
    batch_fn: Option<K0BatchFn>,
    initial_mem: &[u64; 256],
    initial_arena: Option<&[u64]>,
    arg: u64,
    threads: usize,
    total_calls: u64,
) -> ParStats {
    let pool = get_pool();
    let mut t_count = threads.clamp(1, pool.num_threads);
    if total_calls == 0 {
        return ParStats {
            threads: t_count,
            total_calls: 0,
            elapsed_ns: 0,
            last_result: 0,
            checksum: 0,
        };
    }

    // Small-workload guard: trivial batches run directly on the calling thread
    if total_calls < 64 {
        t_count = 1;
    }

    if t_count > 1 {
        ensure_workers(pool);
    }

    let _guard = pool.dispatch_lock.lock().unwrap();
    let base_chunk = total_calls / (t_count as u64);
    let rem = total_calls % (t_count as u64);
    let (has_arena, arena_ptr, arena_len) = match initial_arena {
        Some(slice) => (true, slice.as_ptr(), slice.len().min(ARENA_LEN)),
        None => (false, std::ptr::null(), 0),
    };

    let job = JobDesc {
        jit_fn_addr: jit_fn as usize,
        batch_fn_addr: batch_fn.map(|f| f as usize).unwrap_or(0),
        init_mem: *initial_mem,
        arena_ptr,
        arena_len,
        has_arena,
        arg,
        t_count,
        base_chunk,
        rem,
    };

    unsafe {
        *pool.cur_job.get() = job;
    }

    if t_count > 1 {
        pool.done.0.store(0, Ordering::Release);
        pool.epoch.0.fetch_add(1, Ordering::SeqCst);
        if pool.parked.0.load(Ordering::SeqCst) > 0 {
            let _pg = pool.park_lock.lock().unwrap();
            pool.park_cv.notify_all();
        }
    }

    let mut w0_mem = [0u64; 256];
    let w0_res = unsafe {
        exec_worker_slice(
            &job,
            0,
            &mut w0_mem,
            &mut *pool.w0_arena.get(),
            &mut *pool.w0_prev_arena_len.get(),
        )
    };

    if t_count > 1 {
        let wait_workers = t_count - 1;
        while pool.done.0.load(Ordering::Acquire) < wait_workers {
            std::hint::spin_loop();
        }
    }

    let mut checksum = w0_res.0;
    let mut last_result = w0_res.1;
    let mut elapsed_ns = w0_res.2;

    if t_count > 1 {
        let results = unsafe { &*pool.results.get() };
        for slot in &results[1..t_count] {
            let (chk, last, dt) = slot.0;
            checksum = checksum.wrapping_add(chk);
            if dt > 0 || chk != 0 || last != 0 {
                last_result = last;
            }
            if dt > elapsed_ns {
                elapsed_ns = dt;
            }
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
