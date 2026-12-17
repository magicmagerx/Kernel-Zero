use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

use crate::jit_x64::{host_emit_count, host_recv_zero, K0JitFn, HostVTable};
use crate::vm::ARENA_LEN;

#[derive(Debug, Clone, Copy)]
pub struct ParStats {
    pub threads: usize,
    pub total_calls: u64,
    pub elapsed_ns: u64,
    pub last_result: u64,
    pub checksum: u64,
}

#[derive(Clone, Copy)]
struct JobDesc {
    jit_fn_addr: usize,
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
    parked: AtomicUsize,
    epoch: AtomicU64,
    done: AtomicUsize,
    cur_job: UnsafeCell<JobDesc>,
    results: UnsafeCell<Vec<(u64, u64, u64)>>,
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

    let jit_fn: K0JitFn = std::mem::transmute(job.jit_fn_addr);
    let t0 = Instant::now();
    let mut chk = 0u64;
    let mut last = 0u64;
    let arg = job.arg;
    for _ in 0..chunk {
        let res = jit_fn(arg, &mut vt as *mut HostVTable);
        chk = chk.wrapping_add(res);
        last = res;
    }
    let dt_ns = t0.elapsed().as_nanos() as u64;
    (chk, last, dt_ns)
}

fn worker_loop(pool: &'static WorkerPool, tid: usize) {
    let mut mem = [0u64; 256];
    let mut arena = vec![0u64; ARENA_LEN];
    let mut prev_arena_len = 0usize;
    let mut seen_epoch = 0u64;

    loop {
        let mut next_epoch = pool.epoch.load(Ordering::Acquire);
        if next_epoch == seen_epoch {
            for _ in 0..2048 {
                std::hint::spin_loop();
                next_epoch = pool.epoch.load(Ordering::Acquire);
                if next_epoch != seen_epoch {
                    break;
                }
            }
        }
        if next_epoch == seen_epoch {
            let mut guard = pool.park_lock.lock().unwrap();
            pool.parked.fetch_add(1, Ordering::SeqCst);
            loop {
                next_epoch = pool.epoch.load(Ordering::SeqCst);
                if next_epoch != seen_epoch {
                    break;
                }
                guard = pool.park_cv.wait(guard).unwrap();
            }
            pool.parked.fetch_sub(1, Ordering::SeqCst);
        }
        seen_epoch = next_epoch;

        unsafe {
            let job = &*pool.cur_job.get();
            if tid < job.t_count {
                let res = exec_worker_slice(job, tid, &mut mem, &mut arena, &mut prev_arena_len);
                let out = &mut *pool.results.get();
                out[tid] = res;
                pool.done.fetch_add(1, Ordering::Release);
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
        let pool = WorkerPool {
            num_threads,
            dispatch_lock: Mutex::new(()),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            parked: AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            cur_job: UnsafeCell::new(JobDesc::default()),
            results: UnsafeCell::new(vec![(0, 0, 0); num_threads]),
            w0_arena: UnsafeCell::new(vec![0u64; ARENA_LEN]),
            w0_prev_arena_len: UnsafeCell::new(0),
        };
        // Leak-free static via OnceLock; spawn N-1 persistent workers once.
        pool
    })
}

static WORKERS_SPAWNED: OnceLock<()> = OnceLock::new();

fn ensure_workers(pool: &'static WorkerPool) {
    WORKERS_SPAWNED.get_or_init(|| {
        for tid in 1..pool.num_threads {
            std::thread::Builder::new()
                .name(format!("k0-worker-{tid}"))
                .spawn(move || worker_loop(pool, tid))
                .expect("failed to spawn persistent K0 worker");
        }
    });
}

/// Execute a Pure or State K0 JIT kernel across `threads` OS threads with a persistent worker pool.
/// Each worker reuses pre-allocated `[u64; 256]` scratchpad and active-slice arena buffers.
pub fn run_parallel_jit(
    jit_fn: K0JitFn,
    initial_mem: &[u64; 256],
    initial_arena: Option<&[u64]>,
    arg: u64,
    threads: usize,
    total_calls: u64,
) -> ParStats {
    let pool = get_pool();
    let t_count = threads.clamp(1, pool.num_threads);
    if total_calls == 0 {
        return ParStats {
            threads: t_count,
            total_calls: 0,
            elapsed_ns: 0,
            last_result: 0,
            checksum: 0,
        };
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
        pool.done.store(0, Ordering::Release);
        pool.epoch.fetch_add(1, Ordering::SeqCst);
        if pool.parked.load(Ordering::SeqCst) > 0 {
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
        while pool.done.load(Ordering::Acquire) < wait_workers {
            std::hint::spin_loop();
        }
    }

    let mut checksum = w0_res.0;
    let mut last_result = w0_res.1;
    let mut elapsed_ns = w0_res.2;

    if t_count > 1 {
        let results = unsafe { &*pool.results.get() };
        for &(chk, last, dt) in &results[1..t_count] {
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
