use crate::ast::Event;
use crate::jit_x64::HostVTable;

const STACK_SIZE: usize = 4096;

pub struct Arm64SimState {
    pub regs: [u64; 31],
    pub sp: usize,
    pub stack: Vec<u8>,
    pub flag_z: bool,
    pub flag_c: bool,
    pub flag_n: bool,
    pub mem_ptr: *mut u64,
    pub arena_ptr: *mut u64,
    pub vtable: *mut HostVTable,
}

impl Arm64SimState {
    pub fn new(arg0: u64, vtable: *mut HostVTable) -> Self {
        let mut regs = [0u64; 31];
        regs[0] = arg0;
        regs[1] = vtable as u64;
        regs[30] = u64::MAX; // sentinel LR to detect top-level RET
        let mem_ptr = unsafe { (*vtable).mem };
        let arena_ptr = unsafe { (*vtable).arena };
        Self {
            regs,
            sp: STACK_SIZE,
            stack: vec![0u8; STACK_SIZE],
            flag_z: false,
            flag_c: false,
            flag_n: false,
            mem_ptr,
            arena_ptr,
            vtable,
        }
    }

    fn get_reg(&self, r: usize) -> u64 {
        if r == 31 {
            0
        } else {
            self.regs[r]
        }
    }

    fn set_reg(&mut self, r: usize, v: u64) {
        if r != 31 {
            self.regs[r] = v;
        }
    }

    fn read_u64_addr(&self, addr: u64) -> Result<u64, String> {
        let vt_addr = self.vtable as u64;
        if addr >= vt_addr && addr < vt_addr + 40 {
            let off = (addr - vt_addr) as usize;
            unsafe {
                let p = (self.vtable as *const u8).add(off) as *const u64;
                return Ok(*p);
            }
        }
        let m_addr = self.mem_ptr as u64;
        if addr >= m_addr && addr < m_addr + 256 * 8 {
            let off = (addr - m_addr) as usize;
            unsafe {
                let p = (self.mem_ptr as *const u8).add(off) as *const u64;
                return Ok(*p);
            }
        }
        if !self.arena_ptr.is_null() {
            let a_addr = self.arena_ptr as u64;
            if addr >= a_addr && addr < a_addr + (crate::vm::ARENA_LEN as u64) * 8 {
                let off = (addr - a_addr) as usize;
                unsafe {
                    let p = (self.arena_ptr as *const u8).add(off) as *const u64;
                    return Ok(*p);
                }
            }
        }
        if addr < STACK_SIZE as u64 {
            let off = addr as usize;
            return Ok(u64::from_le_bytes(self.stack[off..off + 8].try_into().unwrap()));
        }
        Err(format!("ARM64 sim invalid read addr 0x{addr:x}"))
    }

    fn write_u64_addr(&mut self, addr: u64, val: u64) -> Result<(), String> {
        let m_addr = self.mem_ptr as u64;
        if addr >= m_addr && addr < m_addr + 256 * 8 {
            let off = (addr - m_addr) as usize;
            unsafe {
                let p = (self.mem_ptr as *mut u8).add(off) as *mut u64;
                *p = val;
                return Ok(());
            }
        }
        if !self.arena_ptr.is_null() {
            let a_addr = self.arena_ptr as u64;
            if addr >= a_addr && addr < a_addr + (crate::vm::ARENA_LEN as u64) * 8 {
                let off = (addr - a_addr) as usize;
                unsafe {
                    let p = (self.arena_ptr as *mut u8).add(off) as *mut u64;
                    *p = val;
                    return Ok(());
                }
            }
        }
        if addr < STACK_SIZE as u64 {
            let off = addr as usize;
            self.stack[off..off + 8].copy_from_slice(&val.to_le_bytes());
            return Ok(());
        }
        Err(format!("ARM64 sim invalid write addr 0x{addr:x}"))
    }

    fn cond_holds(&self, cond: u8) -> bool {
        match cond {
            0b0000 => self.flag_z,  // EQ
            0b0001 => !self.flag_z, // NE
            0b0010 => self.flag_c,  // CS / HS
            0b0011 => !self.flag_c, // CC / LO
            _ => false,
        }
    }

    pub fn exec(&mut self, words: &[u32]) -> Result<u64, String> {
        let mut pc: isize = 0;
        let mut steps = 0usize;
        while (pc as usize) < words.len() {
            steps += 1;
            if steps > 10_000_000 {
                return Err("ARM64 sim step limit exceeded".to_string());
            }
            let w = words[pc as usize];
            let mut next_pc = pc + 1;

            // RET (0xD65F_03C0)
            if w == 0xD65F_03C0 {
                if self.regs[30] == u64::MAX {
                    return Ok(self.regs[0]);
                }
                next_pc = self.regs[30] as isize;
            } else if (w & 0xFFFF_FC1F) == 0xD63F_0000 {
                // BLR Xn -> host vtable call
                let rn = ((w >> 5) & 31) as usize;
                let target = self.get_reg(rn);
                unsafe {
                    let vt = &*self.vtable;
                    let emit_addr = vt.emit_fn as usize as u64;
                    let recv_addr = vt.recv_fn as usize as u64;
                    if target == emit_addr {
                        let res = (vt.emit_fn)(
                            self.regs[0] as *mut u64,
                            self.regs[1],
                            self.regs[2],
                        );
                        self.regs[0] = res;
                    } else if target == recv_addr {
                        let res = (vt.recv_fn)(self.regs[0] as *mut u64, self.regs[1]);
                        self.regs[0] = res;
                    } else {
                        return Err(format!("ARM64 sim unknown BLR target 0x{target:x}"));
                    }
                }
            } else if (w & 0xFF80_0000) == 0xD280_0000 {
                // MOVZ
                let hw = ((w >> 21) & 3) * 16;
                let imm16 = ((w >> 5) & 0xFFFF) as u64;
                let rd = (w & 31) as usize;
                self.set_reg(rd, imm16 << hw);
            } else if (w & 0xFF80_0000) == 0xF280_0000 {
                // MOVK
                let hw = ((w >> 21) & 3) * 16;
                let imm16 = ((w >> 5) & 0xFFFF) as u64;
                let rd = (w & 31) as usize;
                let mask = !(0xFFFFu64 << hw);
                self.set_reg(rd, (self.get_reg(rd) & mask) | (imm16 << hw));
            } else if (w & 0xFF00_0000) == 0x9100_0000 {
                // ADD imm12
                let imm12 = ((w >> 10) & 0xFFF) as u64;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let base = if rn == 31 { self.sp as u64 } else { self.get_reg(rn) };
                let res = base.wrapping_add(imm12);
                if rd == 31 {
                    self.sp = res as usize;
                } else {
                    self.set_reg(rd, res);
                }
            } else if (w & 0xFF00_0000) == 0xD100_0000 {
                // SUB imm12
                let imm12 = ((w >> 10) & 0xFFF) as u64;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let base = if rn == 31 { self.sp as u64 } else { self.get_reg(rn) };
                let res = base.wrapping_sub(imm12);
                if rd == 31 {
                    self.sp = res as usize;
                } else {
                    self.set_reg(rd, res);
                }
            } else if (w & 0xFF00_0000) == 0xF100_0000 {
                // SUBS imm12 (CMP Xn, #imm12)
                let imm12 = ((w >> 10) & 0xFFF) as u64;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let a = self.get_reg(rn);
                let res = a.wrapping_sub(imm12);
                self.flag_z = res == 0;
                self.flag_c = a >= imm12;
                self.flag_n = (res >> 63) == 1;
                self.set_reg(rd, res);
            } else if (w & 0xFFE0_FC00) == 0x8B00_0000 {
                // ADD reg
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                self.set_reg(rd, self.get_reg(rn).wrapping_add(self.get_reg(rm)));
            } else if (w & 0xFFE0_FC00) == 0xEB00_0000 {
                // SUBS reg
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let a = self.get_reg(rn);
                let b = self.get_reg(rm);
                let res = a.wrapping_sub(b);
                self.flag_z = res == 0;
                self.flag_c = a >= b;
                self.flag_n = (res >> 63) == 1;
                self.set_reg(rd, res);
            } else if (w & 0xFFE0_8000) == 0x9B00_0000 {
                // MADD (includes MUL when ra==31)
                let rm = ((w >> 16) & 31) as usize;
                let ra = ((w >> 10) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let res = self
                    .get_reg(ra)
                    .wrapping_add(self.get_reg(rn).wrapping_mul(self.get_reg(rm)));
                self.set_reg(rd, res);
            } else if (w & 0xFFE0_8000) == 0x9B00_8000 {
                // MSUB: Rd = Ra - Rn * Rm
                let rm = ((w >> 16) & 31) as usize;
                let ra = ((w >> 10) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let res = self
                    .get_reg(ra)
                    .wrapping_sub(self.get_reg(rn).wrapping_mul(self.get_reg(rm)));
                self.set_reg(rd, res);
            } else if (w & 0xFFE0_FC00) == 0x9AC0_0800 {
                // UDIV: Rd = if Rm == 0 { 0 } else { Rn / Rm }
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let d = self.get_reg(rm);
                let res = if d == 0 { 0 } else { self.get_reg(rn) / d };
                self.set_reg(rd, res);
            } else if (w & 0xFFE0_FC00) == 0x8A00_0000 {
                // AND reg
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                self.set_reg(rd, self.get_reg(rn) & self.get_reg(rm));
            } else if (w & 0xFFFF_FC00) == 0x9240_1C00 {
                // AND Xd, Xn, #255
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                self.set_reg(rd, self.get_reg(rn) & 255);
            } else if (w & 0xFFFF_FC00) == 0x9240_4C00 {
                // AND Xd, Xn, #0xFFFFF
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                self.set_reg(rd, self.get_reg(rn) & 0xFFFFF);
            } else if (w & 0xFFFF_FC00) == 0x9240_5800 {
                // AND Xd, Xn, #0x7FFFFF
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                self.set_reg(rd, self.get_reg(rn) & 0x7F_FFFF);
            } else if (w & 0xFFE0_FC00) == 0xAA00_0000 {
                // ORR reg (includes MOV when rn==31)
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                self.set_reg(rd, self.get_reg(rn) | self.get_reg(rm));
            } else if (w & 0xFFE0_FC00) == 0x9AC0_2400 {
                // LSRV
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let sh = (self.get_reg(rm) & 63) as u32;
                self.set_reg(rd, self.get_reg(rn).wrapping_shr(sh));
            } else if (w & 0xFFE0_0800) == 0x9A80_0000 {
                // CSEL / CSINC (CSET)
                let op = (w >> 10) & 3;
                let rm = ((w >> 16) & 31) as usize;
                let cond = ((w >> 12) & 15) as u8;
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let v = if self.cond_holds(cond) {
                    self.get_reg(rn)
                } else if op == 1 {
                    self.get_reg(rm).wrapping_add(1)
                } else {
                    self.get_reg(rm)
                };
                self.set_reg(rd, v);
            } else if (w & 0xFF00_0000) == 0xB400_0000 {
                // CBZ
                let rt = (w & 31) as usize;
                let imm19 = (((w >> 5) & 0x7_FFFF) as i32) << 13 >> 13;
                if self.get_reg(rt) == 0 {
                    next_pc = pc + (imm19 as isize);
                }
            } else if (w & 0xFF00_0000) == 0xB500_0000 {
                // CBNZ
                let rt = (w & 31) as usize;
                let imm19 = (((w >> 5) & 0x7_FFFF) as i32) << 13 >> 13;
                if self.get_reg(rt) != 0 {
                    next_pc = pc + (imm19 as isize);
                }
            } else if (w & 0xFC00_0000) == 0x1400_0000 {
                // B
                let imm26 = ((w & 0x03FF_FFFF) as i32) << 6 >> 6;
                next_pc = pc + (imm26 as isize);
            } else if (w & 0xFFC0_0000) == 0xF940_0000 {
                // LDR uoff
                let uimm12 = ((w >> 10) & 0xFFF) as u64;
                let rn = ((w >> 5) & 31) as usize;
                let rt = (w & 31) as usize;
                let base = if rn == 31 { self.sp as u64 } else { self.get_reg(rn) };
                let val = self.read_u64_addr(base + uimm12 * 8)?;
                self.set_reg(rt, val);
            } else if (w & 0xFFC0_0000) == 0xF900_0000 {
                // STR uoff
                let uimm12 = ((w >> 10) & 0xFFF) as u64;
                let rn = ((w >> 5) & 31) as usize;
                let rt = (w & 31) as usize;
                let base = if rn == 31 { self.sp as u64 } else { self.get_reg(rn) };
                self.write_u64_addr(base + uimm12 * 8, self.get_reg(rt))?;
            } else if (w & 0xFFE0_FC00) == 0xF860_7800 {
                // LDR idx8
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rt = (w & 31) as usize;
                let addr = self.get_reg(rn) + self.get_reg(rm) * 8;
                let val = self.read_u64_addr(addr)?;
                self.set_reg(rt, val);
            } else if (w & 0xFFE0_FC00) == 0xF820_7800 {
                // STR idx8
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rt = (w & 31) as usize;
                let addr = self.get_reg(rn) + self.get_reg(rm) * 8;
                self.write_u64_addr(addr, self.get_reg(rt))?;
            } else if (w & 0xFFE0_FC00) == 0x3860_6800 {
                // LDRB Wt, [Xn, Xm]
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rt = (w & 31) as usize;
                let addr = self.get_reg(rn) + self.get_reg(rm);
                let aligned = addr & !7u64;
                let sh = ((addr & 7) * 8) as u32;
                let word = self.read_u64_addr(aligned)?;
                self.set_reg(rt, (word >> sh) & 0xFF);
            } else if (w & 0xFFE0_FC00) == 0x3820_6800 {
                // STRB Wt, [Xn, Xm]
                let rm = ((w >> 16) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rt = (w & 31) as usize;
                let addr = self.get_reg(rn) + self.get_reg(rm);
                let aligned = addr & !7u64;
                let sh = ((addr & 7) * 8) as u32;
                let old = self.read_u64_addr(aligned)?;
                let b = self.get_reg(rt) & 0xFF;
                let updated = (old & !(0xFFu64 << sh)) | (b << sh);
                self.write_u64_addr(aligned, updated)?;
            } else if (w & 0xFFC0_0000) == 0xA980_0000 {
                // STP pre-index
                let imm7 = (((w >> 15) & 0x7F) as i32) << 25 >> 25;
                let rt2 = ((w >> 10) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rt1 = (w & 31) as usize;
                debug_assert_eq!(rn, 31);
                let new_sp = (self.sp as isize + (imm7 as isize) * 8) as usize;
                self.sp = new_sp;
                self.write_u64_addr(new_sp as u64, self.get_reg(rt1))?;
                self.write_u64_addr((new_sp + 8) as u64, self.get_reg(rt2))?;
            } else if (w & 0xFFC0_0000) == 0xA8C0_0000 {
                // LDP post-index
                let imm7 = (((w >> 15) & 0x7F) as i32) << 25 >> 25;
                let rt2 = ((w >> 10) & 31) as usize;
                let rn = ((w >> 5) & 31) as usize;
                let rt1 = (w & 31) as usize;
                debug_assert_eq!(rn, 31);
                let old_sp = self.sp;
                let v1 = self.read_u64_addr(old_sp as u64)?;
                let v2 = self.read_u64_addr((old_sp + 8) as u64)?;
                self.set_reg(rt1, v1);
                self.set_reg(rt2, v2);
                self.sp = (old_sp as isize + (imm7 as isize) * 8) as usize;
            } else if (w & 0xFFE0_0C00) == 0xF800_0C00 {
                // STR pre-index
                let imm9 = (((w >> 12) & 0x1FF) as i32) << 23 >> 23;
                let rn = ((w >> 5) & 31) as usize;
                let rt = (w & 31) as usize;
                debug_assert_eq!(rn, 31);
                let new_sp = (self.sp as isize + imm9 as isize) as usize;
                self.sp = new_sp;
                self.write_u64_addr(new_sp as u64, self.get_reg(rt))?;
            } else if (w & 0xFFE0_0C00) == 0xF840_0400 {
                // LDR post-index
                let imm9 = (((w >> 12) & 0x1FF) as i32) << 23 >> 23;
                let rn = ((w >> 5) & 31) as usize;
                let rt = (w & 31) as usize;
                debug_assert_eq!(rn, 31);
                let old_sp = self.sp;
                let v = self.read_u64_addr(old_sp as u64)?;
                self.set_reg(rt, v);
                self.sp = (old_sp as isize + imm9 as isize) as usize;
            } else {
                return Err(format!("ARM64 sim unsupported instruction 0x{w:08x} at pc={pc}"));
            }

            pc = next_pc;
        }
        Err("ARM64 sim fell off end of code without RET".to_string())
    }
}

pub fn run_arm64_sim_with_mem_arena(
    words: &[u32],
    arg0: u64,
    oracle_val: u64,
    mem: &mut [u64; 256],
    arena: &mut [u64],
) -> Result<(u64, Vec<Event>, u64), String> {
    let mut ctx = crate::jit_x64::JitCtx {
        events: Vec::new(),
        oracle_val,
    };
    let mut vtable = HostVTable {
        ctx: (&mut ctx as *mut crate::jit_x64::JitCtx) as *mut u64,
        mem: mem.as_mut_ptr(),
        emit_fn: crate::jit_x64::host_emit_collect,
        recv_fn: crate::jit_x64::host_recv_collect,
        arena: arena.as_mut_ptr(),
    };
    let mut sim = Arm64SimState::new(arg0, &mut vtable as *mut HostVTable);
    let res = sim.exec(words)?;
    Ok((res, ctx.events, mem[0]))
}

#[allow(dead_code)]
pub fn run_arm64_sim_with_mem(
    words: &[u32],
    arg0: u64,
    oracle_val: u64,
    mem: &mut [u64; 256],
) -> Result<(u64, Vec<Event>, u64), String> {
    let mut ctx = crate::jit_x64::JitCtx {
        events: Vec::new(),
        oracle_val,
    };
    let mut vtable = HostVTable {
        ctx: (&mut ctx as *mut crate::jit_x64::JitCtx) as *mut u64,
        mem: mem.as_mut_ptr(),
        emit_fn: crate::jit_x64::host_emit_collect,
        recv_fn: crate::jit_x64::host_recv_collect,
        arena: std::ptr::null_mut(),
    };
    let mut sim = Arm64SimState::new(arg0, &mut vtable as *mut HostVTable);
    let res = sim.exec(words)?;
    Ok((res, ctx.events, mem[0]))
}

pub fn run_arm64_sim(
    words: &[u32],
    arg0: u64,
    oracle_val: u64,
) -> Result<(u64, Vec<Event>, u64), String> {
    let mut mem = [0u64; 256];
    let mut arena = vec![0u64; crate::vm::ARENA_LEN];
    run_arm64_sim_with_mem_arena(words, arg0, oracle_val, &mut mem, &mut arena)
}
