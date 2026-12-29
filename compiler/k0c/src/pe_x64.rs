use std::fs;
use std::path::Path;

const TEXT_RVA: u32 = 0x1000;
const IMAGE_BASE: u64 = 0x1_4000_0000;

const IAT_EXIT_PROCESS: usize = 0;
const IAT_GET_STD_HANDLE: usize = 1;
const IAT_WRITE_FILE: usize = 2;
const IAT_READ_FILE: usize = 3;
const IAT_CREATE_FILE_A: usize = 4;
const IAT_CLOSE_HANDLE: usize = 5;
const IAT_GET_CMD_LINE_A: usize = 6;
const IAT_VIRTUAL_ALLOC: usize = 7;

const IMPORT_NAMES: [&[u8]; 8] = [
    b"ExitProcess\0",
    b"GetStdHandle\0",
    b"WriteFile\0",
    b"ReadFile\0",
    b"CreateFileA\0",
    b"CloseHandle\0",
    b"GetCommandLineA\0",
    b"VirtualAlloc\0",
];

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn patch_rel32_text(buf: &mut [u8], pos: usize, target_off: usize) {
    let next = (pos + 4) as i32;
    let rel = (target_off as i32) - next;
    buf[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
}

fn patch_rel32_rva(buf: &mut [u8], pos: usize, target_rva: u32) {
    let next_rva = TEXT_RVA + (pos as u32) + 4;
    let rel = (target_rva as i32) - (next_rva as i32);
    buf[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
}

/// Emit a standalone Windows x64 PE32+ console `.exe` (no external linker).
///
/// v3.5.0 Standalone Self-Hosting Runtime:
/// - Imports 8 `kernel32.dll` APIs (`ExitProcess`, `GetStdHandle`, `WriteFile`, `ReadFile`,
///   `CreateFileA`, `CloseHandle`, `GetCommandLineA`, `VirtualAlloc`).
/// - Allocates an 8 MB zero-initialized Arena via `VirtualAlloc` for `ArenaLoad`/`ArenaStore`
///   and byte-level `ArenaLoad8`/`ArenaStore8`.
/// - Implements live Win64 `pe_emit`/`pe_recv` RPC handlers on channels `!10`/`~11` for:
///   - `tool_id 10`: File Write (`path_idx:16 | buf_idx:16 | len:16`)
///   - `tool_id 11`: File Read (`path_idx:16 | buf_idx:16 | max_len:16`)
///   - `tool_id 18`: CLI Args Read (`buf_idx:16 | max_len:16`)
///   - `tool_id 19`: Stdout Write (`buf_idx:16 | len:16`)
/// - Prints the returned `u64` result as decimal to stdout and exits via `ExitProcess(result as u32)`.
pub fn emit_pe32_plus_exe(
    jit_code: &[u8],
    init_mem: &[(usize, u64)],
    out_path: &Path,
) -> Result<usize, String> {
    let pe = build_pe32_plus_bytes(jit_code, init_mem);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
    }
    fs::write(out_path, &pe).map_err(|e| format!("write '{}' failed: {e}", out_path.display()))?;
    Ok(pe.len())
}

/// Pure in-memory PE32+ image builder (also unit-tested directly on Linux/macOS/Windows).
pub fn build_pe32_plus_bytes(jit_code: &[u8], init_mem: &[(usize, u64)]) -> Vec<u8> {
    let mut text = Vec::with_capacity(1024 + jit_code.len());
    let mut iat_patches: Vec<(usize, usize)> = Vec::new(); // (pos_in_text, iat_slot)

    let emit_call_iat = |buf: &mut Vec<u8>, patches: &mut Vec<(usize, usize)>, slot: usize| {
        buf.extend_from_slice(&[0xFF, 0x15]); // call qword ptr [rip + disp32]
        patches.push((buf.len(), slot));
        buf.extend_from_slice(&0u32.to_le_bytes());
    };

    // =========================================================================
    // 1. Entry Point Stub (RVA 0x1000)
    // =========================================================================
    // On entry, rsp is 8 mod 16.
    // Allocate 2152 bytes (2152 + 8 = 2160 = 16 * 135 -> 0 mod 16).
    //   [rsp + 0    .. rsp + 32  ]: Win64 shadow space
    //   [rsp + 32   .. rsp + 2080]: mem[0..256] (2048 B)
    //   [rsp + 2080 .. rsp + 2120]: HostVTable (40 B):
    //       +2080: ctx       = rsp + 2120 (&PeRtCtx)
    //       +2088: mem       = rsp + 32
    //       +2096: emit_fn   = pe_emit
    //       +2104: recv_fn   = pe_recv
    //       +2112: arena     = VirtualAlloc(NULL, 0x80_0000, 0x3000, 0x04)
    //   [rsp + 2120 .. rsp + 2144]: PeRtCtx (24 B):
    //       +0  (+2120): arena_ptr (*mut u8)
    //       +8  (+2128): last_rpc_resp (u64)
    //       +16 (+2136): stdout_handle (HANDLE)
    text.extend_from_slice(&[0x48, 0x81, 0xEC]); // sub rsp, 2152
    text.extend_from_slice(&2152u32.to_le_bytes());

    // Zero mem[0..256]: xor eax, eax; lea rdi, [rsp+32]; mov ecx, 256; rep stosq
    text.extend_from_slice(&[0x31, 0xC0]);
    text.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x24, 0x20]);
    text.extend_from_slice(&[0xB9, 0x00, 0x01, 0x00, 0x00]);
    text.extend_from_slice(&[0xF3, 0x48, 0xAB]);

    // Pre-initialize @mem slots
    for &(slot, val) in init_mem {
        let disp = (32 + (slot & 255) * 8) as u32;
        text.extend_from_slice(&[0x48, 0xB8]); // mov rax, imm64
        text.extend_from_slice(&val.to_le_bytes());
        text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]); // mov [rsp + disp], rax
        text.extend_from_slice(&disp.to_le_bytes());
    }

    // Allocate 8 MB Arena: VirtualAlloc(NULL, 0x0080_0000, MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE)
    text.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    text.extend_from_slice(&[0xBA, 0x00, 0x00, 0x80, 0x00]); // mov edx, 0x0080_0000 (8 MB)
    text.extend_from_slice(&[0x41, 0xB8, 0x00, 0x30, 0x00, 0x00]); // mov r8d, 0x3000
    text.extend_from_slice(&[0x41, 0xB9, 0x04, 0x00, 0x00, 0x00]); // mov r9d, 0x04
    emit_call_iat(&mut text, &mut iat_patches, IAT_VIRTUAL_ALLOC);
    // Store arena pointer in HostVTable.arena ([rsp+2112]) and PeRtCtx.arena_ptr ([rsp+2120])
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2112u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2120u32.to_le_bytes());

    // PeRtCtx.last_rpc_resp ([rsp+2128]) = 0
    text.extend_from_slice(&[0x48, 0xC7, 0x84, 0x24]);
    text.extend_from_slice(&2128u32.to_le_bytes());
    text.extend_from_slice(&0u32.to_le_bytes());

    // GetStdHandle(-11) -> store in PeRtCtx.stdout_handle ([rsp+2136])
    text.extend_from_slice(&[0xB9, 0xF5, 0xFF, 0xFF, 0xFF]); // mov ecx, -11
    emit_call_iat(&mut text, &mut iat_patches, IAT_GET_STD_HANDLE);
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2136u32.to_le_bytes());

    // Build HostVTable at [rsp + 2080]:
    // +2080: ctx = rsp + 2120
    text.extend_from_slice(&[0x48, 0x8D, 0x84, 0x24]); // lea rax, [rsp+2120]
    text.extend_from_slice(&2120u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2080u32.to_le_bytes());
    // +2088: mem = rsp + 32
    text.extend_from_slice(&[0x48, 0x8D, 0x44, 0x24, 0x20]); // lea rax, [rsp+32]
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2088u32.to_le_bytes());
    // +2096: emit_fn = pe_emit
    text.extend_from_slice(&[0x48, 0x8D, 0x05]); // lea rax, [rip + disp_pe_emit]
    let lea_emit_patch = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2096u32.to_le_bytes());
    // +2104: recv_fn = pe_recv
    text.extend_from_slice(&[0x48, 0x8D, 0x05]); // lea rax, [rip + disp_pe_recv]
    let lea_recv_patch = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2104u32.to_le_bytes());

    // Call jit_code(arg0=0, vtable=rsp+2080)
    text.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    text.extend_from_slice(&[0x48, 0x8D, 0x94, 0x24]); // lea rdx, [rsp+2080]
    text.extend_from_slice(&2080u32.to_le_bytes());
    text.push(0xE8); // call jit_code
    let call_jit_patch = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // Save result in rbx
    text.extend_from_slice(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // Format rax as decimal + "\r\n" into scratch [rsp + 2080 .. rsp + 2112]
    text.extend_from_slice(&[0x48, 0x8D, 0xB4, 0x24]); // lea rsi, [rsp + 2110]
    text.extend_from_slice(&2110u32.to_le_bytes());
    text.extend_from_slice(&[0x66, 0xC7, 0x06, 0x0D, 0x0A]); // mov word ptr [rsi], 0x0A0D ("\r\n")
    text.extend_from_slice(&[0x41, 0xBA, 0x0A, 0x00, 0x00, 0x00]); // mov r10d, 10
    text.extend_from_slice(&[0xBF, 0x02, 0x00, 0x00, 0x00]); // mov edi, 2 (len)

    let div_loop = text.len();
    text.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    text.extend_from_slice(&[0x49, 0xF7, 0xF2]); // div r10
    text.extend_from_slice(&[0x80, 0xC2, 0x30]); // add dl, '0'
    text.extend_from_slice(&[0x48, 0xFF, 0xCE]); // dec rsi
    text.extend_from_slice(&[0x88, 0x16]); // mov [rsi], dl
    text.extend_from_slice(&[0xFF, 0xC7]); // inc edi
    text.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    let jnz_rel = (div_loop as isize) - ((text.len() + 2) as isize);
    text.extend_from_slice(&[0x75, jnz_rel as i8 as u8]);

    // WriteFile(hStdout=[rsp+2136], buf=rsi, len=edi, &written=[rsp+2048], lpOverlapped=0)
    text.extend_from_slice(&[0x48, 0x8B, 0x8C, 0x24]); // mov rcx, [rsp+2136]
    text.extend_from_slice(&2136u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0x89, 0xF2]); // mov rdx, rsi
    text.extend_from_slice(&[0x41, 0x89, 0xF8]); // mov r8d, edi
    text.extend_from_slice(&[0x4C, 0x8D, 0x8C, 0x24]); // lea r9, [rsp+2048]
    text.extend_from_slice(&2048u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // mov qword [rsp+32], 0
    emit_call_iat(&mut text, &mut iat_patches, IAT_WRITE_FILE);

    // ExitProcess(ebx)
    text.extend_from_slice(&[0x89, 0xD9]); // mov ecx, ebx
    emit_call_iat(&mut text, &mut iat_patches, IAT_EXIT_PROCESS);

    // =========================================================================
    // 2. pe_recv(rcx = ctx, rdx = ch) -> rax
    // =========================================================================
    let pe_recv_off = text.len();
    // cmp rdx, 11; jne .zero; mov rax, [rcx+8]; ret; .zero: xor eax, eax; ret
    text.extend_from_slice(&[0x48, 0x83, 0xFA, 0x0B]); // cmp rdx, 11
    text.extend_from_slice(&[0x75, 0x05]); // jne +5
    text.extend_from_slice(&[0x48, 0x8B, 0x41, 0x08]); // mov rax, [rcx + 8]
    text.push(0xC3); // ret
    text.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret

    // =========================================================================
    // 3. pe_emit(rcx = ctx, rdx = ch, r8 = payload) -> rax
    // =========================================================================
    let pe_emit_off = text.len();
    // Fast-path: if ch != 10 { return 0; }
    text.extend_from_slice(&[0x48, 0x83, 0xFA, 0x0A]); // cmp rdx, 10
    text.extend_from_slice(&[0x74, 0x03]); // je +3
    text.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret

    // Prologue: 7 pushes (56B) + entry 8 = 64B (0 mod 16), sub rsp, 80 (0 mod 16)
    text.extend_from_slice(&[
        0x53, // push rbx
        0x56, // push rsi
        0x57, // push rdi
        0x41, 0x54, // push r12
        0x41, 0x55, // push r13
        0x41, 0x56, // push r14
        0x41, 0x57, // push r15
        0x48, 0x83, 0xEC, 0x50, // sub rsp, 80
    ]);
    // r12 = ctx, r13 = ctx->arena_ptr, r14 = payload
    text.extend_from_slice(&[0x49, 0x89, 0xCC]); // mov r12, rcx
    text.extend_from_slice(&[0x4D, 0x8B, 0x2C, 0x24]); // mov r13, [r12]
    text.extend_from_slice(&[0x4D, 0x89, 0xC6]); // mov r14, r8

    // Default error response in rbx: STATUS_ERR_IO (1) << 56
    text.extend_from_slice(&[0x48, 0xBB]); // mov rbx, 0x0100_0000_0000_0000
    text.extend_from_slice(&(1u64 << 56).to_le_bytes());

    // tool_id = r14 >> 48 -> eax
    text.extend_from_slice(&[0x4C, 0x89, 0xF0]); // mov rax, r14
    text.extend_from_slice(&[0x48, 0xC1, 0xE8, 0x30]); // shr rax, 48

    // Dispatch tool_id: 19 (stdout), 18 (cli args), 10 (file write), 11 (file read)
    text.extend_from_slice(&[0x83, 0xF8, 19]); // cmp eax, 19
    text.extend_from_slice(&[0x0F, 0x84]); // je case_19
    let je_19 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    text.extend_from_slice(&[0x83, 0xF8, 18]); // cmp eax, 18
    text.extend_from_slice(&[0x0F, 0x84]); // je case_18
    let je_18 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    text.extend_from_slice(&[0x83, 0xF8, 10]); // cmp eax, 10
    text.extend_from_slice(&[0x0F, 0x84]); // je case_10
    let je_10 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    text.extend_from_slice(&[0x83, 0xF8, 20]); // cmp eax, 20 (file append)
    text.extend_from_slice(&[0x0F, 0x84]); // je case_20
    let je_20 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    text.extend_from_slice(&[0x83, 0xF8, 11]); // cmp eax, 11
    text.extend_from_slice(&[0x0F, 0x84]); // je case_11
    let je_11 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // Unknown tool_id -> STATUS 255 << 56
    text.extend_from_slice(&[0x48, 0xBB]);
    text.extend_from_slice(&(255u64 << 56).to_le_bytes());
    text.push(0xE9); // jmp done
    let jmp_done_unk = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // --- Case 19: Stdout Write (buf_idx = r14 & 0xFFFF, len = (r14 >> 16) & 0xFFFF) ---
    let case_19_off = text.len();
    // rdx = r13 + (r14 & 0xFFFF) * 8
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xD6]); // movzx r10d, r14w
    text.extend_from_slice(&[0x4B, 0x8D, 0x54, 0xD5, 0x00]); // lea rdx, [r13 + r10*8]
    // r8d = (r14 >> 16) & 0xFFFF
    text.extend_from_slice(&[0x4D, 0x89, 0xF0]); // mov r8, r14
    text.extend_from_slice(&[0x49, 0xC1, 0xE8, 0x10]); // shr r8, 16
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xC0]); // movzx r8d, r8w
    // rcx = ctx->stdout_handle ([r12 + 16])
    text.extend_from_slice(&[0x49, 0x8B, 0x4C, 0x24, 0x10]); // mov rcx, [r12 + 16]
    // r9 = &[rsp + 56] (&written), [rsp + 32] = 0 (lpOverlapped)
    text.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x38]); // lea r9, [rsp + 56]
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    emit_call_iat(&mut text, &mut iat_patches, IAT_WRITE_FILE);
    text.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    text.extend_from_slice(&[0x0F, 0x84]); // jz done (keeps STATUS_ERR_IO in rbx)
    let jz_19_err = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());
    text.extend_from_slice(&[0x8B, 0x5C, 0x24, 0x38]); // mov ebx, dword ptr [rsp + 56] (STATUS_OK)
    text.push(0xE9); // jmp done
    let jmp_done_19 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // --- Case 18: CLI Args Read (buf_idx = r14 & 0xFFFF, max_len = (r14 >> 16) & 0xFFFF) ---
    let case_18_off = text.len();
    emit_call_iat(&mut text, &mut iat_patches, IAT_GET_CMD_LINE_A);
    // rsi = rax (LPCSTR cmdline)
    text.extend_from_slice(&[0x48, 0x89, 0xC6]); // mov rsi, rax
    // rdi = r13 + (r14 & 0xFFFF) * 8
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xD6]); // movzx r10d, r14w
    text.extend_from_slice(&[0x4B, 0x8D, 0x7C, 0xD5, 0x00]); // lea rdi, [r13 + r10*8]
    // ecx = (r14 >> 16) & 0xFFFF (max_len)
    text.extend_from_slice(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    text.extend_from_slice(&[0x48, 0xC1, 0xE9, 0x10]); // shr rcx, 16
    text.extend_from_slice(&[0x0F, 0xB7, 0xC9]); // movzx ecx, cx
    text.extend_from_slice(&[0x31, 0xDB]); // xor ebx, ebx (count = 0)
    let cli_loop = text.len();
    text.extend_from_slice(&[0x39, 0xCB]); // cmp ebx, ecx
    text.extend_from_slice(&[0x73, 0x0E]); // jae +12 (to done)
    text.extend_from_slice(&[0x8A, 0x04, 0x1E]); // mov al, [rsi + rbx]
    text.extend_from_slice(&[0x84, 0xC0]); // test al, al
    text.extend_from_slice(&[0x74, 0x07]); // jz +5 (to done)
    text.extend_from_slice(&[0x88, 0x04, 0x1F]); // mov [rdi + rbx], al
    text.extend_from_slice(&[0xFF, 0xC3]); // inc ebx
    let cli_jmp_rel = (cli_loop as isize) - ((text.len() + 2) as isize);
    text.extend_from_slice(&[0xEB, cli_jmp_rel as i8 as u8]); // jmp cli_loop
    // Done copying: rbx = count (status 0 = OK)
    text.push(0xE9);
    let jmp_done_18 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // --- Case 10: File Write (path_idx = r14&0xFFFF, buf_idx = (r14>>16)&0xFFFF, len = (r14>>32)&0xFFFF) ---
    let case_10_off = text.len();
    text.extend_from_slice(&[0xBA, 0x00, 0x00, 0x00, 0x40]); // mov edx, 0x40000000 (GENERIC_WRITE)
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 2, 0, 0, 0]); // [rsp+32] = 2 (CREATE_ALWAYS)
    text.push(0xEB); // jmp case_10_open
    let jmp_case10_open = text.len();
    text.push(0);
    // --- Case 20: File Append (same payload as Case 10, FILE_APPEND_DATA=4, OPEN_ALWAYS=4) ---
    let case_20_off = text.len();
    text.extend_from_slice(&[0xBA, 0x04, 0x00, 0x00, 0x00]); // mov edx, 4 (FILE_APPEND_DATA)
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 4, 0, 0, 0]); // [rsp+32] = 4 (OPEN_ALWAYS)
    let case_10_open_off = text.len();
    // CreateFileA(path_ptr, edx, 0, 0, [rsp+32], FILE_ATTRIBUTE_NORMAL=0x80, 0)
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xD6]); // movzx r10d, r14w
    text.extend_from_slice(&[0x4B, 0x8D, 0x4C, 0xD5, 0x00]); // lea rcx, [r13 + r10*8]
    text.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    text.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80, 0, 0, 0]); // [rsp+40] = 0x80
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]); // [rsp+48] = 0
    emit_call_iat(&mut text, &mut iat_patches, IAT_CREATE_FILE_A);
    text.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF]); // cmp rax, -1 (INVALID_HANDLE_VALUE)
    text.extend_from_slice(&[0x0F, 0x84]); // je done
    let je_10_err = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());
    text.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax (handle)

    // WriteFile(r15, r13 + buf_idx*8, len, &[rsp+56], 0)
    text.extend_from_slice(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    text.extend_from_slice(&[0x4D, 0x89, 0xF2]); // mov r10, r14
    text.extend_from_slice(&[0x49, 0xC1, 0xEA, 0x10]); // shr r10, 16
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xD2]); // movzx r10d, r10w
    text.extend_from_slice(&[0x4B, 0x8D, 0x54, 0xD5, 0x00]); // lea rdx, [r13 + r10*8]
    text.extend_from_slice(&[0x4D, 0x89, 0xF0]); // mov r8, r14
    text.extend_from_slice(&[0x49, 0xC1, 0xE8, 0x20]); // shr r8, 32
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xC0]); // movzx r8d, r8w
    text.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x38]); // lea r9, [rsp + 56]
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    emit_call_iat(&mut text, &mut iat_patches, IAT_WRITE_FILE);
    text.extend_from_slice(&[0x89, 0xC6]); // mov esi, eax (save ok flag)
    text.extend_from_slice(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    emit_call_iat(&mut text, &mut iat_patches, IAT_CLOSE_HANDLE);
    text.extend_from_slice(&[0x85, 0xF6]); // test esi, esi
    text.extend_from_slice(&[0x0F, 0x84]); // jz done
    let jz_10_werr = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());
    text.extend_from_slice(&[0x8B, 0x5C, 0x24, 0x38]); // mov ebx, dword ptr [rsp + 56]
    text.push(0xE9);
    let jmp_done_10 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // --- Case 11: File Read (path_idx = r14&0xFFFF, buf_idx = (r14>>16)&0xFFFF, max_len = (r14>>32)&0xFFFF) ---
    let case_11_off = text.len();
    // CreateFileA(path_ptr, GENERIC_READ=0x80000000, FILE_SHARE_READ=1, 0, OPEN_EXISTING=3, 0x80, 0)
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xD6]); // movzx r10d, r14w
    text.extend_from_slice(&[0x4B, 0x8D, 0x4C, 0xD5, 0x00]); // lea rcx, [r13 + r10*8]
    text.extend_from_slice(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // mov edx, 0x80000000
    text.extend_from_slice(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1 (FILE_SHARE_READ)
    text.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 3, 0, 0, 0]); // [rsp+32] = 3 (OPEN_EXISTING)
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80, 0, 0, 0]); // [rsp+40] = 0x80
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]); // [rsp+48] = 0
    emit_call_iat(&mut text, &mut iat_patches, IAT_CREATE_FILE_A);
    text.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF]); // cmp rax, -1
    text.extend_from_slice(&[0x0F, 0x84]); // je done
    let je_11_err = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());
    text.extend_from_slice(&[0x49, 0x89, 0xC7]); // mov r15, rax

    // ReadFile(r15, r13 + buf_idx*8, max_len, &[rsp+56], 0)
    text.extend_from_slice(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    text.extend_from_slice(&[0x4D, 0x89, 0xF2]); // mov r10, r14
    text.extend_from_slice(&[0x49, 0xC1, 0xEA, 0x10]); // shr r10, 16
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xD2]); // movzx r10d, r10w
    text.extend_from_slice(&[0x4B, 0x8D, 0x54, 0xD5, 0x00]); // lea rdx, [r13 + r10*8]
    text.extend_from_slice(&[0x4D, 0x89, 0xF0]); // mov r8, r14
    text.extend_from_slice(&[0x49, 0xC1, 0xE8, 0x20]); // shr r8, 32
    text.extend_from_slice(&[0x45, 0x0F, 0xB7, 0xC0]); // movzx r8d, r8w
    text.extend_from_slice(&[0x45, 0x85, 0xC0]); // test r8d, r8d
    text.extend_from_slice(&[0x75, 0x06]); // jnz +6
    text.extend_from_slice(&[0x41, 0xB8, 0x00, 0x00, 0x04, 0x00]); // mov r8d, 262144 (256 KB)
    text.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x38]); // lea r9, [rsp + 56]
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    emit_call_iat(&mut text, &mut iat_patches, IAT_READ_FILE);
    text.extend_from_slice(&[0x89, 0xC6]); // mov esi, eax
    text.extend_from_slice(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    emit_call_iat(&mut text, &mut iat_patches, IAT_CLOSE_HANDLE);
    text.extend_from_slice(&[0x85, 0xF6]); // test esi, esi
    text.extend_from_slice(&[0x0F, 0x84]); // jz done
    let jz_11_rerr = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());
    text.extend_from_slice(&[0x8B, 0x5C, 0x24, 0x38]); // mov ebx, dword ptr [rsp + 56]

    // --- Done epilogue ---
    let pe_emit_done = text.len();
    text.extend_from_slice(&[0x49, 0x89, 0x5C, 0x24, 0x08]); // mov [r12 + 8], rbx (last_rpc_resp)
    text.extend_from_slice(&[0x48, 0x89, 0xD8]); // mov rax, rbx
    text.extend_from_slice(&[
        0x48, 0x83, 0xC4, 0x50, // add rsp, 80
        0x41, 0x5F, // pop r15
        0x41, 0x5E, // pop r14
        0x41, 0x5D, // pop r13
        0x41, 0x5C, // pop r12
        0x5F, // pop rdi
        0x5E, // pop rsi
        0x5B, // pop rbx
        0xC3, // ret
    ]);

    // =========================================================================
    // 4. Append compiled K0 JIT machine code
    // =========================================================================
    let jit_off = text.len();
    text.extend_from_slice(jit_code);

    // Patch all internal .text relative jumps/calls
    patch_rel32_text(&mut text, lea_emit_patch, pe_emit_off);
    patch_rel32_text(&mut text, lea_recv_patch, pe_recv_off);
    patch_rel32_text(&mut text, call_jit_patch, jit_off);
    patch_rel32_text(&mut text, je_19, case_19_off);
    patch_rel32_text(&mut text, je_18, case_18_off);
    patch_rel32_text(&mut text, je_10, case_10_off);
    patch_rel32_text(&mut text, je_20, case_20_off);
    text[jmp_case10_open] = ((case_10_open_off as isize) - ((jmp_case10_open + 1) as isize)) as i8 as u8;
    patch_rel32_text(&mut text, je_11, case_11_off);
    patch_rel32_text(&mut text, jmp_done_unk, pe_emit_done);
    patch_rel32_text(&mut text, jz_19_err, pe_emit_done);
    patch_rel32_text(&mut text, jmp_done_19, pe_emit_done);
    patch_rel32_text(&mut text, jmp_done_18, pe_emit_done);
    patch_rel32_text(&mut text, je_10_err, pe_emit_done);
    patch_rel32_text(&mut text, jz_10_werr, pe_emit_done);
    patch_rel32_text(&mut text, jmp_done_10, pe_emit_done);
    patch_rel32_text(&mut text, je_11_err, pe_emit_done);
    patch_rel32_text(&mut text, jz_11_rerr, pe_emit_done);

    // Compute dynamic .idata RVA so large .text (>4 KB) never collides with .idata
    let text_virt_size = text.len() as u32;
    let text_raw_size = align_up(text.len(), 0x200);
    let idata_rva = align_up(TEXT_RVA as usize + text_raw_size, 0x1000) as u32;

    // =========================================================================
    // 5. Build .idata section (8 kernel32.dll imports)
    // =========================================================================
    // +0x00: IDT (2 * 20 = 40 B = 0x28)
    // +0x28: ILT (9 * 8  = 72 B = 0x48)
    // +0x70: IAT (9 * 8  = 72 B = 0x48)
    // +0xB8: "kernel32.dll\0" (padded to 0xC8)
    // +0xC8: Hint/Name entries (2-byte aligned)
    let ilt_off = 0x28usize;
    let iat_off = 0x70usize;
    let dll_name_off = 0xB8usize;
    let mut cursor = 0xC8usize;

    let ilt_rva = idata_rva + ilt_off as u32;
    let iat_rva = idata_rva + iat_off as u32;
    let dll_name_rva = idata_rva + dll_name_off as u32;

    let mut idata = vec![0u8; 0x200];
    // IDT[0]
    idata[0x00..0x04].copy_from_slice(&ilt_rva.to_le_bytes());
    idata[0x0C..0x10].copy_from_slice(&dll_name_rva.to_le_bytes());
    idata[0x10..0x14].copy_from_slice(&iat_rva.to_le_bytes());
    idata[dll_name_off..dll_name_off + 13].copy_from_slice(b"kernel32.dll\0");

    for (idx, name) in IMPORT_NAMES.iter().enumerate() {
        let hn_rva = idata_rva + cursor as u32;
        // Write 2-byte hint (0) + ASCII name
        idata[cursor + 2..cursor + 2 + name.len()].copy_from_slice(name);
        cursor = align_up(cursor + 2 + name.len(), 2);
        // Write ILT and IAT entry
        let entry = (hn_rva as u64).to_le_bytes();
        idata[ilt_off + idx * 8..ilt_off + (idx + 1) * 8].copy_from_slice(&entry);
        idata[iat_off + idx * 8..iat_off + (idx + 1) * 8].copy_from_slice(&entry);
    }
    let idata_virt_size = cursor as u32;
    let idata_raw_size = align_up(cursor, 0x200);
    idata.resize(idata_raw_size, 0);

    // Patch all RIP-relative IAT calls in .text now that idata_rva is finalized
    for (pos, slot) in iat_patches {
        let target_rva = iat_rva + (slot as u32) * 8;
        patch_rel32_rva(&mut text, pos, target_rva);
    }
    text.resize(text_raw_size, 0);

    // =========================================================================
    // 6. Assemble PE32+ Headers (512 bytes)
    // =========================================================================
    let size_of_headers = 0x200u32;
    let text_raw_ptr = size_of_headers;
    let idata_raw_ptr = text_raw_ptr + text_raw_size as u32;
    let size_of_image = align_up(idata_rva as usize + idata_raw_size, 0x1000) as u32;

    let mut hdr = vec![0u8; size_of_headers as usize];
    hdr[0..2].copy_from_slice(b"MZ");
    let pe_off = 0x40u32;
    hdr[0x3C..0x40].copy_from_slice(&pe_off.to_le_bytes());

    let p = pe_off as usize;
    hdr[p..p + 4].copy_from_slice(b"PE\0\0");
    hdr[p + 4..p + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
    hdr[p + 6..p + 8].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
    hdr[p + 20..p + 22].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader
    hdr[p + 22..p + 24].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    let opt = p + 24;
    hdr[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // Magic PE32+
    hdr[opt + 4..opt + 8].copy_from_slice(&(text_raw_size as u32).to_le_bytes());
    hdr[opt + 16..opt + 20].copy_from_slice(&TEXT_RVA.to_le_bytes()); // AddressOfEntryPoint
    hdr[opt + 20..opt + 24].copy_from_slice(&TEXT_RVA.to_le_bytes()); // BaseOfCode
    hdr[opt + 24..opt + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
    hdr[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    hdr[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
    hdr[opt + 40..opt + 42].copy_from_slice(&6u16.to_le_bytes()); // MajorOSVersion
    hdr[opt + 48..opt + 50].copy_from_slice(&6u16.to_le_bytes()); // MajorSubsystemVersion
    hdr[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
    hdr[opt + 60..opt + 64].copy_from_slice(&size_of_headers.to_le_bytes());
    hdr[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Windows CUI (Console)
    hdr[opt + 70..opt + 72].copy_from_slice(&0x8160u16.to_le_bytes()); // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT | TSA
    hdr[opt + 72..opt + 80].copy_from_slice(&0x100000u64.to_le_bytes()); // SizeOfStackReserve
    hdr[opt + 80..opt + 88].copy_from_slice(&0x1000u64.to_le_bytes()); // SizeOfStackCommit
    hdr[opt + 88..opt + 96].copy_from_slice(&0x100000u64.to_le_bytes()); // SizeOfHeapReserve
    hdr[opt + 96..opt + 104].copy_from_slice(&0x1000u64.to_le_bytes()); // SizeOfHeapCommit
    hdr[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    // DataDirectory[1] = Import Table, DataDirectory[12] = IAT
    let dd = opt + 112;
    hdr[dd + 8..dd + 12].copy_from_slice(&idata_rva.to_le_bytes());
    hdr[dd + 12..dd + 16].copy_from_slice(&40u32.to_le_bytes());
    hdr[dd + 96..dd + 100].copy_from_slice(&iat_rva.to_le_bytes());
    hdr[dd + 100..dd + 104].copy_from_slice(&((IMPORT_NAMES.len() as u32 + 1) * 8).to_le_bytes());

    // Section Headers
    let sh = opt + 240;
    hdr[sh..sh + 8].copy_from_slice(b".text\0\0\0");
    hdr[sh + 8..sh + 12].copy_from_slice(&text_virt_size.to_le_bytes());
    hdr[sh + 12..sh + 16].copy_from_slice(&TEXT_RVA.to_le_bytes());
    hdr[sh + 16..sh + 20].copy_from_slice(&(text_raw_size as u32).to_le_bytes());
    hdr[sh + 20..sh + 24].copy_from_slice(&text_raw_ptr.to_le_bytes());
    hdr[sh + 36..sh + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE | EXECUTE | READ

    let sh2 = sh + 40;
    hdr[sh2..sh2 + 8].copy_from_slice(b".idata\0\0");
    hdr[sh2 + 8..sh2 + 12].copy_from_slice(&idata_virt_size.to_le_bytes());
    hdr[sh2 + 12..sh2 + 16].copy_from_slice(&idata_rva.to_le_bytes());
    hdr[sh2 + 16..sh2 + 20].copy_from_slice(&(idata_raw_size as u32).to_le_bytes());
    hdr[sh2 + 20..sh2 + 24].copy_from_slice(&idata_raw_ptr.to_le_bytes());
    hdr[sh2 + 36..sh2 + 40].copy_from_slice(&0xC000_0040u32.to_le_bytes()); // INITIALIZED_DATA | READ | WRITE

    let mut pe = Vec::with_capacity(size_of_headers as usize + text.len() + idata.len());
    pe.extend_from_slice(&hdr);
    pe.extend_from_slice(&text);
    pe.extend_from_slice(&idata);
    pe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pe32_plus_imports_and_dynamic_idata_rva() {
        // 1. Small JIT payload -> .idata at 0x2000
        let small = build_pe32_plus_bytes(&[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3], &[]);
        assert_eq!(&small[0..2], b"MZ");
        assert_eq!(&small[0x40..0x44], b"PE\0\0");
        assert_eq!(u16::from_le_bytes([small[0x44], small[0x45]]), 0x8664);
        assert_eq!(u16::from_le_bytes([small[0x58], small[0x59]]), 0x020B);
        let idata_rva_small = u32::from_le_bytes(small[0x58 + 112 + 8..0x58 + 112 + 12].try_into().unwrap());
        assert_eq!(idata_rva_small, 0x2000);
        for name in IMPORT_NAMES {
            assert!(
                small.windows(name.len()).any(|w| w == name),
                "missing import {:?}",
                std::str::from_utf8(name)
            );
        }

        // 2. Large JIT payload (8192 bytes) -> .idata dynamically shifts past .text
        let large_jit = vec![0x90u8; 8192];
        let large = build_pe32_plus_bytes(&large_jit, &[]);
        let idata_rva_large = u32::from_le_bytes(large[0x58 + 112 + 8..0x58 + 112 + 12].try_into().unwrap());
        assert!(idata_rva_large >= 0x4000, "expected shifted idata_rva >= 0x4000, got 0x{idata_rva_large:X}");
        assert_eq!(idata_rva_large & 0xFFF, 0);
    }
}
