use std::fs;
use std::path::Path;

const TEXT_RVA: u32 = 0x1000;
const IDATA_RVA: u32 = 0x2000;
const IMAGE_BASE: u64 = 0x1_4000_0000;

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Emit a minimal standalone Windows x64 PE32+ console `.exe` (no external linker).
/// Prints the computed `u64` result to stdout and exits with `ExitProcess(result as u32)`.
pub fn emit_pe32_plus_exe(
    jit_code: &[u8],
    init_mem: &[(usize, u64)],
    out_path: &Path,
) -> Result<usize, String> {
    // --- Build .idata section (at RVA 0x2000) ---
    // Layout:
    // +0x00: Import Descriptor[0] (kernel32.dll, 20B) + Descriptor[1] (20B zeros) = 40B (0x28)
    // +0x28: ILT (4 * 8 = 32B): ExitProcess, GetStdHandle, WriteFile, 0
    // +0x48: IAT (4 * 8 = 32B): ExitProcess, GetStdHandle, WriteFile, 0
    // +0x68: "kernel32.dll\0" (14B padded)
    // +0x76: Hint/Name ExitProcess (2B + 12B = 14B)
    // +0x84: Hint/Name GetStdHandle (2B + 13B -> 16B)
    // +0x94: Hint/Name WriteFile (2B + 10B = 12B)
    let ilt_rva = IDATA_RVA + 0x28;
    let iat_rva = IDATA_RVA + 0x48;
    let iat_exit_rva = iat_rva;
    let iat_stdhandle_rva = iat_rva + 8;
    let iat_writefile_rva = iat_rva + 16;

    let dll_name_rva = IDATA_RVA + 0x68;
    let hn_exit_rva = IDATA_RVA + 0x76;
    let hn_stdhandle_rva = IDATA_RVA + 0x84;
    let hn_writefile_rva = IDATA_RVA + 0x94;

    let mut idata = vec![0u8; 0x200];
    // IDT[0]
    idata[0x00..0x04].copy_from_slice(&ilt_rva.to_le_bytes()); // OriginalFirstThunk
    idata[0x0C..0x10].copy_from_slice(&dll_name_rva.to_le_bytes()); // Name
    idata[0x10..0x14].copy_from_slice(&iat_rva.to_le_bytes()); // FirstThunk

    // ILT & IAT
    for base in [0x28usize, 0x48usize] {
        idata[base..base + 8].copy_from_slice(&(hn_exit_rva as u64).to_le_bytes());
        idata[base + 8..base + 16].copy_from_slice(&(hn_stdhandle_rva as u64).to_le_bytes());
        idata[base + 16..base + 24].copy_from_slice(&(hn_writefile_rva as u64).to_le_bytes());
    }

    idata[0x68..0x68 + 13].copy_from_slice(b"kernel32.dll\0");
    // Hint (0) + Name
    idata[0x78..0x78 + 12].copy_from_slice(b"ExitProcess\0");
    idata[0x86..0x86 + 13].copy_from_slice(b"GetStdHandle\0");
    idata[0x96..0x96 + 10].copy_from_slice(b"WriteFile\0");

    // --- Build .text section (at RVA 0x1000) ---
    let mut text = Vec::with_capacity(512 + jit_code.len());

    // Entry stub:
    // rsp is 8 mod 16 on entry. Allocate 2120 bytes (2120 + 8 = 2128 = 16*133 -> 0 mod 16).
    // [rsp+32 .. rsp+2080] = mem[0..256]
    // [rsp+2080 .. rsp+2112] = HostVTable (32B)
    text.extend_from_slice(&[0x48, 0x81, 0xEC]); // sub rsp, 2120
    text.extend_from_slice(&2120u32.to_le_bytes());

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

    // Build HostVTable at [rsp + 2080]:
    // ctx = 0
    text.extend_from_slice(&[0x48, 0xC7, 0x84, 0x24]);
    text.extend_from_slice(&2080u32.to_le_bytes());
    text.extend_from_slice(&0u32.to_le_bytes());
    // mem = rsp + 32
    text.extend_from_slice(&[0x48, 0x8D, 0x44, 0x24, 0x20]); // lea rax, [rsp+32]
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2088u32.to_le_bytes());
    // emit_fn / recv_fn = stub_noop (patch rel32 later)
    text.extend_from_slice(&[0x48, 0x8D, 0x05]); // lea rax, [rip + disp_noop]
    let lea_noop1 = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2096u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
    text.extend_from_slice(&2104u32.to_le_bytes());
    // arena = 0 at [rsp + 2112]
    text.extend_from_slice(&[0x48, 0xC7, 0x84, 0x24]);
    text.extend_from_slice(&2112u32.to_le_bytes());
    text.extend_from_slice(&0u32.to_le_bytes());

    // Call jit_code(arg0=0, vtable=rsp+2080)
    text.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    text.extend_from_slice(&[0x48, 0x8D, 0x94, 0x24]); // lea rdx, [rsp+2080]
    text.extend_from_slice(&2080u32.to_le_bytes());
    text.push(0xE8); // call jit_code
    let call_jit_patch = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // Save result in rbx
    text.extend_from_slice(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // Format rax as decimal + "\r\n" into buffer at [rsp + 2080 .. rsp + 2112]
    // rsi = write cursor starting at rsp + 2110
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

    // GetStdHandle(-11)
    text.extend_from_slice(&[0xB9, 0xF5, 0xFF, 0xFF, 0xFF]); // mov ecx, -11
    text.extend_from_slice(&[0xFF, 0x15]); // call [rip + disp_stdhandle]
    let call_std_patch = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // WriteFile(hStdout=rax, buf=rsi, len=edi, &written=[rsp+2048], lpOverlapped=0)
    text.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    text.extend_from_slice(&[0x48, 0x89, 0xF2]); // mov rdx, rsi
    text.extend_from_slice(&[0x41, 0x89, 0xF8]); // mov r8d, edi
    text.extend_from_slice(&[0x4C, 0x8D, 0x8C, 0x24]); // lea r9, [rsp+2048]
    text.extend_from_slice(&2048u32.to_le_bytes());
    text.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // mov qword [rsp+32], 0
    text.extend_from_slice(&[0xFF, 0x15]); // call [rip + disp_writefile]
    let call_wf_patch = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // ExitProcess(ebx)
    text.extend_from_slice(&[0x89, 0xD9]); // mov ecx, ebx
    text.extend_from_slice(&[0xFF, 0x15]); // call [rip + disp_exit]
    let call_exit_patch = text.len();
    text.extend_from_slice(&0u32.to_le_bytes());

    // stub_noop: xor eax, eax; ret
    let noop_off = text.len();
    text.extend_from_slice(&[0x31, 0xC0, 0xC3]);

    // jit_code
    let jit_off = text.len();
    text.extend_from_slice(jit_code);

    // Patch relative offsets
    let patch_rel = |buf: &mut [u8], pos: usize, target_rva: u32| {
        let next_rva = TEXT_RVA + (pos as u32) + 4;
        let rel = (target_rva as i32) - (next_rva as i32);
        buf[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
    };
    patch_rel(&mut text, lea_noop1, TEXT_RVA + noop_off as u32);
    patch_rel(&mut text, call_jit_patch, TEXT_RVA + jit_off as u32);
    patch_rel(&mut text, call_std_patch, iat_stdhandle_rva);
    patch_rel(&mut text, call_wf_patch, iat_writefile_rva);
    patch_rel(&mut text, call_exit_patch, iat_exit_rva);

    let text_raw_size = align_up(text.len(), 0x200);
    let text_virt_size = text.len() as u32;
    text.resize(text_raw_size, 0);

    let idata_raw_size = idata.len(); // 0x200
    let idata_virt_size = 0xB0u32;

    let size_of_headers = 0x200u32;
    let text_raw_ptr = size_of_headers;
    let idata_raw_ptr = text_raw_ptr + text_raw_size as u32;
    let size_of_image = align_up(IDATA_RVA as usize + idata_raw_size, 0x1000) as u32;

    // --- Assemble PE32+ Headers (512 bytes) ---
    let mut hdr = vec![0u8; size_of_headers as usize];
    // DOS Header
    hdr[0..2].copy_from_slice(b"MZ");
    let pe_off = 0x40u32;
    hdr[0x3C..0x40].copy_from_slice(&pe_off.to_le_bytes());

    // PE Signature + COFF Header (24B at 0x40)
    let p = pe_off as usize;
    hdr[p..p + 4].copy_from_slice(b"PE\0\0");
    hdr[p + 4..p + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
    hdr[p + 6..p + 8].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
    hdr[p + 20..p + 22].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader
    hdr[p + 22..p + 24].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // Optional Header PE32+ (240B at p+24)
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
    hdr[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem: Windows CUI (Console)
    hdr[opt + 70..opt + 72].copy_from_slice(&0x8160u16.to_le_bytes()); // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT | TERMINAL_SERVER_AWARE
    hdr[opt + 72..opt + 80].copy_from_slice(&0x100000u64.to_le_bytes()); // SizeOfStackReserve
    hdr[opt + 80..opt + 88].copy_from_slice(&0x1000u64.to_le_bytes()); // SizeOfStackCommit
    hdr[opt + 88..opt + 96].copy_from_slice(&0x100000u64.to_le_bytes()); // SizeOfHeapReserve
    hdr[opt + 96..opt + 104].copy_from_slice(&0x1000u64.to_le_bytes()); // SizeOfHeapCommit
    hdr[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    // DataDirectory[1] = Import Table
    let dd = opt + 112;
    hdr[dd + 8..dd + 12].copy_from_slice(&IDATA_RVA.to_le_bytes());
    hdr[dd + 12..dd + 16].copy_from_slice(&40u32.to_le_bytes());
    // DataDirectory[12] = IAT
    hdr[dd + 96..dd + 100].copy_from_slice(&iat_rva.to_le_bytes());
    hdr[dd + 100..dd + 104].copy_from_slice(&32u32.to_le_bytes());

    // Section Headers (2 * 40B at opt + 240)
    let sh = opt + 240;
    // .text
    hdr[sh..sh + 8].copy_from_slice(b".text\0\0\0");
    hdr[sh + 8..sh + 12].copy_from_slice(&text_virt_size.to_le_bytes());
    hdr[sh + 12..sh + 16].copy_from_slice(&TEXT_RVA.to_le_bytes());
    hdr[sh + 16..sh + 20].copy_from_slice(&(text_raw_size as u32).to_le_bytes());
    hdr[sh + 20..sh + 24].copy_from_slice(&text_raw_ptr.to_le_bytes());
    hdr[sh + 36..sh + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE | EXECUTE | READ

    // .idata
    let sh2 = sh + 40;
    hdr[sh2..sh2 + 8].copy_from_slice(b".idata\0\0");
    hdr[sh2 + 8..sh2 + 12].copy_from_slice(&idata_virt_size.to_le_bytes());
    hdr[sh2 + 12..sh2 + 16].copy_from_slice(&IDATA_RVA.to_le_bytes());
    hdr[sh2 + 16..sh2 + 20].copy_from_slice(&(idata_raw_size as u32).to_le_bytes());
    hdr[sh2 + 20..sh2 + 24].copy_from_slice(&idata_raw_ptr.to_le_bytes());
    hdr[sh2 + 36..sh2 + 40].copy_from_slice(&0xC000_0040u32.to_le_bytes()); // INITIALIZED_DATA | READ | WRITE

    let mut pe = Vec::with_capacity(size_of_headers as usize + text.len() + idata.len());
    pe.extend_from_slice(&hdr);
    pe.extend_from_slice(&text);
    pe.extend_from_slice(&idata);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
    }
    fs::write(out_path, &pe).map_err(|e| format!("write '{}' failed: {e}", out_path.display()))?;
    Ok(pe.len())
}
