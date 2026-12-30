//! Relocatable ELF64 AArch64 (`.o`) emitter for Android `arm64-v8a` / Linux `aarch64`.
//!
//! Exports an AAPCS64 C-ABI entry point (default `kern0_step`):
//! ```c
//! void kern0_step(void *state, const void *weights, const float *in, float *out);
//! ```
//! Zero external dependencies, zero relocations, and includes `.note.GNU-stack`
//! for clean non-executable stack linking in Android NDK LLD / CMake.

use crate::ast::Expr;
use crate::jit_arm64::compile_to_arm64_words;

const ET_REL: u16 = 1;
const EM_AARCH64: u16 = 183;
const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

/// Builds the AAPCS64 C-ABI wrapper prologue/epilogue around a compiled ARM64 Kern0 kernel.
///
/// Entry registers:
/// - `x0`: `void *state` (8 MB FP32 arena buffer)
/// - `x1`: `const void *weights` (external read-only FP32 weights buffer)
/// - `x2`: `const float *in` (input FP32 buffer)
/// - `x3`: `float *out` (output FP32 buffer)
///
/// Stack frame (2128 bytes total, 16-byte aligned):
/// - `[sp + 0..64]`: `DspHostVTable` (`ctx=0, mem=&sp[64], emit=0, recv=0, arena=x0, weights=x1, in=x2, out=x3`)
/// - `[sp + 64..2112]`: per-step 2 KB scratchpad `mem[256]`
/// - saved `(x29, x30)` below caller `sp`
pub fn build_c_abi_arm64_words(expr: &Expr) -> Result<Vec<u32>, String> {
    let kernel_words = compile_to_arm64_words(expr)?;
    let mut words = Vec::with_capacity(18 + kernel_words.len());

    // Prologue: save FP/LR, allocate 64 B DspHostVTable + 2048 B scratch mem[256] (2112 B = 0x840)
    words.push(0xA9BF_7BFD); // STP x29, x30, [sp, #-16]!
    words.push(0x9100_03FD); // MOV x29, sp
    words.push(0xD121_03FF); // SUB sp, sp, #2112

    // Populate DspHostVTable at [sp + 0..64]
    words.push(0xF900_03FF); // STR xzr, [sp, #0]   (ctx = null)
    words.push(0x9101_03E9); // ADD x9, sp, #64     (x9 = &mem[0])
    words.push(0xF900_07E9); // STR x9, [sp, #8]    (mem)
    words.push(0xF900_0BFF); // STR xzr, [sp, #16]  (emit_fn = null)
    words.push(0xF900_0FFF); // STR xzr, [sp, #24]  (recv_fn = null)
    words.push(0xF900_13E0); // STR x0, [sp, #32]   (arena = state)
    words.push(0xF900_17E1); // STR x1, [sp, #40]   (weights)
    words.push(0xF900_1BE2); // STR x2, [sp, #48]   (in_ptr)
    words.push(0xF900_1FE3); // STR x3, [sp, #56]   (out_ptr)

    // Call kernel(arg0 = 0, vtable = sp)
    words.push(0xD280_0000); // MOV x0, #0
    words.push(0x9100_03E1); // MOV x1, sp
    words.push(0x9400_0004); // BL +4 instructions (skips epilogue into kernel_words[0])

    // Epilogue
    words.push(0x9121_03FF); // ADD sp, sp, #2112
    words.push(0xA8C1_7BFD); // LDP x29, x30, [sp], #16
    words.push(0xD65F_03C0); // RET

    words.extend_from_slice(&kernel_words);
    Ok(words)
}

/// Emits a relocatable ELF64 AArch64 object file (`.o`) exporting `symbol_name`.
pub fn emit_arm64_elf64_obj(expr: &Expr, symbol_name: &str) -> Result<Vec<u8>, String> {
    if symbol_name.is_empty() || !symbol_name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(format!("invalid C symbol name '{symbol_name}'"));
    }

    let words = build_c_abi_arm64_words(expr)?;
    let mut text = Vec::with_capacity(words.len() * 4);
    for w in &words {
        text.extend_from_slice(&w.to_le_bytes());
    }

    // .strtab: "\0<symbol_name>\0"
    let mut strtab = Vec::new();
    strtab.push(0);
    let sym_name_off = strtab.len() as u32;
    strtab.extend_from_slice(symbol_name.as_bytes());
    strtab.push(0);

    // .shstrtab: "\0.text\0.symtab\0.strtab\0.shstrtab\0.note.GNU-stack\0"
    let mut shstrtab = Vec::new();
    shstrtab.push(0);
    let sh_text_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".text\0");
    let sh_symtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".symtab\0");
    let sh_strtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".strtab\0");
    let sh_shstrtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");
    let sh_gnustack_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".note.GNU-stack\0");

    // .symtab: 3 Elf64_Sym entries (24 bytes each)
    let mut symtab = Vec::with_capacity(3 * 24);
    // [0] STN_UNDEF
    symtab.extend_from_slice(&[0u8; 24]);
    // [1] LOCAL STT_SECTION for .text (shndx = 1)
    push_sym(&mut symtab, 0, 0x03, 0, 1, 0, 0);
    // [2] GLOBAL STT_FUNC for symbol_name (shndx = 1, value = 0, size = text.len())
    push_sym(&mut symtab, sym_name_off, 0x12, 0, 1, 0, text.len() as u64);

    // Layout:
    // [0..64)        Elf64_Ehdr
    // [64..text_end) .text (16-byte aligned)
    // symtab_off     .symtab (8-byte aligned)
    // strtab_off     .strtab
    // shstrtab_off   .shstrtab
    // shoff          6 * Elf64_Shdr (8-byte aligned)
    let text_off = 64usize;
    let symtab_off = align_up(text_off + text.len(), 8);
    let strtab_off = symtab_off + symtab.len();
    let shstrtab_off = strtab_off + strtab.len();
    let shoff = align_up(shstrtab_off + shstrtab.len(), 8);

    let mut out = Vec::with_capacity(shoff + 6 * 64);

    // Elf64_Ehdr (64 bytes)
    out.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // EI_MAG
        2,                      // ELFCLASS64
        1,                      // ELFDATA2LSB
        1,                      // EV_CURRENT
        0,                      // ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // padding
    ]);
    out.extend_from_slice(&ET_REL.to_le_bytes());     // e_type
    out.extend_from_slice(&EM_AARCH64.to_le_bytes()); // e_machine
    out.extend_from_slice(&1u32.to_le_bytes());       // e_version
    out.extend_from_slice(&0u64.to_le_bytes());       // e_entry
    out.extend_from_slice(&0u64.to_le_bytes());       // e_phoff
    out.extend_from_slice(&(shoff as u64).to_le_bytes()); // e_shoff
    out.extend_from_slice(&0u32.to_le_bytes());       // e_flags
    out.extend_from_slice(&64u16.to_le_bytes());      // e_ehsize
    out.extend_from_slice(&0u16.to_le_bytes());       // e_phentsize
    out.extend_from_slice(&0u16.to_le_bytes());       // e_phnum
    out.extend_from_slice(&64u16.to_le_bytes());      // e_shentsize
    out.extend_from_slice(&6u16.to_le_bytes());       // e_shnum
    out.extend_from_slice(&4u16.to_le_bytes());       // e_shstrndx
    debug_assert_eq!(out.len(), 64);

    // .text
    out.extend_from_slice(&text);
    pad_to(&mut out, symtab_off);
    // .symtab
    out.extend_from_slice(&symtab);
    // .strtab
    out.extend_from_slice(&strtab);
    // .shstrtab
    out.extend_from_slice(&shstrtab);
    pad_to(&mut out, shoff);

    // Section Headers (6 * 64 bytes)
    // [0] NULL
    push_shdr(&mut out, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1] .text
    push_shdr(
        &mut out,
        sh_text_name,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        0,
        text_off as u64,
        text.len() as u64,
        0,
        0,
        16,
        0,
    );
    // [2] .symtab (sh_link = 3 [.strtab], sh_info = 2 [first global symbol index])
    push_shdr(
        &mut out,
        sh_symtab_name,
        SHT_SYMTAB,
        0,
        0,
        symtab_off as u64,
        symtab.len() as u64,
        3,
        2,
        8,
        24,
    );
    // [3] .strtab
    push_shdr(
        &mut out,
        sh_strtab_name,
        SHT_STRTAB,
        0,
        0,
        strtab_off as u64,
        strtab.len() as u64,
        0,
        0,
        1,
        0,
    );
    // [4] .shstrtab
    push_shdr(
        &mut out,
        sh_shstrtab_name,
        SHT_STRTAB,
        0,
        0,
        shstrtab_off as u64,
        shstrtab.len() as u64,
        0,
        0,
        1,
        0,
    );
    // [5] .note.GNU-stack (non-executable stack marker)
    push_shdr(
        &mut out,
        sh_gnustack_name,
        SHT_PROGBITS,
        0,
        0,
        shoff as u64,
        0,
        0,
        0,
        1,
        0,
    );

    Ok(out)
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn pad_to(buf: &mut Vec<u8>, target: usize) {
    if buf.len() < target {
        buf.resize(target, 0);
    }
}

fn push_sym(
    buf: &mut Vec<u8>,
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    buf.extend_from_slice(&st_name.to_le_bytes());
    buf.push(st_info);
    buf.push(st_other);
    buf.extend_from_slice(&st_shndx.to_le_bytes());
    buf.extend_from_slice(&st_value.to_le_bytes());
    buf.extend_from_slice(&st_size.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn push_shdr(
    buf: &mut Vec<u8>,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    buf.extend_from_slice(&sh_name.to_le_bytes());
    buf.extend_from_slice(&sh_type.to_le_bytes());
    buf.extend_from_slice(&sh_flags.to_le_bytes());
    buf.extend_from_slice(&sh_addr.to_le_bytes());
    buf.extend_from_slice(&sh_offset.to_le_bytes());
    buf.extend_from_slice(&sh_size.to_le_bytes());
    buf.extend_from_slice(&sh_link.to_le_bytes());
    buf.extend_from_slice(&sh_info.to_le_bytes());
    buf.extend_from_slice(&sh_addralign.to_le_bytes());
    buf.extend_from_slice(&sh_entsize.to_le_bytes());
}
