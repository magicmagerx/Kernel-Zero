#[cfg(windows)]
use std::collections::VecDeque;
#[cfg(windows)]
use std::ffi::c_void;
use std::fs::File;
use std::io::Write;
use std::path::Path;
#[cfg(windows)]
use std::ptr;
#[cfg(windows)]
use std::time::Duration;
use std::time::Instant;

use crate::host_rt::{HostCapabilities, NativeHostRt};
use crate::jit_x64::{K0JitFn, HostVTable};
use crate::vm::ARENA_MASK;

pub const FB_W: usize = 640;
pub const FB_H: usize = 360;
pub const HD_W: usize = 1280;
pub const HD_H: usize = 720;

pub fn default_palette() -> [u32; 64] {
    let mut pal = [0x001E293Bu32; 64];
    // Slots 0..15: v1.4 backward-compatible palette
    pal[0] = 0x000F172A;  // deep slate bg
    pal[1] = 0x001E293B;  // card surface
    pal[2] = 0x0038BDF8;  // sky cyan
    pal[3] = 0x0022C55E;  // emerald
    pal[4] = 0x00F59E0B;  // amber
    pal[5] = 0x00EF4444;  // rose red
    pal[6] = 0x00F8FAFC;  // crisp white
    pal[7] = 0x0094A3B8;  // muted slate
    pal[8] = 0x00A855F7;  // violet
    pal[9] = 0x0014B8A6;  // teal
    pal[10] = 0x00EC4899; // pink
    pal[11] = 0x00EAB308; // yellow
    pal[12] = 0x003B82F6; // blue
    pal[13] = 0x00334155; // slate border
    pal[14] = 0x00475569; // muted surface
    pal[15] = 0x00CBD5E1; // light slate
    // Slots 16..31: v2.2 curated modern design palette
    pal[16] = 0x000B1120; // deep slate bg
    pal[17] = 0x00131C31; // card surface
    pal[18] = 0x001E293B; // elevated surface
    pal[19] = 0x00334155; // subtle border
    pal[20] = 0x00070B14; // drop shadow
    pal[21] = 0x006366F1; // indigo primary
    pal[22] = 0x00818CF8; // indigo hover
    pal[23] = 0x004F46E5; // indigo active
    pal[24] = 0x0010B981; // emerald
    pal[25] = 0x00F59E0B; // amber
    pal[26] = 0x00F43F5E; // rose
    pal[27] = 0x0038BDF8; // sky
    pal[28] = 0x00F8FAFC; // crisp white text
    pal[29] = 0x0094A3B8; // muted slate text
    pal[30] = 0x000F172A; // header dark
    pal[31] = 0x00312E81; // header indigo accent
    pal
}

const FONT_5X7: [[u8; 7]; 10] = [
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // 0
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // 1
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // 2
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // 3
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // 4
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // 5
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // 6
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // 7
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // 8
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // 9
];

// Full 95-glyph printable ASCII (0x20..=0x7E) 5x7 bitmap font (5-bit rows, MSB=left)
const ASCII_FONT_5X7: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' ' (0x20)
    [0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00], // '!'
    [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x08, 0x14, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x04, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x04], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00], // '.'
    [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x04, 0x00, 0x00, 0x04, 0x00, 0x00], // ':'
    [0x00, 0x04, 0x00, 0x00, 0x04, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01], // '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x10, 0x0E], // 'c'
    [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x08, 0x1C, 0x08, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11], // 'm'
    [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // '{'
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // '|'
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // '}'
    [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00], // '~' (0x7E)
];

#[inline]
fn set_px(fb: &mut [u32], fb_w: usize, fb_h: usize, x: isize, y: isize, color: u32) {
    if x >= 0 && y >= 0 {
        let ux = x as usize;
        let uy = y as usize;
        if ux < fb_w && uy < fb_h {
            fb[uy * fb_w + ux] = color;
        }
    }
}

fn fill_rect(fb: &mut [u32], fb_w: usize, fb_h: usize, x: usize, y: usize, w: usize, h: usize, color: u32) {
    let x0 = x.min(fb_w);
    let y0 = y.min(fb_h);
    let x1 = x.saturating_add(w).min(fb_w);
    let y1 = y.saturating_add(h).min(fb_h);
    for py in y0..y1 {
        let row = &mut fb[py * fb_w..py * fb_w + fb_w];
        row[x0..x1].fill(color);
    }
}

fn inside_rrect(px: usize, py: usize, x: usize, y: usize, w: usize, h: usize, r: usize) -> bool {
    if px < x || py < y || px >= x + w || py >= y + h {
        return false;
    }
    if r == 0 {
        return true;
    }
    let rx = r.min(w / 2).min(h / 2);
    let dx = if px < x + rx {
        x + rx - px
    } else if px >= x + w - rx {
        px - (x + w - rx - 1)
    } else {
        0
    };
    let dy = if py < y + rx {
        y + rx - py
    } else if py >= y + h - rx {
        py - (y + h - rx - 1)
    } else {
        0
    };
    if dx == 0 || dy == 0 {
        true
    } else {
        dx * dx + dy * dy <= rx * rx
    }
}

fn fill_rrect(fb: &mut [u32], fb_w: usize, fb_h: usize, x: usize, y: usize, w: usize, h: usize, r: usize, color: u32) {
    let x0 = x.min(fb_w);
    let y0 = y.min(fb_h);
    let x1 = x.saturating_add(w).min(fb_w);
    let y1 = y.saturating_add(h).min(fb_h);
    if r == 0 {
        fill_rect(fb, fb_w, fb_h, x, y, w, h, color);
        return;
    }
    for py in y0..y1 {
        for px in x0..x1 {
            if inside_rrect(px, py, x, y, w, h, r) {
                fb[py * fb_w + px] = color;
            }
        }
    }
}

fn stroke_rrect(fb: &mut [u32], fb_w: usize, fb_h: usize, x: usize, y: usize, w: usize, h: usize, r: usize, color: u32) {
    if w == 0 || h == 0 {
        return;
    }
    let x0 = x.min(fb_w);
    let y0 = y.min(fb_h);
    let x1 = x.saturating_add(w).min(fb_w);
    let y1 = y.saturating_add(h).min(fb_h);
    for py in y0..y1 {
        for px in x0..x1 {
            if !inside_rrect(px, py, x, y, w, h, r) {
                continue;
            }
            let inner = px > x
                && py > y
                && px + 1 < x + w
                && py + 1 < y + h
                && inside_rrect(px, py, x + 1, y + 1, w.saturating_sub(2), h.saturating_sub(2), r.saturating_sub(1));
            if !inner {
                fb[py * fb_w + px] = color;
            }
        }
    }
}

fn fill_circle(fb: &mut [u32], fb_w: usize, fb_h: usize, cx: isize, cy: isize, r: isize, color: u32) {
    if r <= 0 {
        return;
    }
    let r2 = r * r;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                set_px(fb, fb_w, fb_h, cx + dx, cy + dy, color);
            }
        }
    }
}

fn draw_line(fb: &mut [u32], fb_w: usize, fb_h: usize, mut x0: isize, mut y0: isize, x1: isize, y1: isize, color: u32) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        set_px(fb, fb_w, fb_h, x0, y0, color);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

#[inline]
fn resolve_color(c: u64, palette: &[u32; 64]) -> u32 {
    if (c & 0x0100_0000) != 0 {
        (c & 0x00FF_FFFF) as u32 // Direct 0x00RRGGBB TrueColor
    } else {
        palette[(c as usize) & 63] // Legacy 64-slot palette
    }
}

fn fill_grad_h(fb: &mut [u32], fb_w: usize, fb_h: usize, x: usize, y: usize, w: usize, h: usize, c_left: u32, c_right: u32) {
    if w == 0 || h == 0 {
        return;
    }
    let x0 = x.min(fb_w);
    let y0 = y.min(fb_h);
    let x1 = x.saturating_add(w).min(fb_w);
    let y1 = y.saturating_add(h).min(fb_h);
    let r0 = ((c_left >> 16) & 0xFF) as i32;
    let g0 = ((c_left >> 8) & 0xFF) as i32;
    let b0 = (c_left & 0xFF) as i32;
    let r1 = ((c_right >> 16) & 0xFF) as i32;
    let g1 = ((c_right >> 8) & 0xFF) as i32;
    let b1 = (c_right & 0xFF) as i32;
    let denom = (w.saturating_sub(1)).max(1) as i32;
    for px in x0..x1 {
        let t = (px - x) as i32;
        let r = (r0 + (r1 - r0) * t / denom) as u32;
        let g = (g0 + (g1 - g0) * t / denom) as u32;
        let b = (b0 + (b1 - b0) * t / denom) as u32;
        let col = (r << 16) | (g << 8) | b;
        for py in y0..y1 {
            fb[py * fb_w + px] = col;
        }
    }
}

fn fill_tri(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    x0: isize,
    y0: isize,
    x1: isize,
    y1: isize,
    x2: isize,
    y2: isize,
    color: u32,
) {
    if fb_w == 0 || fb_h == 0 {
        return;
    }
    let min_x = x0.min(x1).min(x2).max(0);
    let max_x = x0.max(x1).max(x2).min(fb_w as isize - 1);
    let min_y = y0.min(y1).min(y2).max(0);
    let max_y = y0.max(y1).max(y2).min(fb_h as isize - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }
    let (ax, ay) = (x0 as i64, y0 as i64);
    let (bx, by) = (x1 as i64, y1 as i64);
    let (cx, cy) = (x2 as i64, y2 as i64);
    for py in min_y..=max_y {
        let py64 = py as i64;
        let row_off = (py as usize) * fb_w;
        for px in min_x..=max_x {
            let px64 = px as i64;
            let e0 = (px64 - bx) * (cy - by) - (py64 - by) * (cx - bx);
            let e1 = (px64 - cx) * (ay - cy) - (py64 - cy) * (ax - cx);
            let e2 = (px64 - ax) * (by - ay) - (py64 - ay) * (bx - ax);
            if (e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0) {
                fb[row_off + (px as usize)] = color;
            }
        }
    }
}

fn fill_grad_v(fb: &mut [u32], fb_w: usize, fb_h: usize, x: usize, y: usize, w: usize, h: usize, c_top: u32, c_bot: u32) {
    if w == 0 || h == 0 {
        return;
    }
    let x0 = x.min(fb_w);
    let y0 = y.min(fb_h);
    let x1 = x.saturating_add(w).min(fb_w);
    let y1 = y.saturating_add(h).min(fb_h);
    let r0 = ((c_top >> 16) & 0xFF) as i32;
    let g0 = ((c_top >> 8) & 0xFF) as i32;
    let b0 = (c_top & 0xFF) as i32;
    let r1 = ((c_bot >> 16) & 0xFF) as i32;
    let g1 = ((c_bot >> 8) & 0xFF) as i32;
    let b1 = (c_bot & 0xFF) as i32;
    let denom = (h.saturating_sub(1)).max(1) as i32;
    for py in y0..y1 {
        let t = (py - y) as i32;
        let r = (r0 + (r1 - r0) * t / denom) as u32;
        let g = (g0 + (g1 - g0) * t / denom) as u32;
        let b = (b0 + (b1 - b0) * t / denom) as u32;
        let col = (r << 16) | (g << 8) | b;
        fb[py * fb_w + x0..py * fb_w + x1].fill(col);
    }
}

fn draw_digit_2x(fb: &mut [u32], fb_w: usize, fb_h: usize, x: usize, y: usize, d: usize, color: u32) {
    let glyph = &FONT_5X7[d % 10];
    for (row_idx, &bits) in glyph.iter().enumerate() {
        for col_idx in 0..5 {
            if (bits & (1 << (4 - col_idx))) != 0 {
                fill_rect(fb, fb_w, fb_h, x + col_idx * 2, y + row_idx * 2, 2, 2, color);
            }
        }
    }
}

fn draw_ascii_char(fb: &mut [u32], fb_w: usize, fb_h: usize, x: usize, y: usize, ch: u8, scale: usize, color: u32) {
    if !(0x20..=0x7E).contains(&ch) {
        return;
    }
    let glyph = &ASCII_FONT_5X7[(ch - 0x20) as usize];
    for (row_idx, &bits) in glyph.iter().enumerate() {
        for col_idx in 0..5 {
            if (bits & (1 << (4 - col_idx))) != 0 {
                fill_rect(
                    fb,
                    fb_w,
                    fb_h,
                    x + col_idx * scale,
                    y + row_idx * scale,
                    scale,
                    scale,
                    color,
                );
            }
        }
    }
}

pub fn render_draw_cmd(
    fb: &mut [u32],
    fb_w: usize,
    fb_h: usize,
    palette: &mut [u32; 64],
    arena: &[u64],
    cmd: u64,
) {
    let op = (cmd >> 60) & 15;
    match op {
        0 => {
            let color = resolve_color((cmd >> 52) & 15, palette);
            fb.fill(color);
        }
        1 => {
            let color = resolve_color((cmd >> 52) & 15, palette);
            let x = (cmd & 0xFFFF) as usize;
            let y = ((cmd >> 16) & 0xFFF) as usize;
            let w = ((cmd >> 28) & 0xFFF) as usize;
            let h = ((cmd >> 40) & 0xFFF) as usize;
            fill_rect(fb, fb_w, fb_h, x, y, w, h, color);
        }
        2 => {
            let color = resolve_color((cmd >> 52) & 15, palette);
            let x = (cmd & 0xFFFF) as usize;
            let y = ((cmd >> 16) & 0xFFF) as usize;
            let w = ((cmd >> 28) & 0xFFF) as usize;
            let pct = (((cmd >> 40) & 0xFFF) as usize).min(100);
            fill_rect(fb, fb_w, fb_h, x, y, w, 18, resolve_color(13, palette));
            let fill_w = (w * pct) / 100;
            fill_rect(fb, fb_w, fb_h, x, y, fill_w, 18, color);
        }
        3 => {
            let color = resolve_color((cmd >> 52) & 15, palette);
            let mut val = (cmd & 0x0FFF_FFFF) as u32;
            let y = ((cmd >> 28) & 0xFFF) as usize;
            let x = ((cmd >> 40) & 0xFFF) as usize;
            let mut digits = [0usize; 10];
            let mut len = 0usize;
            if val == 0 {
                digits[0] = 0;
                len = 1;
            } else {
                while val > 0 && len < 10 {
                    digits[len] = (val % 10) as usize;
                    val /= 10;
                    len += 1;
                }
            }
            for i in 0..len {
                let d = digits[len - 1 - i];
                draw_digit_2x(fb, fb_w, fb_h, x + i * 12, y, d, color);
            }
        }
        4 => {
            // SET_PAL: [op=4:4 | idx:6 | rgb24:24 | pad:30]
            let idx = ((cmd >> 54) & 63) as usize;
            let rgb24 = ((cmd >> 30) & 0xFF_FFFF) as u32;
            palette[idx] = rgb24;
        }
        5 => {
            // RRECT: [op=5:4 | c:6 | r:6 | h:12 | w:12 | y:12 | x:12]
            let c = (cmd >> 54) & 63;
            let r = ((cmd >> 48) & 63) as usize;
            let h = ((cmd >> 36) & 4095) as usize;
            let w = ((cmd >> 24) & 4095) as usize;
            let y = ((cmd >> 12) & 4095) as usize;
            let x = (cmd & 4095) as usize;
            fill_rrect(fb, fb_w, fb_h, x, y, w, h, r, resolve_color(c, palette));
        }
        6 => {
            // BORDER: [op=6:4 | c:6 | r:6 | h:12 | w:12 | y:12 | x:12]
            let c = (cmd >> 54) & 63;
            let r = ((cmd >> 48) & 63) as usize;
            let h = ((cmd >> 36) & 4095) as usize;
            let w = ((cmd >> 24) & 4095) as usize;
            let y = ((cmd >> 12) & 4095) as usize;
            let x = (cmd & 4095) as usize;
            stroke_rrect(fb, fb_w, fb_h, x, y, w, h, r, resolve_color(c, palette));
        }
        7 => {
            // CIRCLE: [op=7:4 | c:6 | pad:18 | r:12 | cy:12 | cx:12]
            let c = (cmd >> 54) & 63;
            let r = ((cmd >> 24) & 4095) as isize;
            let cy = ((cmd >> 12) & 4095) as isize;
            let cx = (cmd & 4095) as isize;
            fill_circle(fb, fb_w, fb_h, cx, cy, r, resolve_color(c, palette));
        }
        8 => {
            // LINE: [op=8:4 | c:6 | pad:6 | y1:12 | x1:12 | y0:12 | x0:12]
            let c = (cmd >> 54) & 63;
            let y1 = ((cmd >> 36) & 4095) as isize;
            let x1 = ((cmd >> 24) & 4095) as isize;
            let y0 = ((cmd >> 12) & 4095) as isize;
            let x0 = (cmd & 4095) as isize;
            draw_line(fb, fb_w, fb_h, x0, y0, x1, y1, resolve_color(c, palette));
        }
        9 => {
            // GRAD_V: [op=9:4 | c_top:6 | c_bot:6 | h:12 | w:12 | y:12 | x:12]
            let c_top = (cmd >> 54) & 63;
            let c_bot = (cmd >> 48) & 63;
            let h = ((cmd >> 36) & 4095) as usize;
            let w = ((cmd >> 24) & 4095) as usize;
            let y = ((cmd >> 12) & 4095) as usize;
            let x = (cmd & 4095) as usize;
            fill_grad_v(fb, fb_w, fb_h, x, y, w, h, resolve_color(c_top, palette), resolve_color(c_bot, palette));
        }
        10 => {
            // TEXT_ARENA: [op=10:4 | c:6 | scale:2 | len:6 | arena_idx:22 | y:12 | x:12]
            let c = (cmd >> 54) & 63;
            let scale = (((cmd >> 52) & 3) + 1) as usize;
            let len = ((cmd >> 46) & 63) as usize;
            let arena_idx = ((cmd >> 24) & 0x3F_FFFF) as usize;
            let y = ((cmd >> 12) & 4095) as usize;
            let x = (cmd & 4095) as usize;
            let adv = 6 * scale;
            let col = resolve_color(c, palette);
            for i in 0..len {
                let w = arena[(arena_idx + (i >> 3)) & ARENA_MASK];
                let ch = ((w >> ((i & 7) * 8)) & 0xFF) as u8;
                if ch == 0 {
                    break;
                }
                draw_ascii_char(fb, fb_w, fb_h, x + i * adv, y, ch, scale, col);
            }
        }
        11 => {
            // TRI: arena[ptr..ptr+7] = [x0, y0, x1, y1, x2, y2, color]
            let ptr = (cmd as usize) & ARENA_MASK;
            let x0 = arena[ptr & ARENA_MASK] as i64 as isize;
            let y0 = arena[(ptr + 1) & ARENA_MASK] as i64 as isize;
            let x1 = arena[(ptr + 2) & ARENA_MASK] as i64 as isize;
            let y1 = arena[(ptr + 3) & ARENA_MASK] as i64 as isize;
            let x2 = arena[(ptr + 4) & ARENA_MASK] as i64 as isize;
            let y2 = arena[(ptr + 5) & ARENA_MASK] as i64 as isize;
            let col = resolve_color(arena[(ptr + 6) & ARENA_MASK], palette);
            fill_tri(fb, fb_w, fb_h, x0, y0, x1, y1, x2, y2, col);
        }
        12 => {
            // GRAD_H: arena[ptr..ptr+6] = [x, y, w, h, c0, c1]
            let ptr = (cmd as usize) & ARENA_MASK;
            let x = arena[ptr & ARENA_MASK] as usize;
            let y = arena[(ptr + 1) & ARENA_MASK] as usize;
            let w = arena[(ptr + 2) & ARENA_MASK] as usize;
            let h = arena[(ptr + 3) & ARENA_MASK] as usize;
            let c0 = resolve_color(arena[(ptr + 4) & ARENA_MASK], palette);
            let c1 = resolve_color(arena[(ptr + 5) & ARENA_MASK], palette);
            fill_grad_h(fb, fb_w, fb_h, x, y, w, h, c0, c1);
        }
        13 => {
            // ARENA_DRAW: TrueColor arena-dispatched draw command; arena[ptr] = sub_op
            let ptr = (cmd as usize) & ARENA_MASK;
            let sub_op = arena[ptr & ARENA_MASK];
            match sub_op {
                0 => {
                    let col = resolve_color(arena[(ptr + 1) & ARENA_MASK], palette);
                    fb.fill(col);
                }
                1 => {
                    let x = arena[(ptr + 1) & ARENA_MASK] as usize;
                    let y = arena[(ptr + 2) & ARENA_MASK] as usize;
                    let w = arena[(ptr + 3) & ARENA_MASK] as usize;
                    let h = arena[(ptr + 4) & ARENA_MASK] as usize;
                    let col = resolve_color(arena[(ptr + 5) & ARENA_MASK], palette);
                    fill_rect(fb, fb_w, fb_h, x, y, w, h, col);
                }
                5 => {
                    let x = arena[(ptr + 1) & ARENA_MASK] as usize;
                    let y = arena[(ptr + 2) & ARENA_MASK] as usize;
                    let w = arena[(ptr + 3) & ARENA_MASK] as usize;
                    let h = arena[(ptr + 4) & ARENA_MASK] as usize;
                    let r = arena[(ptr + 5) & ARENA_MASK] as usize;
                    let col = resolve_color(arena[(ptr + 6) & ARENA_MASK], palette);
                    fill_rrect(fb, fb_w, fb_h, x, y, w, h, r, col);
                }
                6 => {
                    let x = arena[(ptr + 1) & ARENA_MASK] as usize;
                    let y = arena[(ptr + 2) & ARENA_MASK] as usize;
                    let w = arena[(ptr + 3) & ARENA_MASK] as usize;
                    let h = arena[(ptr + 4) & ARENA_MASK] as usize;
                    let r = arena[(ptr + 5) & ARENA_MASK] as usize;
                    let col = resolve_color(arena[(ptr + 6) & ARENA_MASK], palette);
                    stroke_rrect(fb, fb_w, fb_h, x, y, w, h, r, col);
                }
                7 => {
                    let cx = arena[(ptr + 1) & ARENA_MASK] as i64 as isize;
                    let cy = arena[(ptr + 2) & ARENA_MASK] as i64 as isize;
                    let r = arena[(ptr + 3) & ARENA_MASK] as i64 as isize;
                    let col = resolve_color(arena[(ptr + 4) & ARENA_MASK], palette);
                    fill_circle(fb, fb_w, fb_h, cx, cy, r, col);
                }
                8 => {
                    let x0 = arena[(ptr + 1) & ARENA_MASK] as i64 as isize;
                    let y0 = arena[(ptr + 2) & ARENA_MASK] as i64 as isize;
                    let x1 = arena[(ptr + 3) & ARENA_MASK] as i64 as isize;
                    let y1 = arena[(ptr + 4) & ARENA_MASK] as i64 as isize;
                    let col = resolve_color(arena[(ptr + 5) & ARENA_MASK], palette);
                    draw_line(fb, fb_w, fb_h, x0, y0, x1, y1, col);
                }
                9 => {
                    let x = arena[(ptr + 1) & ARENA_MASK] as usize;
                    let y = arena[(ptr + 2) & ARENA_MASK] as usize;
                    let w = arena[(ptr + 3) & ARENA_MASK] as usize;
                    let h = arena[(ptr + 4) & ARENA_MASK] as usize;
                    let c_top = resolve_color(arena[(ptr + 5) & ARENA_MASK], palette);
                    let c_bot = resolve_color(arena[(ptr + 6) & ARENA_MASK], palette);
                    fill_grad_v(fb, fb_w, fb_h, x, y, w, h, c_top, c_bot);
                }
                10 => {
                    let x = arena[(ptr + 1) & ARENA_MASK] as usize;
                    let y = arena[(ptr + 2) & ARENA_MASK] as usize;
                    let arena_idx = arena[(ptr + 3) & ARENA_MASK] as usize;
                    let len = arena[(ptr + 4) & ARENA_MASK] as usize;
                    let scale = (arena[(ptr + 5) & ARENA_MASK] as usize).clamp(1, 4);
                    let col = resolve_color(arena[(ptr + 6) & ARENA_MASK], palette);
                    let adv = 6 * scale;
                    for i in 0..len {
                        let w = arena[(arena_idx + (i >> 3)) & ARENA_MASK];
                        let ch = ((w >> ((i & 7) * 8)) & 0xFF) as u8;
                        if ch == 0 {
                            break;
                        }
                        draw_ascii_char(fb, fb_w, fb_h, x + i * adv, y, ch, scale, col);
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
}

pub fn write_ppm(path: &Path, fb: &[u32], fb_w: usize, fb_h: usize) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
    writeln!(f, "P6\n{fb_w} {fb_h}\n255").map_err(|e| format!("ppm header error: {e}"))?;
    let mut rgb = Vec::with_capacity(fb_w * fb_h * 3);
    for &px in fb.iter() {
        rgb.push(((px >> 16) & 0xFF) as u8);
        rgb.push(((px >> 8) & 0xFF) as u8);
        rgb.push((px & 0xFF) as u8);
    }
    f.write_all(&rgb).map_err(|e| format!("ppm write error: {e}"))
}

#[repr(C)]
struct UiRtCtx<'a> {
    fb: &'a mut [u32],
    fb_w: usize,
    fb_h: usize,
    palette: &'a mut [u32; 64],
    arena: &'a [u64],
    host_rt: &'a mut NativeHostRt,
    input_word: u64,
    cmds: u64,
}

macro_rules! jit_callback {
    ($name:ident($($arg:ident: $arg_ty:ty),*) -> $ret:ty $body:block) => {
        #[cfg(target_arch = "x86_64")]
        extern "win64" fn $name($($arg: $arg_ty),*) -> $ret $body
        #[cfg(not(target_arch = "x86_64"))]
        extern "C" fn $name($($arg: $arg_ty),*) -> $ret $body
    };
}

jit_callback!(ui_emit(ctx: *mut u64, ch: u64, payload: u64) -> u64 {
    unsafe {
        let uctx = &mut *(ctx as *mut UiRtCtx);
        if ch == 20 {
            uctx.cmds += 1;
            render_draw_cmd(uctx.fb, uctx.fb_w, uctx.fb_h, uctx.palette, uctx.arena, payload);
        } else if ch == 10 {
            uctx.host_rt.last_rpc_resp = uctx.host_rt.handle_rpc(payload);
        }
    }
    payload
});

jit_callback!(ui_recv(ctx: *mut u64, ch: u64) -> u64 {
    unsafe {
        let uctx = &*(ctx as *const UiRtCtx);
        if ch == 21 {
            uctx.input_word
        } else if ch == 11 {
            uctx.host_rt.last_rpc_resp
        } else {
            0
        }
    }
});

#[inline]
pub fn pack_input_word(btn: u64, key: u64, my: u64, mx: u64, tick: u64) -> u64 {
    ((btn & 15) << 60)
        | ((key & 255) << 52)
        | ((my & 4095) << 40)
        | ((mx & 4095) << 28)
        | (tick & 0x0FFF_FFFF)
}

pub fn run_ui_headless(
    f: K0JitFn,
    init_mem: &[(usize, u64)],
    frames: u64,
    click_at: Option<(u64, u64)>,
    ppm_out: Option<&Path>,
    hd: bool,
    caps: HostCapabilities,
    type_text: Option<&str>,
) -> Result<(), String> {
    let (fb_w, fb_h) = if hd { (HD_W, HD_H) } else { (FB_W, FB_H) };
    let mut mem = [0u64; 256];
    let mut arena = vec![0u64; crate::vm::ARENA_LEN];
    for &(slot, val) in init_mem {
        mem[slot & 255] = val;
    }
    let mut palette = default_palette();
    let mut fb = vec![palette[0]; fb_w * fb_h];
    let mut total_cmds = 0u64;
    let mut host_rt = NativeHostRt::new_with_caps(0, caps);
    host_rt.arena_ptr = arena.as_mut_ptr();
    host_rt.mem_ptr = mem.as_mut_ptr();

    let typed_bytes: Vec<u8> = type_text.map(|s| s.as_bytes().to_vec()).unwrap_or_default();
    let type_start = 15u64;
    let click_frame = if !typed_bytes.is_empty() {
        (type_start + typed_bytes.len() as u64 + 2).min(frames.saturating_sub(1))
    } else if frames > 10 {
        10
    } else {
        0
    };
    let t0 = Instant::now();
    for tick in 0..frames {
        let (btn, mx, my) = match click_at {
            Some((cx, cy)) if tick == click_frame => (0b0101u64, cx, cy), // left_down | left_click_edge
            Some((cx, cy)) => (0, cx, cy),
            None => (0, 0, 0),
        };
        let key = if tick >= type_start {
            let idx = (tick - type_start) as usize;
            typed_bytes.get(idx).copied().unwrap_or(0) as u64
        } else {
            0
        };
        let arena_ptr = arena.as_mut_ptr();
        let mut uctx = UiRtCtx {
            fb: &mut fb,
            fb_w,
            fb_h,
            palette: &mut palette,
            arena: &arena,
            host_rt: &mut host_rt,
            input_word: pack_input_word(btn, key, my, mx, tick),
            cmds: 0,
        };
        let mut vt = HostVTable {
            ctx: (&mut uctx as *mut UiRtCtx) as *mut u64,
            mem: mem.as_mut_ptr(),
            emit_fn: ui_emit,
            recv_fn: ui_recv,
            arena: arena_ptr,
        };
        unsafe {
            f(0, &mut vt as *mut HostVTable);
        }
        total_cmds += uctx.cmds;
    }
    let elapsed_us = t0.elapsed().as_nanos() as f64 / 1000.0;
    let avg_frame_us = elapsed_us / (frames.max(1) as f64);

    if let Some(p) = ppm_out {
        write_ppm(p, &fb, fb_w, fb_h)?;
    }

    let bg = fb[0];
    let non_bg_pixels = fb.iter().filter(|&&px| px != bg).count();
    println!(
        "UI_HEADLESS frames={frames} size={fb_w}x{fb_h} cmds={total_cmds} avg_frame_us={avg_frame_us:.2} non_bg_pixels={non_bg_pixels} mem0={}",
        mem[0]
    );
    Ok(())
}

#[cfg(windows)]
#[repr(C)]
struct WndClassW {
    style: u32,
    lpfn_wnd_proc: unsafe extern "system" fn(isize, u32, usize, isize) -> isize,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: *mut c_void,
    h_icon: *mut c_void,
    h_cursor: *mut c_void,
    hbr_background: *mut c_void,
    lpsz_menu_name: *const u16,
    lpsz_class_name: *const u16,
}

#[cfg(windows)]
#[repr(C)]
struct Point {
    x: i32,
    y: i32,
}

#[cfg(windows)]
#[repr(C)]
struct Msg {
    hwnd: isize,
    message: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt: Point,
}

#[cfg(windows)]
#[repr(C)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[cfg(windows)]
#[repr(C)]
struct BitmapInfoHeader {
    bi_size: u32,
    bi_width: i32,
    bi_height: i32,
    bi_planes: u16,
    bi_bit_count: u16,
    bi_compression: u32,
    bi_size_image: u32,
    bi_x_pels_per_meter: i32,
    bi_y_pels_per_meter: i32,
    bi_clr_used: u32,
    bi_clr_important: u32,
}

#[cfg(windows)]
#[repr(C)]
struct BitmapInfo {
    bmi_header: BitmapInfoHeader,
    bmi_colors: [u32; 1],
}

#[cfg(windows)]
#[link(name = "user32")]
extern "system" {
    fn RegisterClassW(lp_wnd_class: *const WndClassW) -> u16;
    fn CreateWindowExW(
        dw_ex_style: u32,
        lp_class_name: *const u16,
        lp_window_name: *const u16,
        dw_style: u32,
        x: i32,
        y: i32,
        n_width: i32,
        n_height: i32,
        hwnd_parent: *mut c_void,
        h_menu: *mut c_void,
        h_instance: *mut c_void,
        lp_param: *mut c_void,
    ) -> *mut c_void;
    fn DefWindowProcW(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> isize;
    fn PeekMessageW(lp_msg: *mut Msg, hwnd: *mut c_void, min_f: u32, max_f: u32, remove: u32) -> i32;
    fn TranslateMessage(lp_msg: *const Msg) -> i32;
    fn DispatchMessageW(lp_msg: *const Msg) -> isize;
    fn PostQuitMessage(exit_code: i32);
    fn GetDC(hwnd: *mut c_void) -> *mut c_void;
    fn ReleaseDC(hwnd: *mut c_void, hdc: *mut c_void) -> i32;
    fn LoadCursorW(h_instance: *mut c_void, lp_cursor_name: *const u16) -> *mut c_void;
    fn AdjustWindowRect(lp_rect: *mut Rect, dw_style: u32, b_menu: i32) -> i32;
    fn SetWindowLongPtrW(hwnd: *mut c_void, n_index: i32, dw_new_long: isize) -> isize;
    fn GetWindowLongPtrW(hwnd: isize, n_index: i32) -> isize;
    fn SetProcessDPIAware() -> i32;
    fn GetClientRect(hwnd: isize, lp_rect: *mut Rect) -> i32;
    fn InvalidateRect(hwnd: isize, lp_rect: *const Rect, b_erase: i32) -> i32;
    fn GetSystemMetrics(n_index: i32) -> i32;
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
}

#[cfg(windows)]
#[link(name = "gdi32")]
extern "system" {
    fn SetStretchBltMode(hdc: *mut c_void, mode: i32) -> i32;
    fn StretchDIBits(
        hdc: *mut c_void,
        x_dest: i32,
        y_dest: i32,
        dest_w: i32,
        dest_h: i32,
        x_src: i32,
        y_src: i32,
        src_w: i32,
        src_h: i32,
        lp_bits: *const c_void,
        lpbmi: *const BitmapInfo,
        i_usage: u32,
        rop: u32,
    ) -> i32;
}

#[cfg(windows)]
struct WinInputState {
    mx: u64,
    my: u64,
    btn: u64,
    char_queue: VecDeque<u8>,
    quit: bool,
    fb_w: usize,
    fb_h: usize,
}

#[cfg(windows)]
#[inline]
unsafe fn map_mouse_to_fb(hwnd: isize, lparam: isize, fb_w: usize, fb_h: usize) -> (u64, u64) {
    let raw_x = (lparam as i16) as i32;
    let raw_y = ((lparam >> 16) as i16) as i32;
    let mut rc = Rect {
        left: 0,
        top: 0,
        right: fb_w as i32,
        bottom: fb_h as i32,
    };
    GetClientRect(hwnd, &mut rc);
    let client_w = (rc.right - rc.left).max(1);
    let client_h = (rc.bottom - rc.top).max(1);
    let cx = raw_x.clamp(0, client_w - 1) as i64;
    let cy = raw_y.clamp(0, client_h - 1) as i64;
    let fx = (cx * (fb_w as i64) / (client_w as i64)) as u64;
    let fy = (cy * (fb_h as i64) / (client_h as i64)) as u64;
    (fx, fy)
}

#[cfg(windows)]
unsafe extern "system" fn wnd_proc(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> isize {
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_CLOSE: u32 = 0x0010;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_RBUTTONDOWN: u32 = 0x0204;
    const WM_RBUTTONUP: u32 = 0x0205;
    const GWLP_USERDATA: i32 = -21;

    if msg == WM_ERASEBKGND {
        return 1;
    }
    if msg == WM_SIZE {
        unsafe {
            InvalidateRect(hwnd, ptr::null(), 0);
        }
        return 0;
    }

    unsafe {
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut WinInputState;
        if !ptr.is_null() {
            let st = &mut *ptr;
            match msg {
                WM_MOUSEMOVE => {
                    let (fx, fy) = map_mouse_to_fb(hwnd, lparam, st.fb_w, st.fb_h);
                    st.mx = fx;
                    st.my = fy;
                    return 0;
                }
                WM_LBUTTONDOWN => {
                    let (fx, fy) = map_mouse_to_fb(hwnd, lparam, st.fb_w, st.fb_h);
                    st.mx = fx;
                    st.my = fy;
                    st.btn |= 1;
                    return 0;
                }
                WM_LBUTTONUP => {
                    let (fx, fy) = map_mouse_to_fb(hwnd, lparam, st.fb_w, st.fb_h);
                    st.mx = fx;
                    st.my = fy;
                    st.btn &= !1;
                    return 0;
                }
                WM_RBUTTONDOWN => {
                    let (fx, fy) = map_mouse_to_fb(hwnd, lparam, st.fb_w, st.fb_h);
                    st.mx = fx;
                    st.my = fy;
                    st.btn |= 2;
                    return 0;
                }
                WM_RBUTTONUP => {
                    let (fx, fy) = map_mouse_to_fb(hwnd, lparam, st.fb_w, st.fb_h);
                    st.mx = fx;
                    st.my = fy;
                    st.btn &= !2;
                    return 0;
                }
                WM_KEYDOWN => {
                    if wparam == 0x1B {
                        st.quit = true;
                        PostQuitMessage(0);
                    }
                    return 0;
                }
                WM_CHAR => {
                    let ch = wparam & 0xFFFF;
                    if (0x20..=0x7E).contains(&ch) || ch == 0x08 || ch == 0x0D {
                        if st.char_queue.len() < 64 {
                            st.char_queue.push_back(ch as u8);
                        }
                    }
                    return 0;
                }
                WM_CLOSE | WM_DESTROY => {
                    st.quit = true;
                    PostQuitMessage(0);
                    return 0;
                }
                _ => {}
            }
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }
}

#[cfg(windows)]
pub fn run_ui_window(
    f: K0JitFn,
    init_mem: &[(usize, u64)],
    title: &str,
    hd: bool,
    caps: HostCapabilities,
) -> Result<(), String> {
    let (fb_w, fb_h) = if hd { (HD_W, HD_H) } else { (FB_W, FB_H) };
    let class_name: Vec<u16> = "K0UIClass\0".encode_utf16().collect();
    let win_title: Vec<u16> = format!("{title}\0").encode_utf16().collect();

    unsafe {
        SetProcessDPIAware();
        let hinst = GetModuleHandleW(ptr::null());
        let wc = WndClassW {
            style: 0x0003,
            lpfn_wnd_proc: wnd_proc,
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: hinst,
            h_icon: ptr::null_mut(),
            h_cursor: LoadCursorW(ptr::null_mut(), 32512 as *const u16),
            hbr_background: ptr::null_mut(),
            lpsz_menu_name: ptr::null(),
            lpsz_class_name: class_name.as_ptr(),
        };
        RegisterClassW(&wc);

        let style: u32 = 0x10CF_0000;
        let mut rect = Rect {
            left: 0,
            top: 0,
            right: fb_w as i32,
            bottom: fb_h as i32,
        };
        AdjustWindowRect(&mut rect, style, 0);
        let scr_w = GetSystemMetrics(0).max(640);
        let scr_h = GetSystemMetrics(1).max(360);
        let win_w = (rect.right - rect.left).min(scr_w - 32);
        let win_h = (rect.bottom - rect.top).min(scr_h - 64);
        let hwnd = CreateWindowExW(
            0,
            class_name.as_ptr(),
            win_title.as_ptr(),
            style,
            24,
            24,
            win_w,
            win_h,
            ptr::null_mut(),
            ptr::null_mut(),
            hinst,
            ptr::null_mut(),
        );
        if hwnd.is_null() {
            return Err("CreateWindowExW failed".to_string());
        }

        let mut st = WinInputState {
            mx: 0,
            my: 0,
            btn: 0,
            char_queue: VecDeque::new(),
            quit: false,
            fb_w,
            fb_h,
        };
        SetWindowLongPtrW(hwnd, -21, (&mut st as *mut WinInputState) as isize);

        let hdc = GetDC(hwnd);
        let bmi = BitmapInfo {
            bmi_header: BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: fb_w as i32,
                bi_height: -(fb_h as i32),
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: 0,
                bi_size_image: 0,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            },
            bmi_colors: [0],
        };

        let mut mem = [0u64; 256];
        let mut arena = vec![0u64; crate::vm::ARENA_LEN];
        for &(slot, val) in init_mem {
            mem[slot & 255] = val;
        }
        let mut palette = default_palette();
        let mut fb = vec![palette[0]; fb_w * fb_h];
        let mut host_rt = NativeHostRt::new_with_caps(0, caps);
        host_rt.arena_ptr = arena.as_mut_ptr();
        host_rt.mem_ptr = mem.as_mut_ptr();
        let mut msg = std::mem::zeroed::<Msg>();
        let mut tick = 0u64;
        let mut prev_left_down = false;

        while !st.quit {
            let frame_t0 = Instant::now();
            while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, 1) != 0 {
                if msg.message == 0x0012 {
                    st.quit = true;
                    break;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if st.quit {
                break;
            }

            let left_down = (st.btn & 1) != 0;
            let left_edge = left_down && !prev_left_down;
            prev_left_down = left_down;
            let btn_word = (st.btn & 3) | if left_edge { 4 } else { 0 };
            let key_byte = st.char_queue.pop_front().unwrap_or(0) as u64;

            let arena_ptr = arena.as_mut_ptr();
            let mut uctx = UiRtCtx {
                fb: &mut fb,
                fb_w,
                fb_h,
                palette: &mut palette,
                arena: &arena,
                host_rt: &mut host_rt,
                input_word: pack_input_word(btn_word, key_byte, st.my, st.mx, tick),
                cmds: 0,
            };
            let mut vt = HostVTable {
                ctx: (&mut uctx as *mut UiRtCtx) as *mut u64,
                mem: mem.as_mut_ptr(),
                emit_fn: ui_emit,
                recv_fn: ui_recv,
                arena: arena_ptr,
            };
            f(0, &mut vt as *mut HostVTable);

            let mut rc = Rect {
                left: 0,
                top: 0,
                right: fb_w as i32,
                bottom: fb_h as i32,
            };
            GetClientRect(hwnd as isize, &mut rc);
            let client_w = (rc.right - rc.left).max(1);
            let client_h = (rc.bottom - rc.top).max(1);
            SetStretchBltMode(hdc, 3); // COLORONCOLOR
            StretchDIBits(
                hdc,
                0,
                0,
                client_w,
                client_h,
                0,
                0,
                fb_w as i32,
                fb_h as i32,
                fb.as_ptr() as *const c_void,
                &bmi,
                0,
                0x00CC_0020,
            );

            tick += 1;
            let elapsed = frame_t0.elapsed();
            let target = Duration::from_micros(16_667);
            if elapsed < target {
                std::thread::sleep(target - elapsed);
            }
        }
        ReleaseDC(hwnd, hdc);
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn run_ui_window(
    _f: K0JitFn,
    _init_mem: &[(usize, u64)],
    _title: &str,
    _hd: bool,
    _caps: HostCapabilities,
) -> Result<(), String> {
    Err("run_ui_window requires Windows".to_string())
}
