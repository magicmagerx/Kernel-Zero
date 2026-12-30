use crate::ast::{Eff, Expr, Ty};
use crate::libpack::LibPack;
use crate::opt::shift_up;

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    lib: Option<&'a LibPack>,
}

fn mk_clamp(x: Expr, lo: Expr, hi: Expr) -> Expr {
    let lo1 = shift_up(1, 0, &lo);
    let hi1 = shift_up(1, 0, &hi);
    let max_part = Expr::App(
        Box::new(Expr::Lam(
            Ty::Nat,
            Eff::Pure,
            Box::new(Expr::Add(
                Box::new(lo1.clone()),
                Box::new(Expr::Sub(Box::new(Expr::Var(0)), Box::new(lo1))),
            )),
        )),
        Box::new(x),
    );
    Expr::App(
        Box::new(Expr::Lam(
            Ty::Nat,
            Eff::Pure,
            Box::new(Expr::Sub(
                Box::new(Expr::Var(0)),
                Box::new(Expr::Sub(Box::new(Expr::Var(0)), Box::new(hi1))),
            )),
        )),
        Box::new(max_part),
    )
}

fn mk_thresh_gate(x: Expr, thresh: Expr, hi_val: Expr, lo_val: Expr) -> Expr {
    Expr::Ifz(
        Box::new(Expr::Sub(Box::new(x), Box::new(thresh))),
        Box::new(lo_val),
        Box::new(hi_val),
    )
}

fn mk_accum(slot: Expr, delta: Expr) -> Expr {
    Expr::Store(
        Box::new(slot.clone()),
        Box::new(Expr::Add(Box::new(Expr::Load(Box::new(slot))), Box::new(delta))),
    )
}

fn mk_dot_loop(count: Expr, w_base: Expr, x_base: Expr) -> Expr {
    let c1 = shift_up(1, 0, &count);
    let w2 = shift_up(1, 0, &shift_up(1, 0, &w_base));
    let x2 = shift_up(1, 0, &shift_up(1, 0, &x_base));
    let idx_load = Expr::Load(Box::new(Expr::Lit(254)));
    let prod = Expr::Mul(
        Box::new(Expr::Load(Box::new(Expr::Add(
            Box::new(w2),
            Box::new(idx_load.clone()),
        )))),
        Box::new(Expr::Load(Box::new(Expr::Add(
            Box::new(x2),
            Box::new(idx_load.clone()),
        )))),
    );
    let inc_idx = Expr::Store(
        Box::new(Expr::Lit(254)),
        Box::new(Expr::Add(Box::new(idx_load), Box::new(Expr::Lit(1)))),
    );
    let step_body = Expr::App(
        Box::new(Expr::Lam(
            Ty::Nat,
            Eff::State,
            Box::new(Expr::App(
                Box::new(Expr::Lam(
                    Ty::Nat,
                    Eff::State,
                    Box::new(Expr::Add(Box::new(Expr::Var(2)), Box::new(Expr::Var(1)))),
                )),
                Box::new(inc_idx),
            )),
        )),
        Box::new(prod),
    );
    Expr::App(
        Box::new(Expr::Lam(
            Ty::Nat,
            Eff::State,
            Box::new(Expr::Loop(
                Box::new(c1),
                Box::new(Expr::Lit(0)),
                Box::new(step_body),
            )),
        )),
        Box::new(Expr::Store(Box::new(Expr::Lit(254)), Box::new(Expr::Lit(0)))),
    )
}

impl<'a> Parser<'a> {
    fn new(src: &'a str, lib: Option<&'a LibPack>) -> Self {
        Self { src, pos: 0, lib }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn next_char(&mut self) -> Result<char, String> {
        self.rest()
            .chars()
            .next()
            .map(|ch| {
                self.pos += ch.len_utf8();
                ch
            })
            .ok_or_else(|| "unexpected end of input".to_string())
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected integer at byte {}", self.pos));
        }
        self.src[start..self.pos]
            .parse::<u64>()
            .map_err(|e| format!("invalid u64: {e}"))
    }

    fn parse_hex_prefix(&mut self) -> Result<&'a str, String> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_hexdigit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected hex hash after '%' at byte {}", self.pos));
        }
        Ok(&self.src[start..self.pos])
    }

    fn parse_eff(&mut self) -> Result<Eff, String> {
        match self.next_char()? {
            '0' => Ok(Eff::Pure),
            '1' => Ok(Eff::State),
            '2' => Ok(Eff::Agent),
            c => Err(format!("expected effect '0', '1', or '2', got '{c}'")),
        }
    }

    fn parse_ty(&mut self) -> Result<Ty, String> {
        if self.rest().starts_with("->") {
            self.pos += 2;
            let a = self.parse_ty()?;
            let eff = self.parse_eff()?;
            let b = self.parse_ty()?;
            return Ok(Ty::Fn(Box::new(a), eff, Box::new(b)));
        }
        match self.next_char()? {
            'N' => Ok(Ty::Nat),
            '→' => {
                let a = self.parse_ty()?;
                let eff = self.parse_eff()?;
                let b = self.parse_ty()?;
                Ok(Ty::Fn(Box::new(a), eff, Box::new(b)))
            }
            c => Err(format!("expected type 'N' or '→', got '{c}'")),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.skip_ws();
        match self.next_char()? {
            '@' => Ok(Expr::Var(self.parse_u64()?)),
            'a' => Ok(Expr::Var(0)),
            'b' => Ok(Expr::Var(1)),
            'c' => Ok(Expr::Var(2)),
            'd' => Ok(Expr::Var(3)),
            '#' => Ok(Expr::Lit(self.parse_u64()?)),
            '+' => {
                let e1 = self.parse_expr()?;
                let e2 = self.parse_expr()?;
                Ok(Expr::Add(Box::new(e1), Box::new(e2)))
            }
            '-' => {
                let e1 = self.parse_expr()?;
                let e2 = self.parse_expr()?;
                Ok(Expr::Sub(Box::new(e1), Box::new(e2)))
            }
            '*' => {
                let e1 = self.parse_expr()?;
                let e2 = self.parse_expr()?;
                Ok(Expr::Mul(Box::new(e1), Box::new(e2)))
            }
            '?' => {
                let c = self.parse_expr()?;
                let t = self.parse_expr()?;
                let f = self.parse_expr()?;
                Ok(Expr::Ifz(Box::new(c), Box::new(t), Box::new(f)))
            }
            'λ' | '\\' => {
                let a = self.parse_ty()?;
                let eff = self.parse_eff()?;
                let body = self.parse_expr()?;
                Ok(Expr::Lam(a, eff, Box::new(body)))
            }
            '$' => {
                let f = self.parse_expr()?;
                let a = self.parse_expr()?;
                Ok(Expr::App(Box::new(f), Box::new(a)))
            }
            '!' => {
                let ch = self.parse_u64()?;
                let e = self.parse_expr()?;
                Ok(Expr::Emit(ch, Box::new(e)))
            }
            '~' => Ok(Expr::Recv(self.parse_u64()?)),
            '^' => {
                let n = self.parse_expr()?;
                let init = self.parse_expr()?;
                let body = self.parse_expr()?;
                Ok(Expr::Loop(Box::new(n), Box::new(init), Box::new(body)))
            }
            '[' => {
                let idx = self.parse_expr()?;
                Ok(Expr::Load(Box::new(idx)))
            }
            ']' => {
                let idx = self.parse_expr()?;
                let val = self.parse_expr()?;
                Ok(Expr::Store(Box::new(idx), Box::new(val)))
            }
            '=' => {
                let a = self.parse_expr()?;
                let b = self.parse_expr()?;
                Ok(Expr::Eq(Box::new(a), Box::new(b)))
            }
            '&' => {
                let a = self.parse_expr()?;
                let b = self.parse_expr()?;
                Ok(Expr::Band(Box::new(a), Box::new(b)))
            }
            '|' => {
                let a = self.parse_expr()?;
                let b = self.parse_expr()?;
                Ok(Expr::Bor(Box::new(a), Box::new(b)))
            }
            '>' => {
                let a = self.parse_expr()?;
                let b = self.parse_expr()?;
                Ok(Expr::Shr(Box::new(a), Box::new(b)))
            }
            '/' => {
                let a = self.parse_expr()?;
                let b = self.parse_expr()?;
                Ok(Expr::Div(Box::new(a), Box::new(b)))
            }
            ':' => {
                let a = self.parse_expr()?;
                let b = self.parse_expr()?;
                Ok(Expr::Mod(Box::new(a), Box::new(b)))
            }
            'C' => {
                let x = self.parse_expr()?;
                let lo = self.parse_expr()?;
                let hi = self.parse_expr()?;
                Ok(mk_clamp(x, lo, hi))
            }
            'G' => {
                let x = self.parse_expr()?;
                let thresh = self.parse_expr()?;
                let hi_val = self.parse_expr()?;
                let lo_val = self.parse_expr()?;
                Ok(mk_thresh_gate(x, thresh, hi_val, lo_val))
            }
            'A' => {
                let slot = self.parse_expr()?;
                let delta = self.parse_expr()?;
                Ok(mk_accum(slot, delta))
            }
            'K' => {
                let count = self.parse_expr()?;
                let w_base = self.parse_expr()?;
                let x_base = self.parse_expr()?;
                Ok(mk_dot_loop(count, w_base, x_base))
            }
            '{' => {
                let idx = self.parse_expr()?;
                Ok(Expr::ArenaLoad(Box::new(idx)))
            }
            '}' => {
                let idx = self.parse_expr()?;
                let val = self.parse_expr()?;
                Ok(Expr::ArenaStore(Box::new(idx), Box::new(val)))
            }
            'B' => {
                let idx = self.parse_expr()?;
                Ok(Expr::ArenaLoad8(Box::new(idx)))
            }
            'S' => {
                let idx = self.parse_expr()?;
                let val = self.parse_expr()?;
                Ok(Expr::ArenaStore8(Box::new(idx), Box::new(val)))
            }
            'M' => {
                let n = self.parse_expr()?;
                let wb = self.parse_expr()?;
                let xb = self.parse_expr()?;
                Ok(Expr::ArenaDot(Box::new(n), Box::new(wb), Box::new(xb)))
            }
            'W' => {
                let n = self.parse_expr()?;
                let init = self.parse_expr()?;
                let body = self.parse_expr()?;
                Ok(Expr::WhileBounded(Box::new(n), Box::new(init), Box::new(body)))
            }
            'F' => {
                let sub = self.next_char()?;
                match sub {
                    '+' => {
                        let a = self.parse_expr()?;
                        let b = self.parse_expr()?;
                        Ok(Expr::FAdd(Box::new(a), Box::new(b)))
                    }
                    '-' => {
                        let a = self.parse_expr()?;
                        let b = self.parse_expr()?;
                        Ok(Expr::FSub(Box::new(a), Box::new(b)))
                    }
                    '*' => {
                        let a = self.parse_expr()?;
                        let b = self.parse_expr()?;
                        Ok(Expr::FMul(Box::new(a), Box::new(b)))
                    }
                    '/' => {
                        let a = self.parse_expr()?;
                        let b = self.parse_expr()?;
                        Ok(Expr::FDiv(Box::new(a), Box::new(b)))
                    }
                    'Q' => {
                        let a = self.parse_expr()?;
                        Ok(Expr::FSqrt(Box::new(a)))
                    }
                    '<' => {
                        let a = self.parse_expr()?;
                        let b = self.parse_expr()?;
                        Ok(Expr::FLt(Box::new(a), Box::new(b)))
                    }
                    'I' => {
                        let a = self.parse_expr()?;
                        Ok(Expr::FFromI(Box::new(a)))
                    }
                    'U' => {
                        let a = self.parse_expr()?;
                        Ok(Expr::FToI(Box::new(a)))
                    }
                    'L' => {
                        let idx = self.parse_expr()?;
                        Ok(Expr::ArenaLoad32(Box::new(idx)))
                    }
                    'S' => {
                        let idx = self.parse_expr()?;
                        let val = self.parse_expr()?;
                        Ok(Expr::ArenaStore32(Box::new(idx), Box::new(val)))
                    }
                    'W' => {
                        let idx = self.parse_expr()?;
                        Ok(Expr::WeightLoad32(Box::new(idx)))
                    }
                    'N' => {
                        let idx = self.parse_expr()?;
                        Ok(Expr::InLoad32(Box::new(idx)))
                    }
                    'O' => {
                        let idx = self.parse_expr()?;
                        let val = self.parse_expr()?;
                        Ok(Expr::OutStore32(Box::new(idx), Box::new(val)))
                    }
                    'D' => {
                        let n = self.parse_expr()?;
                        let wi = self.parse_expr()?;
                        let ai = self.parse_expr()?;
                        Ok(Expr::F32DotW(Box::new(n), Box::new(wi), Box::new(ai)))
                    }
                    'A' => {
                        let n = self.parse_expr()?;
                        let a1 = self.parse_expr()?;
                        let a2 = self.parse_expr()?;
                        Ok(Expr::F32DotA(Box::new(n), Box::new(a1), Box::new(a2)))
                    }
                    other => Err(format!("unexpected FP32/DSP token 'F{other}' at byte {}", self.pos)),
                }
            }
            'I' => {
                let sub = self.next_char()?;
                match sub {
                    'D' => {
                        let n = self.parse_expr()?;
                        let wi = self.parse_expr()?;
                        let ai = self.parse_expr()?;
                        Ok(Expr::I8DotW(Box::new(n), Box::new(wi), Box::new(ai)))
                    }
                    'A' => {
                        let n = self.parse_expr()?;
                        let a1 = self.parse_expr()?;
                        let a2 = self.parse_expr()?;
                        Ok(Expr::I8DotA(Box::new(n), Box::new(a1), Box::new(a2)))
                    }
                    other => Err(format!("unexpected INT8/DSP token 'I{other}' at byte {}", self.pos)),
                }
            }
            '%' => {
                let prefix = self.parse_hex_prefix()?;
                let lib = self
                    .lib
                    .ok_or_else(|| format!("cannot resolve '%{prefix}': no .k0lib loaded"))?;
                Ok(lib.resolve_prefix(prefix)?.expr.clone())
            }
            c => Err(format!("unexpected token '{c}' at byte {}", self.pos)),
        }
    }
}

pub fn parse_expr_with_lib(input: &str, lib: Option<&LibPack>) -> Result<Expr, String> {
    let mut p = Parser::new(input, lib);
    let expr = p.parse_expr()?;
    p.skip_ws();
    if p.pos != input.len() {
        return Err(format!("trailing input at byte {}: '{}'", p.pos, p.rest()));
    }
    Ok(expr)
}

pub fn parse_expr(input: &str) -> Result<Expr, String> {
    parse_expr_with_lib(input, None)
}
