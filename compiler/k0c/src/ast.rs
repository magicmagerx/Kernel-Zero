use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eff {
    Pure,
    State,
    Agent,
}

impl Eff {
    pub fn rank(self) -> u8 {
        match self {
            Eff::Pure => 0,
            Eff::State => 1,
            Eff::Agent => 2,
        }
    }

    pub fn join(self, other: Eff) -> Eff {
        if self.rank() >= other.rank() {
            self
        } else {
            other
        }
    }

    pub fn le(self, other: Eff) -> bool {
        self.rank() <= other.rank()
    }

    pub fn to_compact(self) -> &'static str {
        match self {
            Eff::Pure => "0",
            Eff::State => "1",
            Eff::Agent => "2",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ty {
    Nat,
    Fn(Box<Ty>, Eff, Box<Ty>),
}

impl Ty {
    pub fn to_compact(&self) -> String {
        match self {
            Ty::Nat => "N".to_string(),
            Ty::Fn(a, eff, b) => format!("→{}{}{}", a.to_compact(), eff.to_compact(), b.to_compact()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Var(u64),
    Lit(u64),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Ifz(Box<Expr>, Box<Expr>, Box<Expr>),
    Lam(Ty, Eff, Box<Expr>),
    App(Box<Expr>, Box<Expr>),
    Emit(u64, Box<Expr>),
    Recv(u64),
    Loop(Box<Expr>, Box<Expr>, Box<Expr>),
    Load(Box<Expr>),
    Store(Box<Expr>, Box<Expr>),
    Eq(Box<Expr>, Box<Expr>),
    Band(Box<Expr>, Box<Expr>),
    Bor(Box<Expr>, Box<Expr>),
    Shr(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Mod(Box<Expr>, Box<Expr>),
    ArenaLoad(Box<Expr>),
    ArenaStore(Box<Expr>, Box<Expr>),
    ArenaLoad8(Box<Expr>),
    ArenaStore8(Box<Expr>, Box<Expr>),
    ArenaDot(Box<Expr>, Box<Expr>, Box<Expr>),
    WhileBounded(Box<Expr>, Box<Expr>, Box<Expr>),
    // v4.1 FP32 / NEON SIMD / External Weights DSP ops (IEEE-754 f32 bits in low 32 bits of u64)
    FAdd(Box<Expr>, Box<Expr>),
    FSub(Box<Expr>, Box<Expr>),
    FMul(Box<Expr>, Box<Expr>),
    FDiv(Box<Expr>, Box<Expr>),
    FSqrt(Box<Expr>),
    FLt(Box<Expr>, Box<Expr>),
    FFromI(Box<Expr>),
    FToI(Box<Expr>),
    ArenaLoad32(Box<Expr>),
    ArenaStore32(Box<Expr>, Box<Expr>),
    WeightLoad32(Box<Expr>),
    InLoad32(Box<Expr>),
    OutStore32(Box<Expr>, Box<Expr>),
    F32DotW(Box<Expr>, Box<Expr>, Box<Expr>),
    F32DotA(Box<Expr>, Box<Expr>, Box<Expr>),
    I8DotW(Box<Expr>, Box<Expr>, Box<Expr>),
    I8DotA(Box<Expr>, Box<Expr>, Box<Expr>),
}

impl Expr {
    pub fn to_compact(&self) -> String {
        match self {
            Expr::Var(i) => format!("@{i}"),
            Expr::Lit(n) => format!("#{n}"),
            Expr::Add(e1, e2) => format!("+ {} {}", e1.to_compact(), e2.to_compact()),
            Expr::Sub(e1, e2) => format!("- {} {}", e1.to_compact(), e2.to_compact()),
            Expr::Mul(e1, e2) => format!("* {} {}", e1.to_compact(), e2.to_compact()),
            Expr::Ifz(c, t, f) => format!("? {} {} {}", c.to_compact(), t.to_compact(), f.to_compact()),
            Expr::Lam(a, eff, body) => {
                format!("λ{}{} {}", a.to_compact(), eff.to_compact(), body.to_compact())
            }
            Expr::App(f, a) => format!("$ {} {}", f.to_compact(), a.to_compact()),
            Expr::Emit(ch, e) => format!("!{ch} {}", e.to_compact()),
            Expr::Recv(ch) => format!("~{ch}"),
            Expr::Loop(n, i, b) => format!("^ {} {} {}", n.to_compact(), i.to_compact(), b.to_compact()),
            Expr::Load(idx) => format!("[ {}", idx.to_compact()),
            Expr::Store(idx, v) => format!("] {} {}", idx.to_compact(), v.to_compact()),
            Expr::Eq(a, b) => format!("= {} {}", a.to_compact(), b.to_compact()),
            Expr::Band(a, b) => format!("& {} {}", a.to_compact(), b.to_compact()),
            Expr::Bor(a, b) => format!("| {} {}", a.to_compact(), b.to_compact()),
            Expr::Shr(a, b) => format!("> {} {}", a.to_compact(), b.to_compact()),
            Expr::Div(a, b) => format!("/ {} {}", a.to_compact(), b.to_compact()),
            Expr::Mod(a, b) => format!(": {} {}", a.to_compact(), b.to_compact()),
            Expr::ArenaLoad(idx) => format!("{{ {}", idx.to_compact()),
            Expr::ArenaStore(idx, v) => format!("}} {} {}", idx.to_compact(), v.to_compact()),
            Expr::ArenaLoad8(idx) => format!("B {}", idx.to_compact()),
            Expr::ArenaStore8(idx, v) => format!("S {} {}", idx.to_compact(), v.to_compact()),
            Expr::ArenaDot(n, wb, xb) => {
                format!("M {} {} {}", n.to_compact(), wb.to_compact(), xb.to_compact())
            }
            Expr::WhileBounded(n, i, b) => {
                format!("W {} {} {}", n.to_compact(), i.to_compact(), b.to_compact())
            }
            Expr::FAdd(a, b) => format!("F+ {} {}", a.to_compact(), b.to_compact()),
            Expr::FSub(a, b) => format!("F- {} {}", a.to_compact(), b.to_compact()),
            Expr::FMul(a, b) => format!("F* {} {}", a.to_compact(), b.to_compact()),
            Expr::FDiv(a, b) => format!("F/ {} {}", a.to_compact(), b.to_compact()),
            Expr::FSqrt(a) => format!("FQ {}", a.to_compact()),
            Expr::FLt(a, b) => format!("F< {} {}", a.to_compact(), b.to_compact()),
            Expr::FFromI(a) => format!("FI {}", a.to_compact()),
            Expr::FToI(a) => format!("FU {}", a.to_compact()),
            Expr::ArenaLoad32(i) => format!("FL {}", i.to_compact()),
            Expr::ArenaStore32(i, v) => format!("FS {} {}", i.to_compact(), v.to_compact()),
            Expr::WeightLoad32(i) => format!("FW {}", i.to_compact()),
            Expr::InLoad32(i) => format!("FN {}", i.to_compact()),
            Expr::OutStore32(i, v) => format!("FO {} {}", i.to_compact(), v.to_compact()),
            Expr::F32DotW(n, wi, ai) => {
                format!("FD {} {} {}", n.to_compact(), wi.to_compact(), ai.to_compact())
            }
            Expr::F32DotA(n, a1, a2) => {
                format!("FA {} {} {}", n.to_compact(), a1.to_compact(), a2.to_compact())
            }
            Expr::I8DotW(n, wi, ai) => {
                format!("ID {} {} {}", n.to_compact(), wi.to_compact(), ai.to_compact())
            }
            Expr::I8DotA(n, a1, a2) => {
                format!("IA {} {} {}", n.to_compact(), a1.to_compact(), a2.to_compact())
            }
        }
    }

    pub fn is_val(&self) -> bool {
        matches!(self, Expr::Lit(_) | Expr::Lam(_, _, _))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Emit { channel: u64, payload: u64 },
    Recv { channel: u64, val: u64 },
}

impl fmt::Display for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Event::Emit { channel, payload } => write!(f, "emit({channel}, {payload})"),
            Event::Recv { channel, val } => write!(f, "recv({channel}, {val})"),
        }
    }
}
