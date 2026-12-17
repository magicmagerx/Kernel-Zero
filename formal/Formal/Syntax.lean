namespace K0

/-- 3-tier static effect lattice: pure < state (L1 scratchpad) < agent (external I/O). -/
inductive Eff where
  | pure  : Eff
  | state : Eff
  | agent : Eff
  deriving DecidableEq, Repr

def Eff.rank : Eff → Nat
  | .pure  => 0
  | .state => 1
  | .agent => 2

def Eff.join (a b : Eff) : Eff :=
  if a.rank ≥ b.rank then a else b

def EffLe (a b : Eff) : Prop := a.rank ≤ b.rank

theorem Eff.join_eq_pure {a b : Eff} (h : Eff.join a b = .pure) :
    a = .pure ∧ b = .pure := by
  cases a <;> cases b <;> simp [Eff.join, Eff.rank] at h ⊢

theorem Eff.join_le_state {a b : Eff} (h : EffLe (Eff.join a b) .state) :
    EffLe a .state ∧ EffLe b .state := by
  cases a <;> cases b <;> simp [EffLe, Eff.join, Eff.rank] at h ⊢

/-- Core types: 64-bit-style natural word and effect-annotated functions. -/
inductive Ty where
  | nat : Ty
  | fn  : Ty → Eff → Ty → Ty
  deriving DecidableEq, Repr

/-- Pure binary operators on 64-bit natural words. -/
inductive BinOp where
  | add | sub | mul | eq | band | bor | shr
  deriving DecidableEq, Repr

def BinOp.eval : BinOp → Nat → Nat → Nat
  | .add,  a, b => a + b
  | .sub,  a, b => a - b
  | .mul,  a, b => a * b
  | .eq,   a, b => if a == b then 1 else 0
  | .band, a, b => a &&& b
  | .bor,  a, b => a ||| b
  | .shr,  a, b => a >>> b

def BinOp.toCompact : BinOp → String
  | .add  => "+"
  | .sub  => "-"
  | .mul  => "*"
  | .eq   => "="
  | .band => "&"
  | .bor  => "|"
  | .shr  => ">"

/-- Core K0 AST using De Bruijn indices, bounded loops, L1 scratchpad, and agent I/O. -/
inductive Expr where
  | var   : Nat → Expr
  | lit   : Nat → Expr
  | bin   : BinOp → Expr → Expr → Expr
  | ifz   : Expr → Expr → Expr → Expr
  | lam   : Ty → Eff → Expr → Expr
  | app   : Expr → Expr → Expr
  | emit  : Nat → Expr → Expr
  | recv  : Nat → Expr
  | loop  : Expr → Expr → Expr → Expr
  | load  : Expr → Expr
  | store : Expr → Expr → Expr
  deriving DecidableEq, Repr

@[match_pattern] abbrev Expr.add (a b : Expr) : Expr := .bin .add a b
@[match_pattern] abbrev Expr.sub (a b : Expr) : Expr := .bin .sub a b
@[match_pattern] abbrev Expr.mul (a b : Expr) : Expr := .bin .mul a b
@[match_pattern] abbrev Expr.eq (a b : Expr) : Expr := .bin .eq a b
@[match_pattern] abbrev Expr.band (a b : Expr) : Expr := .bin .band a b
@[match_pattern] abbrev Expr.bor (a b : Expr) : Expr := .bin .bor a b
@[match_pattern] abbrev Expr.shr (a b : Expr) : Expr := .bin .shr a b

/-- Observable external agent event (output emit or input recv). -/
inductive Event where
  | emit (channel : Nat) (payload : Nat) : Event
  | recv (channel : Nat) (val : Nat)     : Event
  deriving DecidableEq, Repr

/-- Total 256-word L1 scratchpad memory model (bounds-safe modulo 256). -/
abbrev Mem := Nat → Nat

def memEmpty : Mem := fun _ => 0

def memRead (m : Mem) (i : Nat) : Nat := m (i % 256)

def memWrite (m : Mem) (i v : Nat) : Mem :=
  fun j => if j == (i % 256) then v else m j

/-- Compact, parenthesis-free Polish prefix wire encoding for AI-to-AI transport. -/
def Eff.toCompact : Eff → String
  | .pure  => "0"
  | .state => "1"
  | .agent => "2"

def Ty.toCompact : Ty → String
  | .nat      => "N"
  | .fn a ε b => s!"→{a.toCompact}{ε.toCompact}{b.toCompact}"

def Expr.toCompact : Expr → String
  | .var i        => s!"@{i}"
  | .lit n        => s!"#{n}"
  | .bin op e₁ e₂ => s!"{op.toCompact} {e₁.toCompact} {e₂.toCompact}"
  | .ifz c t f    => s!"? {c.toCompact} {t.toCompact} {f.toCompact}"
  | .lam a ε body => s!"λ{a.toCompact}{ε.toCompact} {body.toCompact}"
  | .app f a      => s!"$ {f.toCompact} {a.toCompact}"
  | .emit ch e    => s!"!{ch} {e.toCompact}"
  | .recv ch      => s!"~{ch}"
  | .loop n i b   => s!"^ {n.toCompact} {i.toCompact} {b.toCompact}"
  | .load i       => s!"[ {i.toCompact}"
  | .store i v    => s!"] {i.toCompact} {v.toCompact}"

end K0
