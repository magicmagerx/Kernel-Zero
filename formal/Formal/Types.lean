import Formal.Syntax

namespace K0

/-- Syntax-directed static typing & 3-tier effect judgment: Γ ⊢ e : (ε, T). -/
inductive HasType : List Ty → Expr → Eff → Ty → Prop where
  | var {Γ : List Ty} {i : Nat} {T : Ty} :
      Γ[i]? = some T →
      HasType Γ (.var i) .pure T
  | lit {Γ : List Ty} (n : Nat) :
      HasType Γ (.lit n) .pure .nat
  | bin {Γ : List Ty} (op : BinOp) {e₁ e₂ : Expr} {ε₁ ε₂ : Eff} :
      HasType Γ e₁ ε₁ .nat →
      HasType Γ e₂ ε₂ .nat →
      HasType Γ (.bin op e₁ e₂) (Eff.join ε₁ ε₂) .nat
  | ifz {Γ : List Ty} {c t f : Expr} {εc εt εf : Eff} {T : Ty} :
      HasType Γ c εc .nat →
      HasType Γ t εt T →
      HasType Γ f εf T →
      HasType Γ (.ifz c t f) (Eff.join εc (Eff.join εt εf)) T
  | lam {Γ : List Ty} {A B : Ty} {εbody ε : Eff} {body : Expr} :
      HasType (A :: Γ) body εbody B →
      EffLe εbody ε →
      HasType Γ (.lam A ε body) .pure (.fn A ε B)
  | app {Γ : List Ty} {f a : Expr} {εf εa εbody : Eff} {A B : Ty} :
      HasType Γ f εf (.fn A εbody B) →
      HasType Γ a εa A →
      HasType Γ (.app f a) (Eff.join εf (Eff.join εa εbody)) B
  | emit {Γ : List Ty} {ch : Nat} {e : Expr} {ε : Eff} :
      HasType Γ e ε .nat →
      HasType Γ (.emit ch e) .agent .nat
  | recv {Γ : List Ty} (ch : Nat) :
      HasType Γ (.recv ch) .agent .nat
  | loop {Γ : List Ty} {n init body : Expr} {εn εi εb : Eff} :
      HasType Γ n εn .nat →
      HasType Γ init εi .nat →
      HasType (.nat :: Γ) body εb .nat →
      HasType Γ (.loop n init body) (Eff.join εn (Eff.join εi εb)) .nat
  | load {Γ : List Ty} {idx : Expr} {ε : Eff} :
      HasType Γ idx ε .nat →
      HasType Γ (.load idx) (Eff.join ε .state) .nat
  | store {Γ : List Ty} {idx val : Expr} {ε₁ ε₂ : Eff} :
      HasType Γ idx ε₁ .nat →
      HasType Γ val ε₂ .nat →
      HasType Γ (.store idx val) (Eff.join ε₁ (Eff.join ε₂ .state)) .nat

abbrev HasType.add {Γ : List Ty} {e₁ e₂ : Expr} {ε₁ ε₂ : Eff}
    (h₁ : HasType Γ e₁ ε₁ .nat) (h₂ : HasType Γ e₂ ε₂ .nat) :
    HasType Γ (.add e₁ e₂) (Eff.join ε₁ ε₂) .nat := HasType.bin .add h₁ h₂
abbrev HasType.sub {Γ : List Ty} {e₁ e₂ : Expr} {ε₁ ε₂ : Eff}
    (h₁ : HasType Γ e₁ ε₁ .nat) (h₂ : HasType Γ e₂ ε₂ .nat) :
    HasType Γ (.sub e₁ e₂) (Eff.join ε₁ ε₂) .nat := HasType.bin .sub h₁ h₂
abbrev HasType.mul {Γ : List Ty} {e₁ e₂ : Expr} {ε₁ ε₂ : Eff}
    (h₁ : HasType Γ e₁ ε₁ .nat) (h₂ : HasType Γ e₂ ε₂ .nat) :
    HasType Γ (.mul e₁ e₂) (Eff.join ε₁ ε₂) .nat := HasType.bin .mul h₁ h₂

/-- Executable typechecker for empirical testing via #eval. -/
def effLeBool (a b : Eff) : Bool :=
  a.rank ≤ b.rank

def typecheck (Γ : List Ty) : Expr → Option (Eff × Ty)
  | .var i =>
      match Γ[i]? with
      | some T => some (.pure, T)
      | none   => none
  | .lit _ => some (.pure, .nat)
  | .bin _ e₁ e₂ =>
      match typecheck Γ e₁, typecheck Γ e₂ with
      | some (ε₁, .nat), some (ε₂, .nat) => some (Eff.join ε₁ ε₂, .nat)
      | _, _ => none
  | .ifz c t f =>
      match typecheck Γ c, typecheck Γ t, typecheck Γ f with
      | some (εc, .nat), some (εt, T₁), some (εf, T₂) =>
          if T₁ == T₂ then some (Eff.join εc (Eff.join εt εf), T₁) else none
      | _, _, _ => none
  | .lam A ε body =>
      match typecheck (A :: Γ) body with
      | some (εb, B) =>
          if effLeBool εb ε then some (.pure, .fn A ε B) else none
      | none => none
  | .app f a =>
      match typecheck Γ f, typecheck Γ a with
      | some (εf, .fn A εb B), some (εa, A') =>
          if A == A' then some (Eff.join εf (Eff.join εa εb), B) else none
      | _, _ => none
  | .emit _ e =>
      match typecheck Γ e with
      | some (_, .nat) => some (.agent, .nat)
      | _ => none
  | .recv _ => some (.agent, .nat)
  | .loop n init body =>
      match typecheck Γ n, typecheck Γ init, typecheck (.nat :: Γ) body with
      | some (εn, .nat), some (εi, .nat), some (εb, .nat) =>
          some (Eff.join εn (Eff.join εi εb), .nat)
      | _, _, _ => none
  | .load idx =>
      match typecheck Γ idx with
      | some (ε, .nat) => some (Eff.join ε .state, .nat)
      | _ => none
  | .store idx val =>
      match typecheck Γ idx, typecheck Γ val with
      | some (ε₁, .nat), some (ε₂, .nat) => some (Eff.join ε₁ (Eff.join ε₂ .state), .nat)
      | _, _ => none

end K0
