import Formal.Types

namespace K0

/-- Value predicate (canonical normal forms). -/
def isValBool : Expr → Bool
  | .lit _     => true
  | .lam _ _ _ => true
  | _          => false

/-- De Bruijn index shifting for capture-avoiding substitution. -/
def shiftUp (d : Nat) (c : Nat) : Expr → Expr
  | .var i        => if i ≥ c then .var (i + d) else .var i
  | .lit n        => .lit n
  | .bin op e₁ e₂ => .bin op (shiftUp d c e₁) (shiftUp d c e₂)
  | .ifz c' t f   => .ifz (shiftUp d c c') (shiftUp d c t) (shiftUp d c f)
  | .lam A ε body => .lam A ε (shiftUp d (c + 1) body)
  | .app f a      => .app (shiftUp d c f) (shiftUp d c a)
  | .emit ch e    => .emit ch (shiftUp d c e)
  | .recv ch      => .recv ch
  | .loop n i b   => .loop (shiftUp d c n) (shiftUp d c i) (shiftUp d (c + 1) b)
  | .load i       => .load (shiftUp d c i)
  | .store i v    => .store (shiftUp d c i) (shiftUp d c v)

/-- Single-variable De Bruijn substitution: replace index k with s. -/
def subst (k : Nat) (s : Expr) : Expr → Expr
  | .var i =>
      if i == k then s
      else if i > k then .var (i - 1)
      else .var i
  | .lit n        => .lit n
  | .bin op e₁ e₂ => .bin op (subst k s e₁) (subst k s e₂)
  | .ifz c' t f   => .ifz (subst k s c') (subst k s t) (subst k s f)
  | .lam A ε body => .lam A ε (subst (k + 1) (shiftUp 1 0 s) body)
  | .app f a      => .app (subst k s f) (subst k s a)
  | .emit ch e    => .emit ch (subst k s e)
  | .recv ch      => .recv ch
  | .loop n i b   => .loop (subst k s n) (subst k s i) (subst (k + 1) (shiftUp 1 0 s) b)
  | .load i       => .load (subst k s i)
  | .store i v    => .store (subst k s i) (subst k s v)

def subst0 (s : Expr) (body : Expr) : Expr :=
  subst 0 s body

/-- Deterministic small-step transition function with input oracle and L1 scratchpad memory. -/
def step (oracle : Nat → Nat) (mem : Mem) : Expr → Option (Option Event × Mem × Expr)
  | .var _       => none
  | .lit _       => none
  | .lam _ _ _   => none
  | .bin op (.lit n) (.lit m) => some (none, mem, .lit (op.eval n m))
  | .bin op (.lit n) e₂ =>
      match step oracle mem e₂ with
      | some (ev, mem', e₂') => some (ev, mem', .bin op (.lit n) e₂')
      | none                 => none
  | .bin op e₁ e₂ =>
      match step oracle mem e₁ with
      | some (ev, mem', e₁') => some (ev, mem', .bin op e₁' e₂)
      | none                 => none
  | .ifz (.lit 0) t _       => some (none, mem, t)
  | .ifz (.lit (_ + 1)) _ f => some (none, mem, f)
  | .ifz c t f =>
      match step oracle mem c with
      | some (ev, mem', c') => some (ev, mem', .ifz c' t f)
      | none                => none
  | .app (.lam A ε body) a =>
      if isValBool a then
        some (none, mem, subst0 a body)
      else
        match step oracle mem a with
        | some (ev, mem', a') => some (ev, mem', .app (.lam A ε body) a')
        | none                => none
  | .app f a =>
      match step oracle mem f with
      | some (ev, mem', f') => some (ev, mem', .app f' a)
      | none                => none
  | .emit ch (.lit n) => some (some (.emit ch n), mem, .lit n)
  | .emit ch e =>
      match step oracle mem e with
      | some (ev, mem', e') => some (ev, mem', .emit ch e')
      | none                => none
  | .recv ch => some (some (.recv ch (oracle ch)), mem, .lit (oracle ch))
  | .loop (.lit 0) (.lit acc) _ => some (none, mem, .lit acc)
  | .loop (.lit (k + 1)) (.lit acc) body =>
      some (none, mem, .loop (.lit k) (subst0 (.lit acc) body) body)
  | .loop (.lit n) init body =>
      match step oracle mem init with
      | some (ev, mem', init') => some (ev, mem', .loop (.lit n) init' body)
      | none                   => none
  | .loop n init body =>
      match step oracle mem n with
      | some (ev, mem', n') => some (ev, mem', .loop n' init body)
      | none                => none
  | .load (.lit i) => some (none, mem, .lit (memRead mem i))
  | .load idx =>
      match step oracle mem idx with
      | some (ev, mem', idx') => some (ev, mem', .load idx')
      | none                  => none
  | .store (.lit i) (.lit v) => some (none, memWrite mem i v, .lit v)
  | .store (.lit i) val =>
      match step oracle mem val with
      | some (ev, mem', val') => some (ev, mem', .store (.lit i) val')
      | none                  => none
  | .store idx val =>
      match step oracle mem idx with
      | some (ev, mem', idx') => some (ev, mem', .store idx' val)
      | none                  => none

/-- Fuel-bounded evaluator returning final expression, event log, final memory, and step count. -/
def eval (fuel : Nat) (e : Expr) (oracle : Nat → Nat := fun _ => 0)
    (mem : Mem := memEmpty) (log : List Event := []) (steps : Nat := 0) :
    Expr × List Event × Mem × Nat :=
  match fuel with
  | 0 => (e, log.reverse, mem, steps)
  | fuel' + 1 =>
      match step oracle mem e with
      | none => (e, log.reverse, mem, steps)
      | some (none, mem', e') => eval fuel' e' oracle mem' log (steps + 1)
      | some (some ev, mem', e') => eval fuel' e' oracle mem' (ev :: log) (steps + 1)

-- ============================================================
-- Machine-Checked Theorems (Zero `sorry`)
-- ============================================================

theorem step_not_val {oracle : Nat → Nat} {mem : Mem} {e : Expr} {r : Option Event × Mem × Expr}
    (hs : step oracle mem e = some r) : isValBool e = false := by
  cases e <;> simp [step, isValBool] at hs ⊢

theorem canonical_nat {e : Expr} {ε : Eff}
    (ht : HasType [] e ε .nat) (hv : isValBool e = true) :
    ∃ n, e = .lit n := by
  cases ht <;> simp [isValBool] at hv
  exact ⟨_, rfl⟩

theorem canonical_fn {e : Expr} {ε εb : Eff} {A B : Ty}
    (ht : HasType [] e ε (.fn A εb B)) (hv : isValBool e = true) :
    ∃ body, e = .lam A εb body := by
  cases ht <;> simp [isValBool] at hv
  exact ⟨_, rfl⟩

/-- Theorem 1: Execution is strictly deterministic for any fixed oracle and memory. -/
theorem step_deterministic {oracle : Nat → Nat} {mem : Mem} {e : Expr}
    {r₁ r₂ : Option Event × Mem × Expr}
    (h₁ : step oracle mem e = some r₁) (h₂ : step oracle mem e = some r₂) : r₁ = r₂ := by
  rw [h₁] at h₂
  exact Option.some.inj h₂

/-- Theorem 2a (State I/O Isolation): Pure and state-typed programs never emit or recv I/O events. -/
theorem state_no_io_aux {oracle : Nat → Nat} {Γ : List Ty} {mem mem' : Mem}
    {e e' : Expr} {ε : Eff} {T : Ty} {ev : Option Event}
    (ht : HasType Γ e ε T) (hΓ : Γ = []) (hle : EffLe ε .state)
    (hs : step oracle mem e = some (ev, mem', e')) :
    ev = none := by
  induction ht generalizing mem mem' ev e' with
  | var h => subst hΓ; simp at h
  | lit _ => simp [step] at hs
  | lam _ _ => simp [step] at hs
  | emit _ _ => simp [EffLe, Eff.rank] at hle
  | recv _ => simp [EffLe, Eff.rank] at hle
  | @bin _ op e₁ e₂ _ _ _ _ ih₁ ih₂ =>
      obtain ⟨h₁, h₂⟩ := Eff.join_le_state hle
      cases e₁ with
      | lit n =>
          cases e₂ with
          | lit m => simp [step] at hs; exact hs.1.symm
          | var _ | lam _ _ _ => simp [step] at hs
          | recv ch => simp [step] at hs; exact ih₂ hΓ h₂ (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              simp [step] at hs
              split at hs
              · next ev₂ m₂ e₂' hs₂ => simp at hs; exact ih₂ hΓ h₂ (hs.1 ▸ hs.2.1 ▸ hs₂)
              · contradiction
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ih₁ hΓ h₁ (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next ev₁ m₁ e₁' hs₁ => simp at hs; exact ih₁ hΓ h₁ (hs.1 ▸ hs.2.1 ▸ hs₁)
          · contradiction
  | @ifz _ c _ _ _ _ _ _ _ _ _ ihc _ _ =>
      obtain ⟨hc, _⟩ := Eff.join_le_state hle
      cases c with
      | lit n => cases n <;> simp [step] at hs <;> exact hs.1.symm
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ihc hΓ hc (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evc mc c' hsc => simp at hs; exact ihc hΓ hc (hs.1 ▸ hs.2.1 ▸ hsc)
          · contradiction
  | @app _ f _ _ _ _ _ _ _ _ ihf iha =>
      obtain ⟨hf, hrest⟩ := Eff.join_le_state hle
      obtain ⟨ha, _⟩ := Eff.join_le_state hrest
      cases f with
      | lam A ε' body =>
          simp [step] at hs
          split at hs
          · simp at hs; exact hs.1.symm
          · split at hs
            · next eva ma a' hsa => simp at hs; exact iha hΓ ha (hs.1 ▸ hs.2.1 ▸ hsa)
            · contradiction
      | var _ | lit _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ihf hΓ hf (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evf mf f' hsf => simp at hs; exact ihf hΓ hf (hs.1 ▸ hs.2.1 ▸ hsf)
          · contradiction
  | @loop _ n init body _ _ _ _ _ _ ihn ihi _ =>
      obtain ⟨hn, hrest⟩ := Eff.join_le_state hle
      obtain ⟨hi, _⟩ := Eff.join_le_state hrest
      cases n with
      | lit k =>
          cases init with
          | lit acc => cases k <;> simp [step] at hs <;> exact hs.1.symm
          | var _ | lam _ _ _ => simp [step] at hs
          | recv ch => simp [step] at hs; exact ihi hΓ hi (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              simp [step] at hs
              split at hs
              · next evi mi init' hsi => simp at hs; exact ihi hΓ hi (hs.1 ▸ hs.2.1 ▸ hsi)
              · contradiction
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ihn hΓ hn (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evn mn n' hsn => simp at hs; exact ihn hΓ hn (hs.1 ▸ hs.2.1 ▸ hsn)
          · contradiction
  | @load _ idx _ _ ihidx =>
      obtain ⟨hidx, _⟩ := Eff.join_le_state hle
      cases idx with
      | lit _ => simp [step] at hs; exact hs.1.symm
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ihidx hΓ hidx (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evi mi idx' hsi => simp at hs; exact ihidx hΓ hidx (hs.1 ▸ hs.2.1 ▸ hsi)
          · contradiction
  | @store _ idx val _ _ _ _ ihidx ihval =>
      obtain ⟨hidx, hrest⟩ := Eff.join_le_state hle
      obtain ⟨hval, _⟩ := Eff.join_le_state hrest
      cases idx with
      | lit _ =>
          cases val with
          | lit _ => simp [step] at hs; exact hs.1.symm
          | var _ | lam _ _ _ => simp [step] at hs
          | recv ch => simp [step] at hs; exact ihval hΓ hval (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              simp [step] at hs
              split at hs
              · next evv mv val' hsv => simp at hs; exact ihval hΓ hval (hs.1 ▸ hs.2.1 ▸ hsv)
              · contradiction
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ihidx hΓ hidx (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evi mi idx' hsi => simp at hs; exact ihidx hΓ hidx (hs.1 ▸ hs.2.1 ▸ hsi)
          · contradiction

theorem state_no_io {oracle : Nat → Nat} {mem mem' : Mem} {e e' : Expr} {ε : Eff} {T : Ty}
    {ev : Option Event}
    (ht : HasType [] e ε T) (hle : EffLe ε .state)
    (hs : step oracle mem e = some (ev, mem', e')) :
    ev = none :=
  state_no_io_aux ht rfl hle hs

/-- Theorem 2b (Pure Memory & I/O Isolation): Pure-typed programs never emit I/O and never mutate memory. -/
theorem pure_no_mutation_aux {oracle : Nat → Nat} {Γ : List Ty} {mem mem' : Mem}
    {e e' : Expr} {ε : Eff} {T : Ty} {ev : Option Event}
    (ht : HasType Γ e ε T) (hΓ : Γ = []) (hε : ε = .pure)
    (hs : step oracle mem e = some (ev, mem', e')) :
    ev = none ∧ mem' = mem := by
  induction ht generalizing mem mem' ev e' with
  | var h => subst hΓ; simp at h
  | lit _ => simp [step] at hs
  | lam _ _ => simp [step] at hs
  | emit _ _ => cases hε
  | recv _ => cases hε
  | load _ => cases (Eff.join_eq_pure hε).2
  | store _ _ => cases (Eff.join_eq_pure (Eff.join_eq_pure hε).2).2
  | @bin _ op e₁ e₂ _ _ _ _ ih₁ ih₂ =>
      obtain ⟨hε₁, hε₂⟩ := Eff.join_eq_pure hε
      cases e₁ with
      | lit n =>
          cases e₂ with
          | lit m => simp [step] at hs; exact ⟨hs.1.symm, hs.2.1.symm⟩
          | var _ | lam _ _ _ => simp [step] at hs
          | recv ch => simp [step] at hs; exact ih₂ hΓ hε₂ (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              simp [step] at hs
              split at hs
              · next ev₂ m₂ e₂' hs₂ => simp at hs; exact ih₂ hΓ hε₂ (hs.1 ▸ hs.2.1 ▸ hs₂)
              · contradiction
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ih₁ hΓ hε₁ (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next ev₁ m₁ e₁' hs₁ => simp at hs; exact ih₁ hΓ hε₁ (hs.1 ▸ hs.2.1 ▸ hs₁)
          · contradiction
  | @ifz _ c _ _ _ _ _ _ _ _ _ ihc _ _ =>
      obtain ⟨hεc, _⟩ := Eff.join_eq_pure hε
      cases c with
      | lit n => cases n <;> simp [step] at hs <;> exact ⟨hs.1.symm, hs.2.1.symm⟩
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ihc hΓ hεc (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evc mc c' hsc => simp at hs; exact ihc hΓ hεc (hs.1 ▸ hs.2.1 ▸ hsc)
          · contradiction
  | @app _ f _ _ _ _ _ _ _ _ ihf iha =>
      obtain ⟨hεf, hrest⟩ := Eff.join_eq_pure hε
      obtain ⟨hεa, _⟩ := Eff.join_eq_pure hrest
      cases f with
      | lam A ε' body =>
          simp [step] at hs
          split at hs
          · simp at hs; exact ⟨hs.1.symm, hs.2.1.symm⟩
          · split at hs
            · next eva ma a' hsa => simp at hs; exact iha hΓ hεa (hs.1 ▸ hs.2.1 ▸ hsa)
            · contradiction
      | var _ | lit _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ihf hΓ hεf (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evf mf f' hsf => simp at hs; exact ihf hΓ hεf (hs.1 ▸ hs.2.1 ▸ hsf)
          · contradiction
  | @loop _ n init body _ _ _ _ _ _ ihn ihi _ =>
      obtain ⟨hεn, hrest⟩ := Eff.join_eq_pure hε
      obtain ⟨hεi, _⟩ := Eff.join_eq_pure hrest
      cases n with
      | lit k =>
          cases init with
          | lit acc => cases k <;> simp [step] at hs <;> exact ⟨hs.1.symm, hs.2.1.symm⟩
          | var _ | lam _ _ _ => simp [step] at hs
          | recv ch => simp [step] at hs; exact ihi hΓ hεi (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              simp [step] at hs
              split at hs
              · next evi mi init' hsi => simp at hs; exact ihi hΓ hεi (hs.1 ▸ hs.2.1 ▸ hsi)
              · contradiction
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch => simp [step] at hs; exact ihn hΓ hεn (by simp [step]; exact ⟨hs.1, hs.2.1, rfl⟩)
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evn mn n' hsn => simp at hs; exact ihn hΓ hεn (hs.1 ▸ hs.2.1 ▸ hsn)
          · contradiction

theorem pure_no_mutation {oracle : Nat → Nat} {mem mem' : Mem} {e e' : Expr} {T : Ty}
    {ev : Option Event}
    (ht : HasType [] e .pure T) (hs : step oracle mem e = some (ev, mem', e')) :
    ev = none ∧ mem' = mem :=
  pure_no_mutation_aux ht rfl rfl hs

theorem progress_aux {oracle : Nat → Nat} {mem : Mem} {Γ : List Ty} {e : Expr} {ε : Eff} {T : Ty}
    (ht : HasType Γ e ε T) (hΓ : Γ = []) :
    isValBool e = true ∨ ∃ r, step oracle mem e = some r := by
  induction ht with
  | var h => subst hΓ; simp at h
  | lit _ => exact Or.inl rfl
  | lam _ _ => exact Or.inl rfl
  | @bin _ op e₁ e₂ _ _ ht₁ ht₂ ih₁ ih₂ =>
      right
      rcases ih₁ hΓ with hv₁ | ⟨⟨ev₁, m₁, e₁'⟩, hs₁⟩
      · obtain ⟨n, rfl⟩ := canonical_nat (hΓ ▸ ht₁) hv₁
        rcases ih₂ hΓ with hv₂ | ⟨⟨ev₂, m₂, e₂'⟩, hs₂⟩
        · obtain ⟨m, rfl⟩ := canonical_nat (hΓ ▸ ht₂) hv₂
          exact ⟨(none, mem, .lit (op.eval n m)), rfl⟩
        · have hnv₂ := step_not_val hs₂
          cases e₂ with
          | lit _ => simp [isValBool] at hnv₂
          | var _ | lam _ _ _ => simp [step] at hs₂
          | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .bin op (.lit n) (.lit (oracle ch))), rfl⟩
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              exact ⟨(ev₂, m₂, .bin op (.lit n) e₂'), by simp [step, hs₂]⟩
      · have hnv₁ := step_not_val hs₁
        cases e₁ with
        | lit _ => simp [isValBool] at hnv₁
        | var _ | lam _ _ _ => simp [step] at hs₁
        | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .bin op (.lit (oracle ch)) e₂), rfl⟩
        | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
            exact ⟨(ev₁, m₁, .bin op e₁' e₂), by simp [step, hs₁]⟩
  | @ifz _ c t f _ _ _ _ htc _ _ ihc _ _ =>
      right
      rcases ihc hΓ with hvc | ⟨⟨evc, mc, c'⟩, hsc⟩
      · obtain ⟨n, rfl⟩ := canonical_nat (hΓ ▸ htc) hvc
        cases n with
        | zero   => exact ⟨(none, mem, t), rfl⟩
        | succ k => exact ⟨(none, mem, f), rfl⟩
      · have hnvc := step_not_val hsc
        cases c with
        | lit _ => simp [isValBool] at hnvc
        | var _ | lam _ _ _ => simp [step] at hsc
        | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .ifz (.lit (oracle ch)) t f), rfl⟩
        | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
            exact ⟨(evc, mc, .ifz c' t f), by simp [step, hsc]⟩
  | @app _ f a _ _ εbody A _ htf hta ihf iha =>
      right
      rcases ihf hΓ with hvf | ⟨⟨evf, mf, f'⟩, hsf⟩
      · obtain ⟨body, rfl⟩ := canonical_fn (hΓ ▸ htf) hvf
        rcases iha hΓ with hva | ⟨⟨eva, ma, a'⟩, hsa⟩
        · exact ⟨(none, mem, subst0 a body), by simp [step, hva]⟩
        · have hnva := step_not_val hsa
          exact ⟨(eva, ma, .app (.lam A εbody body) a'), by simp [step, hnva, hsa]⟩
      · have hnvf := step_not_val hsf
        cases f with
        | lam _ _ _ => simp [isValBool] at hnvf
        | var _ | lit _ => simp [step] at hsf
        | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .app (.lit (oracle ch)) a), rfl⟩
        | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
            exact ⟨(evf, mf, .app f' a), by simp [step, hsf]⟩
  | @emit _ ch p _ htp ihp =>
      right
      rcases ihp hΓ with hvp | ⟨⟨evp, mp, p'⟩, hsp⟩
      · obtain ⟨n, rfl⟩ := canonical_nat (hΓ ▸ htp) hvp
        exact ⟨(some (.emit ch n), mem, .lit n), rfl⟩
      · have hnvp := step_not_val hsp
        cases p with
        | lit _ => simp [isValBool] at hnvp
        | var _ | lam _ _ _ => simp [step] at hsp
        | recv ch' => exact ⟨(some (.recv ch' (oracle ch')), mem, .emit ch (.lit (oracle ch'))), rfl⟩
        | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
            exact ⟨(evp, mp, .emit ch p'), by simp [step, hsp]⟩
  | @recv _ ch =>
      right
      exact ⟨(some (.recv ch (oracle ch)), mem, .lit (oracle ch)), rfl⟩
  | @loop _ n init body _ _ _ htn hti _ ihn ihi _ =>
      right
      rcases ihn hΓ with hvn | ⟨⟨evn, mn, n'⟩, hsn⟩
      · obtain ⟨k, rfl⟩ := canonical_nat (hΓ ▸ htn) hvn
        rcases ihi hΓ with hvi | ⟨⟨evi, mi, init'⟩, hsi⟩
        · obtain ⟨acc, rfl⟩ := canonical_nat (hΓ ▸ hti) hvi
          cases k with
          | zero   => exact ⟨(none, mem, .lit acc), rfl⟩
          | succ m => exact ⟨(none, mem, .loop (.lit m) (subst0 (.lit acc) body) body), rfl⟩
        · have hnvi := step_not_val hsi
          cases init with
          | lit _ => simp [isValBool] at hnvi
          | var _ | lam _ _ _ => simp [step] at hsi
          | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .loop (.lit k) (.lit (oracle ch)) body), by simp [step]⟩
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              exact ⟨(evi, mi, .loop (.lit k) init' body), by simp [step, hsi]⟩
      · have hnvn := step_not_val hsn
        cases n with
        | lit _ => simp [isValBool] at hnvn
        | var _ | lam _ _ _ => simp [step] at hsn
        | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .loop (.lit (oracle ch)) init body), rfl⟩
        | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
            exact ⟨(evn, mn, .loop n' init body), by simp [step, hsn]⟩
  | @load _ idx _ htidx ihidx =>
      right
      rcases ihidx hΓ with hvi | ⟨⟨evi, mi, idx'⟩, hsi⟩
      · obtain ⟨i, rfl⟩ := canonical_nat (hΓ ▸ htidx) hvi
        exact ⟨(none, mem, .lit (memRead mem i)), rfl⟩
      · have hnvi := step_not_val hsi
        cases idx with
        | lit _ => simp [isValBool] at hnvi
        | var _ | lam _ _ _ => simp [step] at hsi
        | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .load (.lit (oracle ch))), rfl⟩
        | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
            exact ⟨(evi, mi, .load idx'), by simp [step, hsi]⟩
  | @store _ idx val _ _ htidx htval ihidx ihval =>
      right
      rcases ihidx hΓ with hvi | ⟨⟨evi, mi, idx'⟩, hsi⟩
      · obtain ⟨i, rfl⟩ := canonical_nat (hΓ ▸ htidx) hvi
        rcases ihval hΓ with hvv | ⟨⟨evv, mv, val'⟩, hsv⟩
        · obtain ⟨v, rfl⟩ := canonical_nat (hΓ ▸ htval) hvv
          exact ⟨(none, memWrite mem i v, .lit v), rfl⟩
        · have hnvv := step_not_val hsv
          cases val with
          | lit _ => simp [isValBool] at hnvv
          | var _ | lam _ _ _ => simp [step] at hsv
          | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .store (.lit i) (.lit (oracle ch))), rfl⟩
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              exact ⟨(evv, mv, .store (.lit i) val'), by simp [step, hsv]⟩
      · have hnvi := step_not_val hsi
        cases idx with
        | lit _ => simp [isValBool] at hnvi
        | var _ | lam _ _ _ => simp [step] at hsi
        | recv ch => exact ⟨(some (.recv ch (oracle ch)), mem, .store (.lit (oracle ch)) val), rfl⟩
        | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
            exact ⟨(evi, mi, .store idx' val), by simp [step, hsi]⟩

/-- Theorem 3 (Progress): Every closed, well-typed K0 program is a value or can step. -/
theorem progress {oracle : Nat → Nat} {mem : Mem} {e : Expr} {ε : Eff} {T : Ty}
    (ht : HasType [] e ε T) :
    isValBool e = true ∨ ∃ r, step oracle mem e = some r :=
  progress_aux ht rfl

end K0
