import Formal.Semantics

namespace K0.Fusion

/-- Partitioned multi-agent memory address: agent `aid` owns `[aid*256 .. aid*256 + 255]`. -/
def sliceAddr (aid idx : Nat) : Nat := aid * 256 + (idx % 256)

def multiRead (mm : Nat → Nat) (aid idx : Nat) : Nat :=
  mm (sliceAddr aid idx)

def multiWrite (mm : Nat → Nat) (aid idx v : Nat) : Nat → Nat :=
  fun addr => if addr == sliceAddr aid idx then v else mm addr

theorem sliceAddr_ne_of_ne {a₁ a₂ i₁ i₂ : Nat} (h : a₁ ≠ a₂) :
    sliceAddr a₁ i₁ ≠ sliceAddr a₂ i₂ := by
  unfold sliceAddr
  have h1 : i₁ % 256 < 256 := Nat.mod_lt _ (by decide)
  have h2 : i₂ % 256 < 256 := Nat.mod_lt _ (by decide)
  omega

/-- Theorem 8 (Disjoint-Memory Fusion Soundness): writing to agent `a₁` never affects `a₂ ≠ a₁`. -/
theorem disjoint_mem_isolation (mm : Nat → Nat) {a₁ a₂ i₁ i₂ v : Nat} (h : a₁ ≠ a₂) :
    multiRead (multiWrite mm a₁ i₁ v) a₂ i₂ = multiRead mm a₂ i₂ := by
  unfold multiRead multiWrite
  have hne : sliceAddr a₂ i₂ ≠ sliceAddr a₁ i₁ := sliceAddr_ne_of_ne (Ne.symm h)
  simp [hne]

/-- Lifted operational step for Agent `aid` operating on its private slice of `MultiMem`. -/
def stepAgent (aid : Nat) (oracle : Nat → Nat) (mm : Nat → Nat) (e : Expr) :
    Option (Option Event × (Nat → Nat) × Expr) :=
  match step oracle (fun i => multiRead mm aid i) e with
  | none => none
  | some (ev, mem', e') =>
      some (ev, fun addr => if addr / 256 == aid then mem' (addr % 256) else mm addr, e')

theorem sliceAddr_div (aid idx : Nat) : sliceAddr aid idx / 256 = aid := by
  unfold sliceAddr
  have hmod : idx % 256 < 256 := Nat.mod_lt _ (by decide)
  omega

/-- Any single execution step of Agent `a₁` preserves all scratchpad slots of Agent `a₂ ≠ a₁`. -/
theorem stepAgent_isolates_other_agents {a₁ a₂ i : Nat} {oracle : Nat → Nat}
    {mm mm' : Nat → Nat} {e e' : Expr} {ev : Option Event}
    (h : a₁ ≠ a₂)
    (hs : stepAgent a₁ oracle mm e = some (ev, mm', e')) :
    multiRead mm' a₂ i = multiRead mm a₂ i := by
  unfold stepAgent at hs
  cases hstep : step oracle (fun k => multiRead mm a₁ k) e with
  | none => rw [hstep] at hs; contradiction
  | some res =>
      rw [hstep] at hs
      simp only [Option.some.injEq, Prod.mk.injEq] at hs
      rcases hs with ⟨_, rfl, _⟩
      unfold multiRead
      have hdiv : sliceAddr a₂ i / 256 = a₂ := sliceAddr_div a₂ i
      have hne : (sliceAddr a₂ i / 256 == a₁) = false := by
        rw [hdiv]
        exact beq_false_of_ne (Ne.symm h)
      simp [hne]

end K0.Fusion
