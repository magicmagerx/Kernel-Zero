/-
  Formal/RegAllocMem2Reg.lean
  Theorem 15 (K0 v3.0): Mem2Reg Scratchpad Promotion, Pure CSE, and LICM Soundness.
  Zero Mathlib, zero `sorry`.
-/

namespace Formal

/-- Memory scratchpad modeled as a total function from slot index to Nat. -/
abbrev Mem := Nat → Nat

def memWrite (m : Mem) (k v : Nat) : Mem :=
  fun i => if i = k then v else m i

theorem memWrite_self (m : Mem) (k : Nat) :
    memWrite m k (m k) = m := by
  funext i
  by_cases h : i = k
  · simp [memWrite, h]
  · simp [memWrite, h]

theorem memWrite_overwrite (m : Mem) (k v1 v2 : Nat) :
    memWrite (memWrite m k v1) k v2 = memWrite m k v2 := by
  funext i
  by_cases h : i = k
  · simp [memWrite, h]
  · simp [memWrite, h]

/-- Unpromoted bounded loop: reads and writes `mem[k]` on every iteration. -/
def loopMem (n k : Nat) (step : Nat → Nat) (m : Mem) : Mem :=
  match n with
  | 0 => m
  | n + 1 => loopMem n k step (memWrite m k (step (m k)))

/-- Promoted bounded loop: operates purely in register `r`. -/
def loopReg (n : Nat) (r : Nat) (step : Nat → Nat) : Nat :=
  match n with
  | 0 => r
  | n + 1 => loopReg n (step r) step

/--
  1. `mem2reg_slot_equiv`:
  Loading `m k` into register `r`, iterating `loopReg n r step`, and storing
  the final register back to `mem[k]` produces the exact same memory state
  as reading and writing `mem[k]` on every iteration.
-/
theorem mem2reg_slot_equiv (n k : Nat) (step : Nat → Nat) (m : Mem) :
    loopMem n k step m = memWrite m k (loopReg n (m k) step) := by
  induction n generalizing m with
  | zero =>
      simp [loopMem, loopReg, memWrite_self]
  | succ n ih =>
      simp only [loopMem, loopReg]
      rw [ih (memWrite m k (step (m k)))]
      have hread : memWrite m k (step (m k)) k = step (m k) := by
        simp [memWrite]
      rw [hread, memWrite_overwrite]

/--
  2. `cse_pure_equiv`:
  Common Subexpression Elimination — evaluating a pure subexpression `e` once
  into a bound register/variable and reusing it across `f x x` produces the
  exact same result as evaluating `e` twice in `f e e`.
-/
theorem cse_pure_equiv {α β : Type} (e : α) (f : α → α → β) :
    (let x := e; f x x) = f e e := rfl

/-- Bounded `n`-step loop accumulator with a loop-invariant value `inv`. -/
def iterateInv (n : Nat) (acc : α) (step : α → β → α) (inv : β) : α :=
  match n with
  | 0 => acc
  | n + 1 => iterateInv n (step acc inv) step inv

/--
  3. `licm_invariant_equiv`:
  Hoisting a loop-invariant pure expression `inv` out of a bounded `n`-step
  loop via `let v := inv` preserves exact loop semantics.
-/
theorem licm_invariant_equiv {α β : Type} (n : Nat) (acc : α) (step : α → β → α) (inv : β) :
    (let v := inv; iterateInv n acc step v) = iterateInv n acc step inv := rfl

end Formal
