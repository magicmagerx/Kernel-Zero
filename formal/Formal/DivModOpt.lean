/-
  Formal/DivModOpt.lean
  Theorem 14 (K0 v2.9): Total Unsigned Div/Mod, Power-of-Two Shift Reduction,
  and Closed-Form Scalar Evolution (SCEV) for Pure Linear Additive Loops.
  Zero Mathlib, zero `sorry`.
-/

namespace Formal

def a0_udiv (a b : Nat) : Nat :=
  if b = 0 then 0 else a / b

def a0_umod (a b : Nat) : Nat :=
  if b = 0 then 0 else a % b

theorem udiv_umod_total_identity (a : Nat) :
    (∀ b, b > 0 → (a0_udiv a b) * b + (a0_umod a b) = a) ∧
    (a0_udiv a 0 = 0 ∧ a0_umod a 0 = 0) := by
  constructor
  · intro b hb
    have hne : b ≠ 0 := Nat.ne_of_gt hb
    simp [a0_udiv, a0_umod, hne]
    rw [Nat.mul_comm]
    exact Nat.div_add_mod a b
  · simp [a0_udiv, a0_umod]

theorem udiv_pow2_shift_eq (a k : Nat) :
    a0_udiv a (2 ^ k) = a >>> k := by
  simp [a0_udiv, Nat.shiftRight_eq_div_pow]

def iterate_add : Nat → Nat → Nat → Nat
  | 0, acc, _ => acc
  | n + 1, acc, step => iterate_add n (acc + step) step

theorem scev_linear_loop_eq (n acc step : Nat) :
    iterate_add n acc step = acc + n * step := by
  induction n generalizing acc with
  | zero =>
      simp [iterate_add]
  | succ n ih =>
      simp only [iterate_add]
      rw [ih (acc + step)]
      rw [Nat.succ_mul]
      omega

end Formal
