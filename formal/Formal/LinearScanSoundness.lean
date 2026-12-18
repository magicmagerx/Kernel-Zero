/-
  Formal/LinearScanSoundness.lean
  Theorem 17 (Kern0 v3.4): Linear-Scan Register Allocation Non-Interference
  and Range-Verified 32-Bit Operand Narrowing Soundness.
  Zero Mathlib, zero `sorry`.
-/

namespace Formal

/-- Abstract SSA virtual register state. -/
abbrev VState (VReg : Type) := VReg → UInt64

/-- Physical machine location state (register or stack slot). -/
abbrev PState (Loc : Type) := Loc → UInt64

def updateMap {α β : Type} [DecidableEq α] (m : α → β) (k : α) (v : β) : α → β :=
  fun x => if x = k then v else m x

/--
  1. `regalloc_interference_sound`:
  If `alloc : VReg → Loc` assigns distinct physical locations to every pair of
  simultaneously live virtual registers, then writing the result `val` of an SSA
  instruction to `alloc dst` preserves `σ_p (alloc v) = σ_v v` for every other
  live virtual register `v ∈ live` (`v ≠ dst`).
-/
theorem regalloc_interference_sound
    {VReg Loc : Type} [DecidableEq VReg] [DecidableEq Loc]
    (live : VReg → Prop)
    (alloc : VReg → Loc)
    (σ_v : VState VReg)
    (σ_p : PState Loc)
    (dst : VReg)
    (val : UInt64)
    (hdst_live : live dst)
    (hnoninterf : ∀ u v, u ≠ v → live u → live v → alloc u ≠ alloc v)
    (hagree : ∀ v, live v → σ_p (alloc v) = σ_v v) :
    ∀ v, live v → v ≠ dst →
      updateMap σ_p (alloc dst) val (alloc v) = updateMap σ_v dst val v := by
  intro v hv hne
  have hloc_ne : alloc v ≠ alloc dst := hnoninterf v dst hne hv hdst_live
  simp only [updateMap, hloc_ne, hne]
  exact hagree v hv

/--
  2. `narrow32_sound`:
  Range-verified 32-bit operand narrowing soundness for unsigned arithmetic:
  - Bitwise `&`, `|`, `^`, unsigned division `/`, and remainder `%` on inputs `< 2^32`
    produce results `< 2^32 < 2^64` (bit-identical in 32-bit and 64-bit arithmetic).
  - Addition `x + y` and multiplication `x * y` are bit-identical in 32-bit and 64-bit
    arithmetic whenever the proven upper bound satisfies `res < 2^32`.
-/
theorem narrow32_sound (x y : Nat) (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    ((x &&& y) % 2 ^ 32 = (x &&& y) % 2 ^ 64) ∧
    ((x ||| y) % 2 ^ 32 = (x ||| y) % 2 ^ 64) ∧
    ((x ^^^ y) % 2 ^ 32 = (x ^^^ y) % 2 ^ 64) ∧
    ((x / y) % 2 ^ 32 = (x / y) % 2 ^ 64) ∧
    ((x % y) % 2 ^ 32 = (x % y) % 2 ^ 64) ∧
    ((x + y < 2 ^ 32 → (x + y) % 2 ^ 32 = (x + y) % 2 ^ 64)) ∧
    ((x * y < 2 ^ 32 → (x * y) % 2 ^ 32 = (x * y) % 2 ^ 64)) := by
  have h32_64 : (2 ^ 32 : Nat) < 2 ^ 64 := by decide
  have hdiv : x / y < 2 ^ 32 := Nat.lt_of_le_of_lt (Nat.div_le_self x y) hx
  have hmod : x % y < 2 ^ 32 := by
    by_cases hy0 : y = 0
    · subst hy0
      simpa using hx
    · exact Nat.lt_trans (Nat.mod_lt x (Nat.pos_of_ne_zero hy0)) hy
  have hand : (x &&& y) < 2 ^ 32 := by
    exact Nat.lt_of_le_of_lt Nat.and_le_left hx
  have hor : (x ||| y) < 2 ^ 32 := Nat.or_lt_two_pow hx hy
  have hxor : (x ^^^ y) < 2 ^ 32 := Nat.xor_lt_two_pow hx hy
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [Nat.mod_eq_of_lt hand, Nat.mod_eq_of_lt (Nat.lt_trans hand h32_64)]
  · rw [Nat.mod_eq_of_lt hor, Nat.mod_eq_of_lt (Nat.lt_trans hor h32_64)]
  · rw [Nat.mod_eq_of_lt hxor, Nat.mod_eq_of_lt (Nat.lt_trans hxor h32_64)]
  · rw [Nat.mod_eq_of_lt hdiv, Nat.mod_eq_of_lt (Nat.lt_trans hdiv h32_64)]
  · rw [Nat.mod_eq_of_lt hmod, Nat.mod_eq_of_lt (Nat.lt_trans hmod h32_64)]
  · intro hadd
    rw [Nat.mod_eq_of_lt hadd, Nat.mod_eq_of_lt (Nat.lt_trans hadd h32_64)]
  · intro hmul
    rw [Nat.mod_eq_of_lt hmul, Nat.mod_eq_of_lt (Nat.lt_trans hmul h32_64)]

end Formal
