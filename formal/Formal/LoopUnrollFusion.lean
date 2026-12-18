/-
  Formal/LoopUnrollFusion.lean
  Theorem 16 (Kern0 v3.3): 4x Loop Unrolling with Scalar Epilogue (`unroll4_equiv`)
  and Zero-Guarded Downward `dec/jnz` Countdown Loop Equivalence (`countdown_equiv`).
  Zero Mathlib, zero `sorry`.
-/

namespace Formal

/-- Standard `n`-step loop iteration. -/
def iterN {α : Type} (f : α → α) : Nat → α → α
  | 0, s => s
  | n + 1, s => iterN f n (f s)

theorem iterN_add {α : Type} (f : α → α) (m n : Nat) (s : α) :
    iterN f (m + n) s = iterN f n (iterN f m s) := by
  induction m generalizing s with
  | zero =>
      simp [iterN]
  | succ m ih =>
      have h : (m + 1) + n = (m + n) + 1 := by omega
      rw [h]
      simp only [iterN]
      exact ih (f s)

theorem iterN_succ_outer {α : Type} (f : α → α) (n : Nat) (s : α) :
    iterN f (n + 1) s = f (iterN f n s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
      simp only [iterN]
      exact ih (f s)

theorem iterN_four_mul {α : Type} (f : α → α) (q : Nat) (s : α) :
    iterN (fun x => f (f (f (f x)))) q s = iterN f (4 * q) s := by
  induction q generalizing s with
  | zero =>
      simp [iterN]
  | succ q ih =>
      have h4 : 4 * (q + 1) = 4 * q + 4 := by omega
      rw [h4, iterN_add f (4 * q) 4 s, iterN_succ_outer, ← ih s]
      rfl

/-- 4x unrolled main loop (`q` quads) followed by scalar cleanup epilogue (`r` steps). -/
def iter4 {α : Type} (f : α → α) (q r : Nat) (s : α) : α :=
  iterN f r (iterN (fun x => f (f (f (f x)))) q s)

/--
  1. `unroll4_equiv`:
  Executing `n / 4` unrolled 4-step iterations followed by `n % 4` scalar cleanup
  iterations yields the exact same result as `iterN f n s` for every `n`
  (covering `n = 0, 1, 2, 3, 4, 5, ...`).
-/
theorem unroll4_equiv {α : Type} (f : α → α) (n : Nat) (s : α) :
    iter4 f (n / 4) (n % 4) s = iterN f n s := by
  unfold iter4
  rw [iterN_four_mul, ← iterN_add]
  have hdiv : 4 * (n / 4) + n % 4 = n := Nat.div_add_mod n 4
  rw [hdiv]

/-- Upward-indexed bounded loop from `i` to `n`. -/
def upLoop {α : Type} (f : α → α) (i n : Nat) (s : α) : α :=
  if h : i < n then
    upLoop f (i + 1) n (f s)
  else
    s
termination_by n - i

/-- Zero-guarded downward `dec/jnz` countdown loop. -/
def downLoop {α : Type} (f : α → α) : Nat → α → α
  | 0, s => s
  | rem + 1, s => downLoop f rem (f s)

theorem upLoop_eq_iterN_aux {α : Type} (f : α → α) (k i n : Nat) (s : α) (hk : n - i = k) :
    upLoop f i n s = iterN f k s := by
  induction k generalizing i s with
  | zero =>
      have hge : ¬ (i < n) := by omega
      unfold upLoop
      simp [hge, iterN]
  | succ k ih =>
      have hlt : i < n := by omega
      unfold upLoop
      simp only [hlt, ↓reduceDIte, iterN]
      exact ih (i + 1) (f s) (by omega)

theorem upLoop_eq_iterN {α : Type} (f : α → α) (i n : Nat) (s : α) :
    upLoop f i n s = iterN f (n - i) s :=
  upLoop_eq_iterN_aux f (n - i) i n s rfl

theorem downLoop_eq_iterN {α : Type} (f : α → α) (rem : Nat) (s : α) :
    downLoop f rem s = iterN f rem s := by
  induction rem generalizing s with
  | zero => rfl
  | succ rem ih =>
      simp only [downLoop, iterN]
      exact ih (f s)

/--
  2. `countdown_equiv`:
  A zero-guarded downward `dec/jnz` countdown loop of `n` iterations produces
  the exact same state as an upward-indexed loop `upLoop f 0 n s`.
-/
theorem countdown_equiv {α : Type} (f : α → α) (n : Nat) (s : α) :
    downLoop f n s = upLoop f 0 n s := by
  rw [downLoop_eq_iterN, upLoop_eq_iterN]
  simp

end Formal
