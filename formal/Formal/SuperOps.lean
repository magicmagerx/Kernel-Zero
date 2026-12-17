import Formal.Preservation

namespace K0.SuperOps

/-- Branchless pure clamp: min(max(x, lo), hi) using saturating subtraction. -/
def mkClamp (x lo hi : Expr) : Expr :=
  let lo1 := shiftUp 1 0 lo
  let hi1 := shiftUp 1 0 hi
  let maxPart := Expr.app (Expr.lam .nat .pure (.add lo1 (.sub (.var 0) lo1))) x
  Expr.app (Expr.lam .nat .pure (.sub (.var 0) (.sub (.var 0) hi1))) maxPart

/-- Threshold gate: if x ≤ thresh then loVal else hiVal. -/
def mkThreshGate (x thresh hiVal loVal : Expr) : Expr :=
  .ifz (.sub x thresh) loVal hiVal

/-- Stateful accumulator: mem[slot] += delta, returns updated value. -/
def mkAccum (slot delta : Expr) : Expr :=
  .store slot (.add (.load slot) delta)

/-- Stateful bounded dot product: ∑_{i=0}^{count-1} mem[wBase + i] * mem[xBase + i],
    using scratchpad slot 254 as the index counter. -/
def mkDotLoop (count wBase xBase : Expr) : Expr :=
  let c1 := shiftUp 1 0 count
  let w2 := shiftUp 1 0 (shiftUp 1 0 wBase)
  let x2 := shiftUp 1 0 (shiftUp 1 0 xBase)
  let idxLoad := Expr.load (.lit 254)
  let prod := Expr.mul (.load (.add w2 idxLoad)) (.load (.add x2 idxLoad))
  let incIdx := Expr.store (.lit 254) (.add idxLoad (.lit 1))
  let stepBody :=
    Expr.app
      (Expr.lam .nat .state
        (Expr.app
          (Expr.lam .nat .state (.add (.var 2) (.var 1)))
          incIdx))
      prod
  Expr.app
    (Expr.lam .nat .state (.loop c1 (.lit 0) stepBody))
    (.store (.lit 254) (.lit 0))

-- ============================================================
-- Theorem 10: Super-Op Type & Effect Preservation (Zero `sorry`)
-- ============================================================

theorem mkClamp_pure {Γ : List Ty} {x lo hi : Expr}
    (hx : HasType Γ x .pure .nat)
    (hlo : HasType Γ lo .pure .nat)
    (hhi : HasType Γ hi .pure .nat) :
    HasType Γ (mkClamp x lo hi) .pure .nat := by
  unfold mkClamp
  have hlo1 : HasType (.nat :: Γ) (shiftUp 1 0 lo) .pure .nat :=
    shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := Γ) (U := .nat) hlo
  have hhi1 : HasType (.nat :: Γ) (shiftUp 1 0 hi) .pure .nat :=
    shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := Γ) (U := .nat) hhi
  have hmax : HasType Γ (Expr.app (Expr.lam .nat .pure (.add (shiftUp 1 0 lo) (.sub (.var 0) (shiftUp 1 0 lo)))) x) .pure .nat :=
    HasType.app
      (HasType.lam (HasType.add hlo1 (HasType.sub (HasType.var rfl) hlo1)) (EffLe.refl _))
      hx
  exact HasType.app
    (HasType.lam (HasType.sub (HasType.var rfl) (HasType.sub (HasType.var rfl) hhi1)) (EffLe.refl _))
    hmax

theorem mkThreshGate_pure {Γ : List Ty} {x thresh hiVal loVal : Expr}
    (hx : HasType Γ x .pure .nat)
    (ht : HasType Γ thresh .pure .nat)
    (hhi : HasType Γ hiVal .pure .nat)
    (hlo : HasType Γ loVal .pure .nat) :
    HasType Γ (mkThreshGate x thresh hiVal loVal) .pure .nat :=
  HasType.ifz (HasType.sub hx ht) hlo hhi

theorem mkAccum_state {Γ : List Ty} {slot delta : Expr}
    (hs : HasType Γ slot .pure .nat)
    (hd : HasType Γ delta .pure .nat) :
    HasType Γ (mkAccum slot delta) .state .nat :=
  HasType.store hs (HasType.add (HasType.load hs) hd)

theorem mkDotLoop_state {Γ : List Ty} {count wBase xBase : Expr}
    (hc : HasType Γ count .pure .nat)
    (hw : HasType Γ wBase .pure .nat)
    (hx : HasType Γ xBase .pure .nat) :
    HasType Γ (mkDotLoop count wBase xBase) .state .nat := by
  unfold mkDotLoop
  have hc1 : HasType (.nat :: Γ) (shiftUp 1 0 count) .pure .nat :=
    shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := Γ) (U := .nat) hc
  have hw1 : HasType (.nat :: Γ) (shiftUp 1 0 wBase) .pure .nat :=
    shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := Γ) (U := .nat) hw
  have hx1 : HasType (.nat :: Γ) (shiftUp 1 0 xBase) .pure .nat :=
    shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := Γ) (U := .nat) hx
  have hw2 : HasType (.nat :: .nat :: Γ) (shiftUp 1 0 (shiftUp 1 0 wBase)) .pure .nat :=
    shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := .nat :: Γ) (U := .nat) hw1
  have hx2 : HasType (.nat :: .nat :: Γ) (shiftUp 1 0 (shiftUp 1 0 xBase)) .pure .nat :=
    shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := .nat :: Γ) (U := .nat) hx1
  have hIdx : HasType (.nat :: .nat :: Γ) (Expr.load (.lit 254)) .state .nat :=
    HasType.load (HasType.lit 254)
  have hProd : HasType (.nat :: .nat :: Γ)
      (Expr.mul (.load (.add (shiftUp 1 0 (shiftUp 1 0 wBase)) (Expr.load (.lit 254))))
                (.load (.add (shiftUp 1 0 (shiftUp 1 0 xBase)) (Expr.load (.lit 254))))) .state .nat :=
    HasType.mul
      (HasType.load (HasType.add hw2 hIdx))
      (HasType.load (HasType.add hx2 hIdx))
  have hInc : HasType (.nat :: .nat :: .nat :: Γ)
      (Expr.store (.lit 254) (.add (Expr.load (.lit 254)) (.lit 1))) .state .nat :=
    HasType.store (HasType.lit 254) (HasType.add (HasType.load (HasType.lit 254)) (HasType.lit 1))
  have hStep : HasType (.nat :: .nat :: Γ)
      (Expr.app
        (Expr.lam .nat .state
          (Expr.app
            (Expr.lam .nat .state (.add (.var 2) (.var 1)))
            (Expr.store (.lit 254) (.add (Expr.load (.lit 254)) (.lit 1)))))
        (Expr.mul (.load (.add (shiftUp 1 0 (shiftUp 1 0 wBase)) (Expr.load (.lit 254))))
                  (.load (.add (shiftUp 1 0 (shiftUp 1 0 xBase)) (Expr.load (.lit 254)))))) .state .nat :=
    HasType.app
      (HasType.lam
        (HasType.app
          (HasType.lam
            (HasType.add (@HasType.var _ 2 .nat rfl) (@HasType.var _ 1 .nat rfl))
            (EffLe.pure_le .state))
          hInc)
        (EffLe.refl _))
      hProd
  have hLoop : HasType (.nat :: Γ)
      (Expr.loop (shiftUp 1 0 count) (.lit 0)
        (Expr.app
          (Expr.lam .nat .state
            (Expr.app
              (Expr.lam .nat .state (.add (.var 2) (.var 1)))
              (Expr.store (.lit 254) (.add (Expr.load (.lit 254)) (.lit 1)))))
          (Expr.mul (.load (.add (shiftUp 1 0 (shiftUp 1 0 wBase)) (Expr.load (.lit 254))))
                    (.load (.add (shiftUp 1 0 (shiftUp 1 0 xBase)) (Expr.load (.lit 254))))))) .state .nat :=
    HasType.loop hc1 (HasType.lit 0) hStep
  exact HasType.app
    (HasType.lam hLoop (EffLe.refl _))
    (HasType.store (HasType.lit 254) (HasType.lit 0))

end K0.SuperOps
