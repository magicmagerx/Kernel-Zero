import Formal.Semantics

namespace K0

-- ============================================================
-- Effect Lattice Lemmas (1-line rank-based proofs)
-- ============================================================

theorem EffLe.refl (a : Eff) : EffLe a a := Nat.le_refl _

theorem EffLe.trans {a b c : Eff} (h₁ : EffLe a b) (h₂ : EffLe b c) : EffLe a c :=
  Nat.le_trans h₁ h₂

theorem EffLe.join_mono {a₁ a₂ b₁ b₂ : Eff}
    (ha : EffLe a₁ a₂) (hb : EffLe b₁ b₂) :
    EffLe (Eff.join a₁ b₁) (Eff.join a₂ b₂) := by
  cases a₁ <;> cases a₂ <;> cases b₁ <;> cases b₂ <;> simp [EffLe, Eff.join, Eff.rank] at ha hb ⊢ <;> omega

theorem EffLe.join_left (a b : Eff) : EffLe a (Eff.join a b) := by
  cases a <;> cases b <;> simp [EffLe, Eff.join, Eff.rank]

theorem EffLe.join_right (a b : Eff) : EffLe b (Eff.join a b) := by
  cases a <;> cases b <;> simp [EffLe, Eff.join, Eff.rank]

theorem EffLe.pure_le (a : Eff) : EffLe .pure a := by
  cases a <;> simp [EffLe, Eff.rank]

theorem EffLe.le_agent (a : Eff) : EffLe a .agent := by
  cases a <;> simp [EffLe, Eff.rank]

theorem Eff.join_idem (e : Eff) : Eff.join e e = e := by
  cases e <;> rfl

theorem val_is_pure {Γ : List Ty} {v : Expr} {ε : Eff} {T : Ty}
    (ht : HasType Γ v ε T) (hv : isValBool v = true) : ε = .pure := by
  cases ht <;> simp [isValBool] at hv ⊢

-- ============================================================
-- List Lookup Helpers for De Bruijn Shifting & Substitution
-- ============================================================

theorem getElem?_insert_lt {α : Type} (Γ₁ Γ₂ : List α) (U : α) {i : Nat}
    (h : i < Γ₁.length) :
    (Γ₁ ++ U :: Γ₂)[i]? = (Γ₁ ++ Γ₂)[i]? := by
  rw [List.getElem?_append_left h, List.getElem?_append_left h]

theorem getElem?_insert_ge {α : Type} (Γ₁ Γ₂ : List α) (U : α) {i : Nat}
    (h : i ≥ Γ₁.length) :
    (Γ₁ ++ U :: Γ₂)[i + 1]? = (Γ₁ ++ Γ₂)[i]? := by
  have h1 : Γ₁.length ≤ i + 1 := by omega
  rw [List.getElem?_append_right h1, List.getElem?_append_right h]
  have hidx : i + 1 - Γ₁.length = (i - Γ₁.length) + 1 := by omega
  rw [hidx]
  rfl

theorem getElem?_insert_eq {α : Type} (Γ₁ Γ₂ : List α) (U : α) :
    (Γ₁ ++ U :: Γ₂)[Γ₁.length]? = some U := by
  rw [List.getElem?_append_right (Nat.le_refl _)]
  simp

theorem getElem?_remove_gt {α : Type} (Γ₁ Γ₂ : List α) (U : α) {i : Nat}
    (h : i > Γ₁.length) :
    (Γ₁ ++ Γ₂)[i - 1]? = (Γ₁ ++ U :: Γ₂)[i]? := by
  have h1 : Γ₁.length ≤ i - 1 := by omega
  have h2 : Γ₁.length ≤ i := by omega
  rw [List.getElem?_append_right h1, List.getElem?_append_right h2]
  have hidx : i - Γ₁.length = (i - 1 - Γ₁.length) + 1 := by omega
  rw [hidx]
  rfl

-- ============================================================
-- Weakening & Capture-Avoiding Substitution
-- ============================================================

theorem shiftUp_one_preserves_type_aux {Γ : List Ty} {e : Expr} {ε : Eff} {T : Ty}
    (ht : HasType Γ e ε T) :
    ∀ {Γ₁ Γ₂ : List Ty} (U : Ty), Γ = Γ₁ ++ Γ₂ →
      HasType (Γ₁ ++ U :: Γ₂) (shiftUp 1 Γ₁.length e) ε T := by
  induction ht with
  | @var Γ i T hlookup =>
      intro Γ₁ Γ₂ U hΓ
      subst hΓ
      unfold shiftUp
      split
      · next hge =>
          apply HasType.var
          rw [getElem?_insert_ge Γ₁ Γ₂ U hge]
          exact hlookup
      · next hlt =>
          have hlt' : i < Γ₁.length := by omega
          apply HasType.var
          rw [getElem?_insert_lt Γ₁ Γ₂ U hlt']
          exact hlookup
  | lit n => intro _ _ _ _; exact HasType.lit n
  | @bin _ op _ _ _ _ _ _ ih₁ ih₂ => intro Γ₁ Γ₂ U hΓ; exact HasType.bin op (ih₁ U hΓ) (ih₂ U hΓ)
  | @ifz _ _ _ _ _ _ _ _ _ _ _ ihc iht ihf =>
      intro Γ₁ Γ₂ U hΓ; exact HasType.ifz (ihc U hΓ) (iht U hΓ) (ihf U hΓ)
  | @lam _ A _ _ _ _ _ hle ih =>
      intro Γ₁ Γ₂ U hΓ
      subst hΓ
      exact HasType.lam (ih (Γ₁ := A :: Γ₁) (Γ₂ := Γ₂) U rfl) hle
  | @app _ _ _ _ _ _ _ _ _ _ ihf iha =>
      intro Γ₁ Γ₂ U hΓ; exact HasType.app (ihf U hΓ) (iha U hΓ)
  | @emit _ _ _ _ _ ihe => intro Γ₁ Γ₂ U hΓ; exact HasType.emit (ihe U hΓ)
  | recv ch => intro _ _ _ _; exact HasType.recv ch
  | @loop _ _ _ _ _ _ _ _ _ _ ihn ihi ihb =>
      intro Γ₁ Γ₂ U hΓ
      subst hΓ
      exact HasType.loop (ihn U rfl) (ihi U rfl) (ihb (Γ₁ := .nat :: Γ₁) (Γ₂ := Γ₂) U rfl)
  | @load _ _ _ _ ih => intro Γ₁ Γ₂ U hΓ; exact HasType.load (ih U hΓ)
  | @store _ _ _ _ _ _ _ ih₁ ih₂ => intro Γ₁ Γ₂ U hΓ; exact HasType.store (ih₁ U hΓ) (ih₂ U hΓ)

theorem shiftUp_one_preserves_type {Γ₁ Γ₂ : List Ty} {e : Expr} {ε : Eff} {U T : Ty}
    (ht : HasType (Γ₁ ++ Γ₂) e ε T) :
    HasType (Γ₁ ++ U :: Γ₂) (shiftUp 1 Γ₁.length e) ε T :=
  shiftUp_one_preserves_type_aux ht U rfl

theorem subst_preserves_type_aux {Γ : List Ty} {e : Expr} {ε : Eff} {T : Ty}
    (ht : HasType Γ e ε T) :
    ∀ {Γ₁ Γ₂ : List Ty} {s : Expr} {U : Ty},
      Γ = Γ₁ ++ U :: Γ₂ →
      HasType (Γ₁ ++ Γ₂) s .pure U →
      HasType (Γ₁ ++ Γ₂) (subst Γ₁.length s e) ε T := by
  induction ht with
  | @var Γ i T hlookup =>
      intro Γ₁ Γ₂ s U hΓ hs
      subst hΓ
      unfold subst
      by_cases heq : i = Γ₁.length
      · subst heq
        simp only [beq_self_eq_true, ↓reduceIte]
        rw [getElem?_insert_eq] at hlookup
        cases hlookup
        exact hs
      · have hbeq : (i == Γ₁.length) = false := beq_false_of_ne heq
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
        split
        · next hgt =>
            apply HasType.var
            rw [getElem?_remove_gt Γ₁ Γ₂ U hgt]
            exact hlookup
        · next hle =>
            have hlt : i < Γ₁.length := by omega
            apply HasType.var
            rw [← getElem?_insert_lt Γ₁ Γ₂ U hlt]
            exact hlookup
  | lit n => intro _ _ _ _ _ _; exact HasType.lit n
  | @bin _ op _ _ _ _ _ _ ih₁ ih₂ => intro Γ₁ Γ₂ s U hΓ hs; exact HasType.bin op (ih₁ hΓ hs) (ih₂ hΓ hs)
  | @ifz _ _ _ _ _ _ _ _ _ _ _ ihc iht ihf =>
      intro Γ₁ Γ₂ s U hΓ hs; exact HasType.ifz (ihc hΓ hs) (iht hΓ hs) (ihf hΓ hs)
  | @lam _ A _ _ _ _ _ hle ih =>
      intro Γ₁ Γ₂ s U hΓ hs
      subst hΓ
      have hs' : HasType ((A :: Γ₁) ++ Γ₂) (shiftUp 1 0 s) .pure U :=
        shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := Γ₁ ++ Γ₂) (U := A) hs
      exact HasType.lam (ih (Γ₁ := A :: Γ₁) (Γ₂ := Γ₂) rfl hs') hle
  | @app _ _ _ _ _ _ _ _ _ _ ihf iha =>
      intro Γ₁ Γ₂ s U hΓ hs; exact HasType.app (ihf hΓ hs) (iha hΓ hs)
  | @emit _ _ _ _ _ ihe => intro Γ₁ Γ₂ s U hΓ hs; exact HasType.emit (ihe hΓ hs)
  | recv ch => intro _ _ _ _ _ _; exact HasType.recv ch
  | @loop _ _ _ _ _ _ _ _ _ _ ihn ihi ihb =>
      intro Γ₁ Γ₂ s U hΓ hs
      subst hΓ
      have hs' : HasType ((.nat :: Γ₁) ++ Γ₂) (shiftUp 1 0 s) .pure U :=
        shiftUp_one_preserves_type (Γ₁ := []) (Γ₂ := Γ₁ ++ Γ₂) (U := .nat) hs
      exact HasType.loop (ihn rfl hs) (ihi rfl hs) (ihb (Γ₁ := .nat :: Γ₁) (Γ₂ := Γ₂) rfl hs')
  | @load _ _ _ _ ih => intro Γ₁ Γ₂ s U hΓ hs; exact HasType.load (ih hΓ hs)
  | @store _ _ _ _ _ _ _ ih₁ ih₂ =>
      intro Γ₁ Γ₂ s U hΓ hs; exact HasType.store (ih₁ hΓ hs) (ih₂ hΓ hs)

theorem subst0_preserves_type {body s : Expr} {ε : Eff} {U T : Ty}
    (hbody : HasType [U] body ε T)
    (hs : HasType [] s .pure U) :
    HasType [] (subst0 s body) ε T :=
  subst_preserves_type_aux (Γ₁ := []) (Γ₂ := []) hbody rfl hs

-- ============================================================
-- Theorem 4: Effect-Monotonic Preservation (Subject Reduction)
-- ============================================================

theorem preservation_aux {oracle : Nat → Nat} {mem mem' : Mem} {Γ : List Ty}
    {e e' : Expr} {ε : Eff} {T : Ty} {ev : Option Event}
    (ht : HasType Γ e ε T) (hΓ : Γ = []) (hs : step oracle mem e = some (ev, mem', e')) :
    ∃ ε', HasType [] e' ε' T ∧ EffLe ε' ε := by
  induction ht generalizing mem mem' ev e' with
  | var h => subst hΓ; simp at h
  | lit _ => simp [step] at hs
  | lam _ _ => simp [step] at hs
  | @bin Γ op e₁ e₂ ε₁ ε₂ ht₁ ht₂ ih₁ ih₂ =>
      subst hΓ
      cases e₁ with
      | lit n =>
          cases e₂ with
          | lit m =>
              simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
              exact ⟨.pure, HasType.lit (op.eval n m), EffLe.pure_le _⟩
          | var _ | lam _ _ _ => simp [step] at hs
          | recv ch =>
              simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
              cases ht₂
              exact ⟨Eff.join ε₁ .pure, HasType.bin op ht₁ (HasType.lit _), EffLe.join_mono (EffLe.refl _) (EffLe.pure_le _)⟩
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              simp [step] at hs
              split at hs
              · next ev₂ m₂ e₂' hs₂ =>
                  simp at hs; rcases hs with ⟨_, _, rfl⟩
                  obtain ⟨ε₂', ht₂', hle₂⟩ := ih₂ rfl hs₂
                  exact ⟨Eff.join ε₁ ε₂', HasType.bin op ht₁ ht₂', EffLe.join_mono (EffLe.refl _) hle₂⟩
              · contradiction
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch =>
          simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
          cases ht₁
          exact ⟨Eff.join .pure ε₂, HasType.bin op (HasType.lit _) ht₂, EffLe.join_mono (EffLe.pure_le _) (EffLe.refl _)⟩
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next ev₁ m₁ e₁' hs₁ =>
              simp at hs; rcases hs with ⟨_, _, rfl⟩
              obtain ⟨ε₁', ht₁', hle₁⟩ := ih₁ rfl hs₁
              exact ⟨Eff.join ε₁' ε₂, HasType.bin op ht₁' ht₂, EffLe.join_mono hle₁ (EffLe.refl _)⟩
          · contradiction
  | @ifz Γ c t f εc εt εf T htc htt htf ihc _ _ =>
      subst hΓ
      cases c with
      | lit n =>
          cases n with
          | zero =>
              simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
              exact ⟨εt, htt, EffLe.trans (EffLe.join_left εt εf) (EffLe.join_right εc _)⟩
          | succ k =>
              simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
              exact ⟨εf, htf, EffLe.trans (EffLe.join_right εt εf) (EffLe.join_right εc _)⟩
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch =>
          simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
          cases htc
          exact ⟨Eff.join .pure (Eff.join εt εf), HasType.ifz (HasType.lit _) htt htf, EffLe.join_mono (EffLe.pure_le _) (EffLe.refl _)⟩
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evc mc c' hsc =>
              simp at hs; rcases hs with ⟨_, _, rfl⟩
              obtain ⟨εc', htc', hlec⟩ := ihc rfl hsc
              exact ⟨Eff.join εc' (Eff.join εt εf),
                     HasType.ifz htc' htt htf,
                     EffLe.join_mono hlec (EffLe.refl _)⟩
          · contradiction
  | @app Γ f a εf εa εbody A B htf hta ihf iha =>
      subst hΓ
      cases f with
      | lam A' ε' body =>
          cases htf with
          | lam hbody hle_body =>
              simp [step] at hs
              split at hs
              · next hva =>
                  simp at hs; rcases hs with ⟨_, _, rfl⟩
                  have hεa : εa = .pure := val_is_pure hta hva
                  subst hεa
                  have hsub := subst0_preserves_type hbody hta
                  exact ⟨_, hsub, EffLe.trans hle_body
                    (EffLe.trans (EffLe.join_right .pure _) (EffLe.join_right .pure _))⟩
              · split at hs
                · next eva ma a' hsa =>
                    simp at hs; rcases hs with ⟨_, _, rfl⟩
                    obtain ⟨εa', hta', hlea⟩ := iha rfl hsa
                    exact ⟨Eff.join .pure (Eff.join εa' εbody),
                           HasType.app (HasType.lam hbody hle_body) hta',
                           EffLe.join_mono (EffLe.refl _) (EffLe.join_mono hlea (EffLe.refl _))⟩
                · contradiction
      | var _ | lit _ => simp [step] at hs
      | recv _ => cases htf
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evf mf f' hsf =>
              simp at hs; rcases hs with ⟨_, _, rfl⟩
              obtain ⟨εf', htf', hlef⟩ := ihf rfl hsf
              exact ⟨Eff.join εf' (Eff.join εa εbody),
                     HasType.app htf' hta,
                     EffLe.join_mono hlef (EffLe.refl _)⟩
          · contradiction
  | @emit Γ ch p εp htp ihp =>
      subst hΓ
      cases p with
      | lit n =>
          simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
          exact ⟨.pure, HasType.lit n, EffLe.pure_le _⟩
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch' =>
          simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
          exact ⟨.agent, HasType.emit (HasType.lit _), EffLe.refl .agent⟩
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evp mp p' hsp =>
              simp at hs; rcases hs with ⟨_, _, rfl⟩
              obtain ⟨εp', htp', _⟩ := ihp rfl hsp
              exact ⟨.agent, HasType.emit htp', EffLe.refl .agent⟩
          · contradiction
  | @recv Γ ch =>
      subst hΓ
      simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
      exact ⟨.pure, HasType.lit (oracle ch), EffLe.pure_le _⟩
  | @loop Γ n init body εn εi εb htn hti htb ihn ihi _ =>
      subst hΓ
      cases n with
      | lit k =>
          cases init with
          | lit acc =>
              cases k with
              | zero =>
                  simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
                  exact ⟨.pure, HasType.lit acc, EffLe.pure_le _⟩
              | succ m =>
                  simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
                  have hsub := subst0_preserves_type htb (HasType.lit acc)
                  refine ⟨Eff.join .pure (Eff.join εb εb),
                          HasType.loop (HasType.lit m) hsub htb, ?_⟩
                  rw [Eff.join_idem]
                  have hpe : Eff.join .pure εb = εb := by cases εb <;> rfl
                  rw [hpe]
                  exact EffLe.trans (EffLe.join_right εi εb) (EffLe.join_right εn _)
          | var _ | lam _ _ _ => simp [step] at hs
          | recv ch =>
              simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
              cases hti
              exact ⟨Eff.join εn (Eff.join .pure εb), HasType.loop htn (HasType.lit _) htb, EffLe.join_mono (EffLe.refl _) (EffLe.join_mono (EffLe.pure_le _) (EffLe.refl _))⟩
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              simp [step] at hs
              split at hs
              · next evi mi init' hsi =>
                  simp at hs; rcases hs with ⟨_, _, rfl⟩
                  obtain ⟨εi', hti', hlei⟩ := ihi rfl hsi
                  exact ⟨Eff.join εn (Eff.join εi' εb),
                         HasType.loop htn hti' htb,
                         EffLe.join_mono (EffLe.refl _) (EffLe.join_mono hlei (EffLe.refl _))⟩
              · contradiction
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch =>
          simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
          cases htn
          exact ⟨Eff.join .pure (Eff.join εi εb), HasType.loop (HasType.lit _) hti htb, EffLe.join_mono (EffLe.pure_le _) (EffLe.refl _)⟩
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evn mn n' hsn =>
              simp at hs; rcases hs with ⟨_, _, rfl⟩
              obtain ⟨εn', htn', hlen⟩ := ihn rfl hsn
              exact ⟨Eff.join εn' (Eff.join εi εb),
                     HasType.loop htn' hti htb,
                     EffLe.join_mono hlen (EffLe.refl _)⟩
          · contradiction
  | @load Γ idx εi htidx ihidx =>
      subst hΓ
      cases idx with
      | lit i =>
          simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
          exact ⟨.pure, HasType.lit (memRead mem i), EffLe.pure_le _⟩
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch =>
          simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
          cases htidx
          exact ⟨Eff.join .pure .state, HasType.load (HasType.lit _), EffLe.join_mono (EffLe.pure_le _) (EffLe.refl _)⟩
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evi mi idx' hsi =>
              simp at hs; rcases hs with ⟨_, _, rfl⟩
              obtain ⟨εi', hti', hlei⟩ := ihidx rfl hsi
              exact ⟨Eff.join εi' .state, HasType.load hti', EffLe.join_mono hlei (EffLe.refl _)⟩
          · contradiction
  | @store Γ idx val ε₁ ε₂ htidx htval ihidx ihval =>
      subst hΓ
      cases idx with
      | lit i =>
          cases val with
          | lit v =>
              simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
              exact ⟨.pure, HasType.lit v, EffLe.pure_le _⟩
          | var _ | lam _ _ _ => simp [step] at hs
          | recv ch =>
              simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
              cases htval
              exact ⟨Eff.join ε₁ (Eff.join .pure .state), HasType.store htidx (HasType.lit _), EffLe.join_mono (EffLe.refl _) (EffLe.join_mono (EffLe.pure_le _) (EffLe.refl _))⟩
          | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
              simp [step] at hs
              split at hs
              · next evv mv val' hsv =>
                  simp at hs; rcases hs with ⟨_, _, rfl⟩
                  obtain ⟨ε₂', htv', hle₂⟩ := ihval rfl hsv
                  exact ⟨Eff.join ε₁ (Eff.join ε₂' .state),
                         HasType.store htidx htv',
                         EffLe.join_mono (EffLe.refl _) (EffLe.join_mono hle₂ (EffLe.refl _))⟩
              · contradiction
      | var _ | lam _ _ _ => simp [step] at hs
      | recv ch =>
          simp [step] at hs; rcases hs with ⟨_, _, rfl⟩
          cases htidx
          exact ⟨Eff.join .pure (Eff.join ε₂ .state), HasType.store (HasType.lit _) htval, EffLe.join_mono (EffLe.pure_le _) (EffLe.refl _)⟩
      | bin _ _ _ | ifz _ _ _ | app _ _ | emit _ _ | loop _ _ _ | load _ | store _ _ =>
          simp [step] at hs
          split at hs
          · next evi mi idx' hsi =>
              simp at hs; rcases hs with ⟨_, _, rfl⟩
              obtain ⟨ε₁', hti', hle₁⟩ := ihidx rfl hsi
              exact ⟨Eff.join ε₁' (Eff.join ε₂ .state),
                     HasType.store hti' htval,
                     EffLe.join_mono hle₁ (EffLe.refl _)⟩
          · contradiction

theorem preservation {oracle : Nat → Nat} {mem mem' : Mem} {e e' : Expr} {ε : Eff} {T : Ty}
    {ev : Option Event}
    (ht : HasType [] e ε T) (hs : step oracle mem e = some (ev, mem', e')) :
    ∃ ε', HasType [] e' ε' T ∧ EffLe ε' ε :=
  preservation_aux ht rfl hs

-- ============================================================
-- Theorem 6: End-to-End Multi-Step I/O Isolation (Pure & State)
-- ============================================================

theorem eval_state_no_events_aux (oracle : Nat → Nat) (fuel : Nat) :
    ∀ {e : Expr} {ε : Eff} {T : Ty} (mem : Mem) (log : List Event) (steps : Nat),
      HasType [] e ε T →
      EffLe ε .state →
      (eval fuel e oracle mem log steps).2.1 = log.reverse := by
  induction fuel with
  | zero =>
      intro e ε T mem log steps _ _
      rfl
  | succ fuel' ih =>
      intro e ε T mem log steps ht hle
      unfold eval
      cases hstep : step oracle mem e with
      | none => rfl
      | some res =>
          rcases res with ⟨ev, mem', e'⟩
          have hev : ev = none := state_no_io ht hle hstep
          subst hev
          obtain ⟨ε', ht', hle'⟩ := preservation ht hstep
          exact ih mem' log (steps + 1) ht' (EffLe.trans hle' hle)

theorem eval_state_no_events {e : Expr} {ε : Eff} {T : Ty}
    (oracle : Nat → Nat) (mem : Mem) (fuel : Nat)
    (ht : HasType [] e ε T) (hle : EffLe ε .state) :
    (eval fuel e oracle mem).2.1 = [] :=
  eval_state_no_events_aux oracle fuel mem [] 0 ht hle

end K0
