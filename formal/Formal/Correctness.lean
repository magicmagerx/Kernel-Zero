import Formal.VM

namespace K0.Correctness

open K0.VM

/-- Pure first-order closed fragment of K0. -/
inductive IsPureFO : Expr → Prop where
  | lit (n : Nat) : IsPureFO (.lit n)
  | bin (op : BinOp) {a b : Expr} : IsPureFO a → IsPureFO b → IsPureFO (.bin op a b)
  | ifz {c t f : Expr} : IsPureFO c → IsPureFO t → IsPureFO f → IsPureFO (.ifz c t f)

/-- Big-step denotational evaluator for the pure first-order fragment. -/
def evalPure : Expr → Option Nat
  | .lit n => some n
  | .bin op a b => match evalPure a, evalPure b with | some x, some y => some (op.eval x y) | _, _ => none
  | .ifz c t f => match evalPure c with | some 0 => evalPure t | some (_ + 1) => evalPure f | none => none
  | _ => none

/-- CPS compiler correctness: compiling a pure FO term `e` that evaluates to `v`
    is observationally equivalent to pushing `.nat v` on the VM stack. -/
theorem compile_fo_cps (e : Expr) (h : IsPureFO e) :
    ∀ {v : Nat}, evalPure e = some v →
    ∃ d : Nat, ∀ (f : Nat) (env : List Val) (stk : List Val) (log : List Event)
      (mem : Mem) (rest : List Instr),
      vmExec (fun _ => 0) (f + d) env (compile e ++ rest) stk mem log =
      vmExec (fun _ => 0) f env rest (.nat v :: stk) mem log := by
  induction h with
  | lit n =>
      intro v he
      simp [evalPure] at he
      subst he
      refine ⟨1, ?_⟩
      intro f env stk log mem rest
      rfl
  | bin op _ _ iha ihb =>
      intro v he
      simp [evalPure] at he
      cases ha : evalPure _ with
      | none => rw [ha] at he; simp at he
      | some va =>
          rw [ha] at he
          cases hb : evalPure _ with
          | none => rw [hb] at he; simp at he
          | some vb =>
              rw [hb] at he; simp at he
              subst he
              obtain ⟨da, hda⟩ := iha ha
              obtain ⟨db, hdb⟩ := ihb hb
              refine ⟨da + db + 1, ?_⟩
              intro f env stk log mem rest
              simp only [compile, List.append_assoc]
              rw [show f + (da + db + 1) = (f + 1 + db) + da by omega]
              rw [hda (f + 1 + db) env stk log mem _]
              rw [show f + 1 + db = (f + 1) + db by omega]
              rw [hdb (f + 1) env _ log mem _]
              rfl
  | ifz _ _ _ ihc iht ihf =>
      intro v he
      simp [evalPure] at he
      cases hc : evalPure _ with
      | none => rw [hc] at he; simp at he
      | some vc =>
          rw [hc] at he
          cases vc with
          | zero =>
              simp at he
              obtain ⟨dc, hdc⟩ := ihc hc
              obtain ⟨dt, hdt⟩ := iht he
              refine ⟨dc + 1 + dt, ?_⟩
              intro f env stk log mem rest
              simp only [compile, List.append_assoc]
              rw [show f + (dc + 1 + dt) = (f + dt + 1) + dc by omega]
              rw [hdc (f + dt + 1) env stk log mem _]
              change vmExec (fun _ => 0) (f + dt) env (compile _ ++ rest) stk mem log = _
              exact hdt f env stk log mem rest
          | succ k =>
              simp at he
              obtain ⟨dc, hdc⟩ := ihc hc
              obtain ⟨df, hdf⟩ := ihf he
              refine ⟨dc + 1 + df, ?_⟩
              intro f env stk log mem rest
              simp only [compile, List.append_assoc]
              rw [show f + (dc + 1 + df) = (f + df + 1) + dc by omega]
              rw [hdc (f + df + 1) env stk log mem _]
              change vmExec (fun _ => 0) (f + df) env (compile _ ++ rest) stk mem log = _
              exact hdf f env stk log mem rest

/-- Theorem 9 (Compiler Correctness on Pure First-Order Fragment). -/
theorem compile_fo_correct (e : Expr) (h : IsPureFO e) (v : Nat)
    (he : evalPure e = some v) :
    ∀ (env : List Val) (stk : List Val) (log : List Event) (mem : Mem),
      ∃ fuel, vmExec (fun _ => 0) fuel env (compile e) stk mem log =
              some (.nat v :: stk, mem, log) := by
  intro env stk log mem
  obtain ⟨d, hd⟩ := compile_fo_cps e h he
  refine ⟨1 + d, ?_⟩
  have h1 := hd 1 env stk log mem []
  simp only [List.append_nil] at h1
  rw [h1]
  rfl

end K0.Correctness
