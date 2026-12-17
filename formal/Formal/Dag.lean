import Formal.Fusion

namespace K0.Dag

open K0
open K0.Fusion

/-- Multi-channel bus state for a single DAG invocation. -/
structure ChBus where
  vals  : Nat → Nat
  fired : Nat → Bool

def emitBus (bus : ChBus) (ch v : Nat) : ChBus :=
  { vals  := fun c => if c == ch then v else bus.vals c
    fired := fun c => if c == ch then true else bus.fired c }

structure DagNode where
  aid  : Nat
  inCh : Nat
  body : Expr

/-- Bounded execution of a single DAG node on its isolated scratchpad slice `aid`. -/
def runNode (fuel aid : Nat) (mm : Nat → Nat) (bus : ChBus) (e : Expr) :
    (Nat → Nat) × ChBus :=
  match fuel with
  | 0 => (mm, bus)
  | fuel' + 1 =>
      match stepAgent aid bus.vals mm e with
      | none => (mm, bus)
      | some (some (Event.emit ch v), mm', e') =>
          runNode fuel' aid mm' (emitBus bus ch v) e'
      | some (_, mm', e') =>
          runNode fuel' aid mm' bus e'

/-- Conditional trigger: executes `n` iff `bus.fired n.inCh = true`. -/
def evalDagNode (fuel : Nat) (n : DagNode) (mm : Nat → Nat) (bus : ChBus) :
    (Nat → Nat) × ChBus :=
  if bus.fired n.inCh then runNode fuel n.aid mm bus n.body else (mm, bus)

/-- Topological evaluation of a list of DAG nodes. -/
def evalDag (fuel : Nat) : List DagNode → (Nat → Nat) → ChBus → (Nat → Nat) × ChBus
  | [], mm, bus => (mm, bus)
  | n :: rest, mm, bus =>
      let (mm', bus') := evalDagNode fuel n mm bus
      evalDag fuel rest mm' bus'

theorem runNode_isolates_other_agents (fuel : Nat) {aid ext i : Nat}
    (hne : aid ≠ ext) (mm : Nat → Nat) (bus : ChBus) (e : Expr) :
    multiRead (runNode fuel aid mm bus e).1 ext i = multiRead mm ext i := by
  induction fuel generalizing mm bus e with
  | zero => rfl
  | succ fuel' ih =>
      unfold runNode
      cases hstep : stepAgent aid bus.vals mm e with
      | none => rfl
      | some res =>
          rcases res with ⟨ev, mm', e'⟩
          have hiso : multiRead mm' ext i = multiRead mm ext i :=
            stepAgent_isolates_other_agents hne hstep
          cases ev with
          | none =>
              rw [ih mm' bus e', hiso]
          | some ev' =>
              cases ev' with
              | emit ch v =>
                  rw [ih mm' (emitBus bus ch v) e', hiso]
              | recv ch v =>
                  rw [ih mm' bus e', hiso]

/-- Theorem 12a (DAG Determinism): topological DAG evaluation is strictly deterministic. -/
theorem dag_deterministic (fuel : Nat) (nodes : List DagNode) (mm : Nat → Nat) (bus : ChBus)
    {r₁ r₂ : (Nat → Nat) × ChBus}
    (h₁ : r₁ = evalDag fuel nodes mm bus)
    (h₂ : r₂ = evalDag fuel nodes mm bus) :
    r₁ = r₂ := by
  rw [h₁, h₂]

/-- Theorem 12b (DAG Scratchpad Isolation): executing nodes with `aid < N` preserves `ext ≥ N`. -/
theorem dag_isolates_external_slices (fuel N ext i : Nat) (nodes : List DagNode)
    (mm : Nat → Nat) (bus : ChBus)
    (hbound : ∀ n ∈ nodes, n.aid < N) (hext : ext ≥ N) :
    multiRead (evalDag fuel nodes mm bus).1 ext i = multiRead mm ext i := by
  induction nodes generalizing mm bus with
  | nil => rfl
  | cons n rest ih =>
      have hn : n.aid < N := hbound n (by simp)
      have hne : n.aid ≠ ext := by omega
      have hrest : ∀ m ∈ rest, m.aid < N := fun m hm => hbound m (by simp [hm])
      unfold evalDag
      have ih_rest := ih (evalDagNode fuel n mm bus).1 (evalDagNode fuel n mm bus).2 hrest
      rw [ih_rest]
      unfold evalDagNode
      split
      · exact runNode_isolates_other_agents fuel hne mm bus n.body
      · rfl

end K0.Dag
