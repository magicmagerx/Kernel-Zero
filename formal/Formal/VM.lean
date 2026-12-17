import Formal.Syntax

namespace K0.VM

/-- Flat bytecode instruction set for K0 v1.0. -/
inductive Instr where
  | access  : Nat → Instr
  | lit     : Nat → Instr
  | bin     : BinOp → Instr
  | branch  : List Instr → List Instr → Instr
  | closure : List Instr → Instr
  | call    : Instr
  | emit    : Nat → Instr
  | recv    : Nat → Instr
  | loop    : List Instr → Instr
  | load    : Instr
  | store   : Instr
  deriving Repr

/-- Runtime VM values: raw machine word or flat closure (env frame + code pointer). -/
inductive Val where
  | nat  : Nat → Val
  | clos : List Val → List Instr → Val
  deriving Repr

/-- Single-pass linear compiler from K0 AST to flat VM bytecode. -/
def compile : Expr → List Instr
  | .var i        => [.access i]
  | .lit n        => [.lit n]
  | .bin op e₁ e₂ => compile e₁ ++ compile e₂ ++ [.bin op]
  | .ifz c t f    => compile c ++ [.branch (compile t) (compile f)]
  | .lam _ _ body => [.closure (compile body)]
  | .app f a      => compile f ++ compile a ++ [.call]
  | .emit ch e    => compile e ++ [.emit ch]
  | .recv ch      => [.recv ch]
  | .loop n i b   => compile n ++ compile i ++ [.loop (compile b)]
  | .load idx     => compile idx ++ [.load]
  | .store idx v  => compile idx ++ compile v ++ [.store]

/-- Recursive opcode count (proxy for native code footprint). -/
def codeSize : List Instr → Nat
  | [] => 0
  | .branch t f :: rest => 1 + codeSize t + codeSize f + codeSize rest
  | .closure b  :: rest => 1 + codeSize b + codeSize rest
  | .loop b     :: rest => 1 + codeSize b + codeSize rest
  | _           :: rest => 1 + codeSize rest

/-- Fuel-bounded stack + environment + scratchpad VM executor. -/
def vmExec (oracle : Nat → Nat) (fuel : Nat) (env : List Val) (code : List Instr)
    (stk : List Val) (mem : Mem) (log : List Event) : Option (List Val × Mem × List Event) :=
  match fuel with
  | 0 => none
  | fuel' + 1 =>
      match code with
      | [] => some (stk, mem, log)
      | .access i :: rest =>
          match env[i]? with
          | some v => vmExec oracle fuel' env rest (v :: stk) mem log
          | none   => none
      | .lit n :: rest =>
          vmExec oracle fuel' env rest (.nat n :: stk) mem log
      | .bin op :: rest =>
          match stk with
          | .nat m :: .nat n :: stk' =>
              vmExec oracle fuel' env rest (.nat (op.eval n m) :: stk') mem log
          | _ => none
      | .branch tCode fCode :: rest =>
          match stk with
          | .nat 0 :: stk' =>
              vmExec oracle fuel' env (tCode ++ rest) stk' mem log
          | .nat (_ + 1) :: stk' =>
              vmExec oracle fuel' env (fCode ++ rest) stk' mem log
          | _ => none
      | .closure body :: rest =>
          vmExec oracle fuel' env rest (.clos env body :: stk) mem log
      | .call :: rest =>
          match stk with
          | arg :: .clos cenv body :: stk' =>
              match vmExec oracle fuel' (arg :: cenv) body [] mem log with
              | some ([res], mem', log') =>
                  vmExec oracle fuel' env rest (res :: stk') mem' log'
              | _ => none
          | _ => none
      | .emit ch :: rest =>
          match stk with
          | .nat n :: stk' =>
              vmExec oracle fuel' env rest (.nat n :: stk') mem (.emit ch n :: log)
          | _ => none
      | .recv ch :: rest =>
          let v := oracle ch
          vmExec oracle fuel' env rest (.nat v :: stk) mem (.recv ch v :: log)
      | .loop body :: rest =>
          match stk with
          | .nat acc :: .nat 0 :: stk' =>
              vmExec oracle fuel' env rest (.nat acc :: stk') mem log
          | .nat acc :: .nat (k + 1) :: stk' =>
              match vmExec oracle fuel' (.nat acc :: env) body [] mem log with
              | some ([.nat acc'], mem', log') =>
                  vmExec oracle fuel' env (.loop body :: rest) (.nat acc' :: .nat k :: stk') mem' log'
              | _ => none
          | _ => none
      | .load :: rest =>
          match stk with
          | .nat idx :: stk' =>
              vmExec oracle fuel' env rest (.nat (memRead mem idx) :: stk') mem log
          | _ => none
      | .store :: rest =>
          match stk with
          | .nat v :: .nat idx :: stk' =>
              vmExec oracle fuel' env rest (.nat v :: stk') (memWrite mem idx v) log
          | _ => none

/-- Top-level VM runner returning final value, chronological event log, and mem[0]. -/
def run (fuel : Nat) (code : List Instr) (oracle : Nat → Nat := fun _ => 0) :
    Option (Val × List Event × Nat) :=
  match vmExec oracle fuel [] code [] memEmpty [] with
  | some ([v], mem', log) => some (v, log.reverse, memRead mem' 0)
  | _                     => none

/-- Fuel-free big-step compositional check on pure literal compilation. -/
theorem compile_lit_exec (oracle : Nat → Nat) (fuel : Nat) (env : List Val) (stk : List Val)
    (mem : Mem) (log : List Event) (n : Nat) :
    vmExec oracle (fuel + 2) env (compile (.lit n)) stk mem log = some (.nat n :: stk, mem, log) := by
  rfl

end K0.VM
