import Formal.Semantics
import Formal.Preservation
import Formal.VM
import Formal.Wire
import Formal.SuperOps

namespace A0.Examples

/-- Example 1: Pure curried adder: (λx. λy. x + y) 5 7 -/
def pureAdd : Expr :=
  .app (.app (.lam .nat .pure (.lam .nat .pure (.add (.var 1) (.var 0)))) (.lit 5)) (.lit 7)

/-- Example 2: Agent dispatcher: if input == 0 then emit(ch=1, 42) else emit(ch=2, input + 10) -/
def agentDispatch : Expr :=
  .lam .nat .agent
    (.ifz (.var 0)
      (.emit 1 (.lit 42))
      (.emit 2 (.add (.var 0) (.lit 10))))

def runAgentZero : Expr := .app agentDispatch (.lit 0)
def runAgentFive : Expr := .app agentDispatch (.lit 5)

/-- Example 3: Ill-typed effect escape (must be rejected by typecheck: pure λ calling emit). -/
def illegalPureEmit : Expr :=
  .lam .nat .pure (.emit 1 (.var 0))

/-- Example 4: Pure bounded loop sum: ^ #10 #0 (+ @0 #3) => 30 -/
def pureLoopSum : Expr :=
  .loop (.lit 10) (.lit 0) (.add (.var 0) (.lit 3))

/-- Example 5: Agent thermostat: (λx. if x == 0 then emit(1, 99) else emit(2, x * 2)) recv(0) -/
def agentThermostat : Expr :=
  .app
    (.lam .nat .agent
      (.ifz (.var 0)
        (.emit 1 (.lit 99))
        (.emit 2 (.mul (.var 0) (.lit 2)))))
    (.recv 0)

/-- Example 6: Ill-typed pure recv escape (must be rejected). -/
def illegalPureRecv : Expr :=
  .lam .nat .pure (.recv 0)

/-- Example 7: Stateful L1 scratchpad counter: ^ #5 #0 ] #0 + [ #0 #10 => 50, mem[0]=50 -/
def stateCounter : Expr :=
  .loop (.lit 5) (.lit 0) (.store (.lit 0) (.add (.load (.lit 0)) (.lit 10)))

/-- Example 8: Ill-typed pure load (must be rejected: load requires state >= 1). -/
def illegalPureLoad : Expr :=
  .lam .nat .pure (.load (.lit 0))

/-- Example 9: Ill-typed state emit (must be rejected: emit requires agent >= 2). -/
def illegalStateEmit : Expr :=
  .lam .nat .state (.emit 1 (.lit 7))

#eval ("pureAdd type & VM", typecheck [] pureAdd, A0.VM.run 50 (A0.VM.compile pureAdd))
#eval ("runAgentZero type & VM", typecheck [] runAgentZero, A0.VM.run 50 (A0.VM.compile runAgentZero))
#eval ("runAgentFive type & VM", typecheck [] runAgentFive, A0.VM.run 50 (A0.VM.compile runAgentFive))
#eval ("pureLoopSum type & VM", typecheck [] pureLoopSum, A0.VM.run 100 (A0.VM.compile pureLoopSum))
#eval ("agentThermostat(0) VM", A0.VM.run 100 (A0.VM.compile agentThermostat) (fun _ => 0))
#eval ("agentThermostat(7) VM", A0.VM.run 100 (A0.VM.compile agentThermostat) (fun _ => 7))

#eval ("stateCounter compact", stateCounter.toCompact, stateCounter.toCompact.length)
#eval ("stateCounter type", typecheck [] stateCounter)
#eval ("stateCounter eval", let r := eval 100 stateCounter; (r.1, r.2.1, memRead r.2.2.1 0))
#eval ("stateCounter VM", A0.VM.run 100 (A0.VM.compile stateCounter))

#eval ("illegalPureEmit (expect none)", typecheck [] illegalPureEmit)
#eval ("illegalPureRecv (expect none)", typecheck [] illegalPureRecv)
#eval ("illegalPureLoad (expect none)", typecheck [] illegalPureLoad)
#eval ("illegalStateEmit (expect none)", typecheck [] illegalStateEmit)

-- v0.5 Binary Wire Bijection Checks (A0B)
#eval ("pureAdd wire len & roundtrip", (A0.Wire.encode pureAdd).length, A0.Wire.decode (A0.Wire.encode pureAdd) == some pureAdd)
#eval ("pureLoopSum wire len & roundtrip", (A0.Wire.encode pureLoopSum).length, A0.Wire.decode (A0.Wire.encode pureLoopSum) == some pureLoopSum)
#eval ("stateCounter wire len & roundtrip", (A0.Wire.encode stateCounter).length, A0.Wire.decode (A0.Wire.encode stateCounter) == some stateCounter)
#eval ("agentThermostat wire len & roundtrip", (A0.Wire.encode agentThermostat).length, A0.Wire.decode (A0.Wire.encode agentThermostat) == some agentThermostat)

-- v0.7 Bitwise, Comparison & Shift Right
def quantScore : Expr := .shr (.mul (.add (.lit 7) (.lit 3)) (.lit 5)) (.lit 2)
def bitMaskEq : Expr := .eq (.band (.lit 13) (.lit 7)) (.lit 5)
def shrOverflow : Expr := .shr (.lit 100) (.lit 64)

#eval ("quantScore(x=7) VM", A0.VM.run 50 (A0.VM.compile quantScore))
#eval ("bitMaskEq(x=13) VM", A0.VM.run 50 (A0.VM.compile bitMaskEq))
#eval ("shrOverflow VM", A0.VM.run 50 (A0.VM.compile shrOverflow))

-- v0.8 Super-Op Macro Checks
def clampTest : Expr := A0.SuperOps.mkClamp (.lit 300) (.lit 0) (.lit 255)
def gateTest : Expr := A0.SuperOps.mkThreshGate (.lit 10) (.lit 8) (.lit 99) (.lit 0)
def accumTest : Expr := A0.SuperOps.mkAccum (.lit 0) (.lit 42)
def dotTest : Expr :=
  .app (.lam .nat .state (A0.SuperOps.mkDotLoop (.lit 2) (.lit 0) (.lit 16)))
    (.store (.lit 17) (.lit 5))
  -- Wait: let's init mem[0]=3, mem[1]=4, mem[16]=2, mem[17]=5 => 3*2 + 4*5 = 26
def dotSetup : Expr :=
  .app (.lam .nat .state
    (.app (.lam .nat .state
      (.app (.lam .nat .state
        (.app (.lam .nat .state
          (A0.SuperOps.mkDotLoop (.lit 2) (.lit 0) (.lit 16)))
          (.store (.lit 17) (.lit 5))))
        (.store (.lit 16) (.lit 2))))
      (.store (.lit 1) (.lit 4))))
    (.store (.lit 0) (.lit 3))

#eval ("mkClamp(300,0,255)", typecheck [] clampTest, A0.VM.run 50 (A0.VM.compile clampTest))
#eval ("mkThreshGate(10,8,99,0)", typecheck [] gateTest, A0.VM.run 50 (A0.VM.compile gateTest))
#eval ("mkAccum(0,42)", typecheck [] accumTest, A0.VM.run 50 (A0.VM.compile accumTest))
#eval ("mkDotLoop(2,0,16) => 3*2+4*5=26", typecheck [] dotSetup, A0.VM.run 200 (A0.VM.compile dotSetup))

end A0.Examples
