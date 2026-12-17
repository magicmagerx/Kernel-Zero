import Formal.SuperOps

namespace A0.Simd

def dot4Scalar (acc w0 x0 w1 x1 w2 x2 w3 x3 : Nat) : Nat :=
  (((acc + w0 * x0) + w1 * x1) + w2 * x2) + w3 * x3

def dot4Simd (acc w0 x0 w1 x1 w2 x2 w3 x3 : Nat) : Nat :=
  acc + ((w0 * x0 + w2 * x2) + (w1 * x1 + w3 * x3))

/-- Theorem 11: 4-lane AVX2 horizontal tree reduction equals sequential dot accumulation. -/
theorem dot4_simd_equiv (acc w0 x0 w1 x1 w2 x2 w3 x3 : Nat) :
    dot4Simd acc w0 x0 w1 x1 w2 x2 w3 x3 =
    dot4Scalar acc w0 x0 w1 x1 w2 x2 w3 x3 := by
  unfold dot4Simd dot4Scalar
  omega

end A0.Simd
