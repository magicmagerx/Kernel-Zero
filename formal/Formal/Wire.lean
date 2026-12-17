import Formal.Syntax

namespace A0.Wire

def encodeEff : Eff → Nat
  | .pure  => 0
  | .state => 1
  | .agent => 2

def decodeEff : Nat → Option Eff
  | 0 => some .pure
  | 1 => some .state
  | 2 => some .agent
  | _ => none

theorem decodeEff_encodeEff (ε : Eff) : decodeEff (encodeEff ε) = some ε := by
  cases ε <;> rfl

def encodeBinOp : BinOp → Nat
  | .add  => 2
  | .sub  => 3
  | .mul  => 4
  | .eq   => 13
  | .band => 14
  | .bor  => 15
  | .shr  => 16

def decodeBinOp : Nat → Option BinOp
  | 2  => some .add
  | 3  => some .sub
  | 4  => some .mul
  | 13 => some .eq
  | 14 => some .band
  | 15 => some .bor
  | 16 => some .shr
  | _  => none

theorem decodeBinOp_encodeBinOp (op : BinOp) : decodeBinOp (encodeBinOp op) = some op := by
  cases op <;> rfl

def encodeTy : Ty → List Nat
  | .nat      => [0]
  | .fn a ε b => [1] ++ encodeTy a ++ [encodeEff ε] ++ encodeTy b

def decodeTyAuxFuel : Nat → List Nat → Option (Ty × List Nat)
  | 0, _ => none
  | _ + 1, 0 :: rest => some (.nat, rest)
  | fuel + 1, 1 :: rest =>
      match decodeTyAuxFuel fuel rest with
      | some (a, effTag :: rest2) =>
          match decodeEff effTag with
          | some eff =>
              match decodeTyAuxFuel fuel rest2 with
              | some (b, rest3) => some (.fn a eff b, rest3)
              | none => none
          | none => none
      | _ => none
  | _ + 1, _ => none

def decodeTyAux (xs : List Nat) : Option (Ty × List Nat) :=
  decodeTyAuxFuel xs.length xs

theorem decodeTyAuxFuel_encodeTy (t : Ty) :
    ∀ (fuel : Nat) (rest : List Nat),
      (encodeTy t).length ≤ fuel →
      decodeTyAuxFuel fuel (encodeTy t ++ rest) = some (t, rest) := by
  induction t with
  | nat =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encodeTy] at hfuel
      | succ f => simp [encodeTy, decodeTyAuxFuel]
  | fn a ε b iha ihb =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encodeTy] at hfuel
      | succ f =>
          simp only [encodeTy, List.append_assoc, List.cons_append, List.nil_append, List.length_cons,
            List.length_append] at hfuel ⊢
          simp only [decodeTyAuxFuel]
          rw [iha f (encodeEff ε :: (encodeTy b ++ rest)) (by omega)]
          simp only [decodeEff_encodeEff]
          rw [ihb f rest (by omega)]

theorem decodeTyAux_encodeTy (t : Ty) (rest : List Nat) :
    decodeTyAux (encodeTy t ++ rest) = some (t, rest) := by
  apply decodeTyAuxFuel_encodeTy
  simp

def encode : Expr → List Nat
  | .var i        => [0, i]
  | .lit n        => [1, n]
  | .bin op a b   => [encodeBinOp op] ++ encode a ++ encode b
  | .ifz c t f    => [5] ++ encode c ++ encode t ++ encode f
  | .lam a ε b    => [6] ++ encodeTy a ++ [encodeEff ε] ++ encode b
  | .app f a      => [7] ++ encode f ++ encode a
  | .emit ch e    => [8, ch] ++ encode e
  | .recv ch      => [9, ch]
  | .loop n i b   => [10] ++ encode n ++ encode i ++ encode b
  | .load idx     => [11] ++ encode idx
  | .store i v    => [12] ++ encode i ++ encode v

def decodeAuxFuel : Nat → List Nat → Option (Expr × List Nat)
  | 0, _ => none
  | _ + 1, 0 :: i :: rest => some (.var i, rest)
  | _ + 1, 1 :: n :: rest => some (.lit n, rest)
  | fuel + 1, 5 :: rest =>
      match decodeAuxFuel fuel rest with
      | some (c, rest1) =>
          match decodeAuxFuel fuel rest1 with
          | some (t, rest2) =>
              match decodeAuxFuel fuel rest2 with
              | some (f, rest3) => some (.ifz c t f, rest3)
              | none => none
          | none => none
      | none => none
  | fuel + 1, 6 :: rest =>
      match decodeTyAuxFuel rest.length rest with
      | some (a, effTag :: rest2) =>
          match decodeEff effTag with
          | some eff =>
              match decodeAuxFuel fuel rest2 with
              | some (b, rest3) => some (.lam a eff b, rest3)
              | none => none
          | none => none
      | _ => none
  | fuel + 1, 7 :: rest =>
      match decodeAuxFuel fuel rest with
      | some (f, rest1) =>
          match decodeAuxFuel fuel rest1 with
          | some (a, rest2) => some (.app f a, rest2)
          | none => none
      | none => none
  | fuel + 1, 8 :: ch :: rest =>
      match decodeAuxFuel fuel rest with
      | some (e, rest1) => some (.emit ch e, rest1)
      | none => none
  | _ + 1, 9 :: ch :: rest => some (.recv ch, rest)
  | fuel + 1, 10 :: rest =>
      match decodeAuxFuel fuel rest with
      | some (n, rest1) =>
          match decodeAuxFuel fuel rest1 with
          | some (i, rest2) =>
              match decodeAuxFuel fuel rest2 with
              | some (b, rest3) => some (.loop n i b, rest3)
              | none => none
          | none => none
      | none => none
  | fuel + 1, 11 :: rest =>
      match decodeAuxFuel fuel rest with
      | some (idx, rest1) => some (.load idx, rest1)
      | none => none
  | fuel + 1, 12 :: rest =>
      match decodeAuxFuel fuel rest with
      | some (i, rest1) =>
          match decodeAuxFuel fuel rest1 with
          | some (v, rest2) => some (.store i v, rest2)
          | none => none
      | none => none
  | fuel + 1, tag :: rest =>
      match decodeBinOp tag with
      | some op =>
          match decodeAuxFuel fuel rest with
          | some (a, rest1) =>
              match decodeAuxFuel fuel rest1 with
              | some (b, rest2) => some (.bin op a b, rest2)
              | none => none
          | none => none
      | none => none
  | _ + 1, [] => none

def decodeAux (xs : List Nat) : Option (Expr × List Nat) :=
  decodeAuxFuel xs.length xs

def decode (xs : List Nat) : Option Expr :=
  match decodeAux xs with
  | some (e, []) => some e
  | _            => none

theorem decodeAuxFuel_encode (e : Expr) :
    ∀ (fuel : Nat) (rest : List Nat),
      (encode e).length ≤ fuel →
      decodeAuxFuel fuel (encode e ++ rest) = some (e, rest) := by
  induction e with
  | var i =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f => simp [encode, decodeAuxFuel]
  | lit n =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f => simp [encode, decodeAuxFuel]
  | bin op a b iha ihb =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f =>
          simp only [encode, List.append_assoc, List.cons_append, List.nil_append, List.length_cons,
            List.length_append] at hfuel ⊢
          cases op <;> simp only [encodeBinOp, decodeAuxFuel, decodeBinOp] <;>
            (rw [iha f (encode b ++ rest) (by omega)]; dsimp only; rw [ihb f rest (by omega)])
  | ifz c t f ihc iht ihf =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ fl =>
          simp only [encode, List.append_assoc, List.cons_append, List.nil_append, List.length_cons,
            List.length_append] at hfuel ⊢
          simp only [decodeAuxFuel]
          rw [ihc fl (encode t ++ (encode f ++ rest)) (by omega)]
          dsimp only
          rw [iht fl (encode f ++ rest) (by omega)]
          dsimp only
          rw [ihf fl rest (by omega)]
  | lam a ε b ihb =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f =>
          simp only [encode, List.append_assoc, List.cons_append, List.nil_append, List.length_cons,
            List.length_append] at hfuel ⊢
          simp only [decodeAuxFuel]
          rw [decodeTyAuxFuel_encodeTy a (encodeTy a ++ encodeEff ε :: (encode b ++ rest)).length
            (encodeEff ε :: (encode b ++ rest)) (by simp)]
          simp only [decodeEff_encodeEff]
          rw [ihb f rest (by omega)]
  | app f a ihf iha =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ fl =>
          simp only [encode, List.append_assoc, List.cons_append, List.nil_append, List.length_cons,
            List.length_append] at hfuel ⊢
          simp only [decodeAuxFuel]
          rw [ihf fl (encode a ++ rest) (by omega)]
          dsimp only
          rw [iha fl rest (by omega)]
  | emit ch e ihe =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f =>
          simp only [encode, List.cons_append, List.nil_append, List.length_cons] at hfuel ⊢
          simp only [decodeAuxFuel]
          rw [ihe f rest (by omega)]
  | recv ch =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f => simp [encode, decodeAuxFuel]
  | loop n i b ihn ihi ihb =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f =>
          simp only [encode, List.append_assoc, List.cons_append, List.nil_append, List.length_cons,
            List.length_append] at hfuel ⊢
          simp only [decodeAuxFuel]
          rw [ihn f (encode i ++ (encode b ++ rest)) (by omega)]
          dsimp only
          rw [ihi f (encode b ++ rest) (by omega)]
          dsimp only
          rw [ihb f rest (by omega)]
  | load idx ihidx =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f =>
          simp only [encode, List.cons_append, List.nil_append, List.length_cons] at hfuel ⊢
          simp only [decodeAuxFuel]
          rw [ihidx f rest (by omega)]
  | store i v ihi ihv =>
      intro fuel rest hfuel
      cases fuel with
      | zero => simp [encode] at hfuel
      | succ f =>
          simp only [encode, List.append_assoc, List.cons_append, List.nil_append, List.length_cons,
            List.length_append] at hfuel ⊢
          simp only [decodeAuxFuel]
          rw [ihi f (encode v ++ rest) (by omega)]
          dsimp only
          rw [ihv f rest (by omega)]

theorem decodeAux_encode (e : Expr) (rest : List Nat) :
    decodeAux (encode e ++ rest) = some (e, rest) := by
  apply decodeAuxFuel_encode
  simp

/-- Theorem 7 (Provably-Bijective Binary Wire Format): encode/decode is a lossless bijection. -/
theorem wire_roundtrip (e : Expr) : decode (encode e) = some e := by
  have h := decodeAux_encode e []
  simp only [List.append_nil] at h
  simp [decode, h]

end A0.Wire
