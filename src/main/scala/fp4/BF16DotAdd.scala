package tensorgauge.fp4

import chisel3._
import chisel3.util.Cat

/** K exact BF16 products, with configurable alignment and binary32 C/output. */
class BF16DotAdd(val k: Int, val fracBits: Int) extends Module {
  require(k > 0 && k <= 64, "k must be in 1..64")
  require(fracBits >= 0 && fracBits <= 160, "fracBits must be in 0..160")
  override def desiredName: String = s"BF16DotAdd_K${k}_F$fracBits"

  val io = IO(new Bundle {
    val a = Input(Vec(k, UInt(16.W)))
    val b = Input(Vec(k, UInt(16.W)))
    val c = Input(UInt(32.W))
    val y = Output(UInt(32.W))
  })

  private def significand(bits: UInt): UInt = Cat(bits(14, 7).orR, bits(6, 0))

  private def effectiveExponent(bits: UInt): SInt = {
    val field = bits(14, 7)
    Cat(0.U(2.W), Mux(field === 0.U, 1.U(8.W), field)).asSInt
  }

  private val lanes = io.a.zip(io.b).map { case (a, b) =>
    val aAbs = a(14, 0)
    val bAbs = b(14, 0)
    val infinity = "h7f80".U
    val infiniteOperand = aAbs === infinity || bAbs === infinity
    val invalid = aAbs > infinity || bAbs > infinity ||
      (infiniteOperand && (aAbs === 0.U || bAbs === 0.U))
    val infinite = infiniteOperand && !invalid
    val sign = a(15) ^ b(15)
    // Each significand has seven fractional bits and exponent bias 127.
    val exponent = effectiveExponent(a) + effectiveExponent(b) - 268.S(10.W)
    val magnitude = Mux(infinite || invalid, 0.U(16.W), significand(a) * significand(b))
    val term: DotAddReduction.Term = (magnitude, sign, exponent)
    (term, invalid, infinite && !sign, infinite && sign)
  }.toSeq
  val invalid = lanes.map(_._2).reduce(_ || _)
  val positiveInfinity = lanes.map(_._3).reduce(_ || _)
  val negativeInfinity = lanes.map(_._4).reduce(_ || _)
  io.y := DotAddReduction.withAccumulator(
    lanes.map(_._1), io.c, fracBits, invalid, positiveInfinity, negativeInfinity)
}
