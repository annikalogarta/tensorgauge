package tensorgauge.fp4

import chisel3._

private[fp4] object FP4DotAddLogic {
  def product(a: UInt, b: UInt, exponent: SInt): DotAddReduction.Term = {
    val value = FP4Logic.halfUnits(a) * FP4Logic.halfUnits(b)
    val negative = value < 0.S
    val magnitude = Mux(negative, -value, value).asUInt(7, 0)
    (magnitude, negative, exponent)
  }
}

/** Unscaled E2M1 K-term fused dot-add with binary32 C/output.
  * fracBits controls internal alignment precision, not the operand format.
  * Terms truncate toward zero, sum exactly with carry headroom, then round once.
  */
class FP4DotAdd(val k: Int, val fracBits: Int) extends Module {
  require(k > 0 && k <= 64, "k must be in 1..64")
  require(fracBits >= 0 && fracBits <= 160, "fracBits must be in 0..160")
  override def desiredName: String = s"FP4DotAdd_K${k}_F$fracBits"

  val io = IO(new Bundle {
    val a = Input(Vec(k, UInt(4.W)))
    val b = Input(Vec(k, UInt(4.W)))
    val c = Input(UInt(32.W))
    val y = Output(UInt(32.W))
  })

  val products = io.a.zip(io.b).map { case (a, b) =>
    FP4DotAddLogic.product(a, b, (-2).S(10.W))
  }.toSeq
  io.y := DotAddReduction.withAccumulator(products, io.c, fracBits, false.B)
}
