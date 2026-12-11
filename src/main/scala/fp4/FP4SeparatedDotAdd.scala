package tensorgauge.fp4

import chisel3._
import chisel3.util.Cat

/** K products reduce to binary32 before the separately rounded addition of C. */
class FP4SeparatedDotAdd(val k: Int, val fracBits: Int) extends Module {
  require(k > 0 && k <= 64, "k must be in 1..64")
  require(fracBits >= 0 && fracBits <= 160, "fracBits must be in 0..160")
  override def desiredName: String = s"FP4SeparatedDotAdd_K${k}_F$fracBits"

  val io = IO(new Bundle {
    val a = Input(Vec(k, UInt(4.W)))
    val b = Input(Vec(k, UInt(4.W)))
    val c = Input(UInt(32.W))
    val y = Output(UInt(32.W))
  })

  // Tying C low reuses the existing FP4 product reducer and FP32 packer.
  val dot = Module(new FP4DotAdd(k, fracBits))
  dot.io.a := io.a
  dot.io.b := io.b
  dot.io.c := 0.U
  io.y := SeparatedAccumulator.add(dot.io.y, io.c)
}

private[fp4] object SeparatedAccumulator {
  private def unpack(bits: UInt): (UInt, UInt) = {
    val biased = bits(30, 23)
    val normal = biased =/= 0.U
    val exponent = Mux(normal, biased, 1.U(8.W))
    (exponent, Cat(normal, bits(22, 0), 0.U(3.W)))
  }

  private def shiftRightJam(value: UInt, distance: UInt): UInt = {
    val amount = distance(4, 0)
    val mask = (1.U(27.W) << amount)(26, 0) - 1.U
    val sticky = (value & mask).orR
    Mux(distance >= 27.U, value.orR.asUInt, (value >> amount) | sticky.asUInt)
  }

  /** The dot operand is finite. Use three low bits for correctly rounded addition.
    * Gaps through three shift exactly. With a larger gap the difference can need
    * at most one left normalization shift, so jamming the low bit preserves RNE.
    */
  def add(dotBits: UInt, cBits: UInt): UInt = {
    val (dotExponent, dotSignificand) = unpack(dotBits)
    val (cExponent, cSignificand) = unpack(cBits)
    val common = Mux(dotExponent >= cExponent, dotExponent, cExponent)
    val dot = Cat(0.U(2.W), shiftRightJam(dotSignificand, common - dotExponent)).asSInt
    val c = Cat(0.U(2.W), shiftRightJam(cSignificand, common - cExponent)).asSInt
    val sum = Mux(dotBits(31), -dot, dot) + Mux(cBits(31), -c, c)
    val exponent = Cat(0.U(1.W), common).asSInt.pad(12) - 153.S
    val finite = DotAddReduction.pack(sum, exponent)
    Mux(cBits(30, 23) === 255.U,
      Mux(cBits(22, 0).orR, "h7fc00000".U, cBits), finite)
  }
}
