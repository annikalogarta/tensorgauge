package tensorgauge.fp4

import chisel3._
import chisel3.util.Cat

/** 32 MXFP4 products share one UE8M0 scale per input, with FP32 fused C/output. */
class MXFP4DotAdd(val fracBits: Int) extends Module {
  require(fracBits >= 0 && fracBits <= 160, "fracBits must be in 0..160")
  override def desiredName: String = s"MXFP4DotAdd_K32_F$fracBits"

  val io = IO(new Bundle {
    val a = Input(Vec(32, UInt(4.W)))
    val b = Input(Vec(32, UInt(4.W)))
    val scaleA = Input(UInt(8.W))
    val scaleB = Input(UInt(8.W))
    val c = Input(UInt(32.W))
    val y = Output(UInt(32.W))
  })

  // Subtract the two scale biases and two bits for the quarter-unit product.
  val productExponent = Cat(0.U(2.W), io.scaleA).asSInt +
    Cat(0.U(2.W), io.scaleB).asSInt - 256.S(10.W)
  val products = io.a.zip(io.b).map { case (a, b) =>
    FP4DotAddLogic.product(a, b, productExponent)
  }.toSeq
  val nanScale = io.scaleA.andR || io.scaleB.andR
  io.y := DotAddReduction.withAccumulator(products, io.c, fracBits, nanScale)
}
