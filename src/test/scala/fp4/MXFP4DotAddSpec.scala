package tensorgauge.fp4

import chisel3._
import chisel3.simulator.scalatest.ChiselSim
import _root_.circt.stage.ChiselStage
import org.scalatest.freespec.AnyFreeSpec

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Paths}

private[fp4] object MXFP4Cases {
  final case class VectorCase(name: String, a: Seq[Int], b: Seq[Int], scaleA: Int, scaleB: Int, c: Long)
  val widths = Seq(0, 1, 3, 7, 24, 160)

  private def vector(name: String, a: Seq[Int], b: Seq[Int],
                     scaleA: Int, scaleB: Int, c: Long): VectorCase =
    VectorCase(name, a.padTo(32, 0), b.padTo(32, 0), scaleA, scaleB, c)

  val directed: Seq[VectorCase] = Seq(
    vector("unity", Seq(7, 1, 15), Seq(7, 1, 7), 127, 127, 0L),
    vector("asymmetric_scales", Seq(7), Seq(2), 128, 125, 0x3f800000L),
    vector("scale_before_alignment", Seq(3), Seq(2), 126, 126, 0x3f800000L),
    vector("round_down_tie", Seq(2), Seq(2), 127, 127, 0x4b800000L),
    vector("round_up_tie", Seq(2), Seq(2), 127, 127, 0x4b800001L),
    vector("rounding_carry", Seq(1), Seq(2), 127, 127, 0x4b7fffffL),
    vector("min_subnormal", Seq(2), Seq(2), 54, 51, 0L),
    vector("subnormal_tie_zero", Seq(1), Seq(2), 54, 51, 0L),
    vector("subnormal_tie_up", Seq(3), Seq(2), 54, 51, 0L),
    vector("negative_subnormal", Seq(10), Seq(2), 54, 51, 0L),
    vector("overflow", Seq(2), Seq(2), 254, 254, 0L),
    vector("negative_overflow", Seq(10), Seq(2), 254, 254, 0L),
    vector("large_cancel_with_subnormal_c", Seq(2, 10), Seq(2, 2), 254, 254, 1L),
    vector("minimum_scales", Seq(1), Seq(1), 0, 0, 0L),
    vector("very_small_products_and_c", Seq(1, 10), Seq(1, 1), 0, 0, 0x80000001L),
    vector("nan_a_scale_and_infinite_c", Seq(0), Seq(0), 255, 127, 0x7f800000L),
    vector("nan_b_scale", Seq(7), Seq(7), 127, 255, 0L),
    vector("canonical_nan_c", Seq(7), Seq(7), 126, 128, 0xffa12345L),
    vector("negative_infinite_c", Seq(7), Seq(7), 126, 128, 0xff800000L),
    vector("negative_zero", Seq(8), Seq(7), 0, 254, 0x80000000L),
    vector("all_32_max", Seq.fill(32)(7), Seq.fill(32)(7), 127, 127, 0x3f800000L)
  )

  val inputs: Seq[VectorCase] = {
    val rng = new scala.util.Random(20261215L)
    directed ++ (0 until 128).map { i =>
      val a = Seq.fill(32)(rng.nextInt(16))
      val b = Seq.fill(32)(rng.nextInt(16))
      val sa = if (i % 2 == 0) 117 + rng.nextInt(21) else rng.nextInt(256)
      val sb = if (i % 2 == 0) 117 + rng.nextInt(21) else rng.nextInt(256)
      val c = if (i % 2 == 0) Binary32.fromFloat(rng.nextGaussian().toFloat)
        else rng.nextInt().toLong & 0xffffffffL
      vector(s"seeded_$i", a, b, sa, sb, c)
    }
  }

  def configured(in: VectorCase, p: Int): Long =
    MXFP4DotAddReference(in.a, in.b, in.scaleA, in.scaleB, in.c, p)

  def exact(in: VectorCase): Long =
    MXFP4DotAddReference.exact(in.a, in.b, in.scaleA, in.scaleB, in.c)
}

class MXFP4DotAddSpec extends AnyFreeSpec {
  import MXFP4Cases._

  "nontrivial scales shift the FDA alignment window before C is added" in {
    val asymmetric = directed.find(_.name == "asymmetric_scales").get
    val alignment = directed.find(_.name == "scale_before_alignment").get
    assert(configured(asymmetric, 7) == 0x40800000L)
    assert(configured(alignment, 1) == 0x3f800000L)
    assert(configured(alignment, 3) == 0x3fb00000L)
  }

  "exact IEEE boundaries and scale NaNs are covered by the Scala oracle" in {
    val expected = Map(
      "min_subnormal" -> 1L, "subnormal_tie_zero" -> 0L, "subnormal_tie_up" -> 2L,
      "negative_subnormal" -> 0x80000001L, "overflow" -> 0x7f800000L,
      "negative_overflow" -> 0xff800000L, "large_cancel_with_subnormal_c" -> 1L,
      "nan_a_scale_and_infinite_c" -> 0x7fc00000L, "nan_b_scale" -> 0x7fc00000L
    )
    for (in <- directed if expected.contains(in.name)) assert(exact(in) == expected(in.name))
    assert(configured(directed.find(_.name == "large_cancel_with_subnormal_c").get, 160) == 0L)
  }

  "unity scales preserve the unscaled FDA and RTL elaborates at 32 lanes" in {
    for (in <- inputs; p <- widths) {
      val unity = in.copy(scaleA = 127, scaleB = 127)
      assert(configured(unity, p) == FP4DotAddReference(in.a, in.b, in.c, p))
    }
    assert(ChiselStage.emitCHIRRTL(new MXFP4DotAdd(7)).contains("MXFP4DotAdd_K32_F7"))
    intercept[IllegalArgumentException](ChiselStage.emitCHIRRTL(new MXFP4DotAdd(161)))
  }
}

private class MXFP4DotAddBank(widths: Seq[Int]) extends Module {
  val io = IO(new Bundle {
    val a = Input(Vec(32, UInt(4.W)))
    val b = Input(Vec(32, UInt(4.W)))
    val scaleA = Input(UInt(8.W))
    val scaleB = Input(UInt(8.W))
    val c = Input(UInt(32.W))
    val y = Output(Vec(widths.size, UInt(32.W)))
  })

  for ((p, i) <- widths.zipWithIndex) {
    val fda = Module(new MXFP4DotAdd(p))
    fda.io.a := io.a
    fda.io.b := io.b
    fda.io.scaleA := io.scaleA
    fda.io.scaleB := io.scaleB
    fda.io.c := io.c
    io.y(i) := fda.io.y
  }
}

class MXFP4DotAddRTLSpec extends AnyFreeSpec with ChiselSim {
  import MXFP4Cases._

  "scaled FDA RTL matches the Scala oracle across all six widths" in {
    simulate(new MXFP4DotAddBank(widths)) { dut =>
      for (in <- inputs) {
        for (i <- in.a.indices) {
          dut.io.a(i).poke(in.a(i).U)
          dut.io.b(i).poke(in.b(i).U)
        }
        dut.io.scaleA.poke(in.scaleA.U)
        dut.io.scaleB.poke(in.scaleB.U)
        dut.io.c.poke(in.c.U)
        for ((p, i) <- widths.zipWithIndex) {
          withClue(s"${in.name} p=$p scales=${in.scaleA},${in.scaleB} C=${in.c.toHexString}: ") {
            dut.io.y(i).expect(configured(in, p).U(32.W))
          }
        }
      }
    }
  }
}

object ExportMXFP4Vectors extends App {
  import MXFP4Cases._

  require(args.length == 1, "supply an output CSV path")
  val rows = for (in <- inputs; p <- widths) yield {
    val a = in.a.map(_.toHexString).mkString
    val b = in.b.map(_.toHexString).mkString
    f"${in.name},$a,$b,${in.scaleA},${in.scaleB},0x${in.c}%08x,$p,0x${configured(in, p)}%08x,0x${exact(in)}%08x"
  }
  val header = "case,a,b,scale_a,scale_b,c_bits,frac_bits,result_bits,exact_bits"
  val output = Paths.get(args(0))
  Option(output.getParent).foreach(path => Files.createDirectories(path))
  Files.write(output, (header +: rows).mkString("", "\n", "\n").getBytes(UTF_8))
  println(s"Exported ${rows.size} scaled FDA vectors to $output")
}
