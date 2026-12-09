package tensorgauge.fp4

import chisel3._
import chisel3.simulator.scalatest.ChiselSim
import _root_.circt.stage.ChiselStage
import org.scalatest.freespec.AnyFreeSpec

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Paths}
import scala.util.Random

private[fp4] object BF16Cases {
  final case class VectorCase(name: String, a: Seq[Int], b: Seq[Int], c: Long)
  val widths = Seq(0, 1, 7, 15, 24, 32, 160)
  val groupSizes = Seq(4, 16)

  val directed = Seq(
    VectorCase("alignment", Seq(0x3fc0), Seq(0x3f80), 0xbf800000L),
    VectorCase("product_lsb", Seq(0x3fff), Seq(0x3fff), 0L),
    VectorCase("tie_down", Seq(0x3f80), Seq(0x3f80), 0x4b800000L),
    VectorCase("tie_up", Seq(0x3f80), Seq(0x3f80), 0x4b800001L),
    VectorCase("subnormal_tie_down", Seq(0x0001), Seq(0x3700), 0L),
    VectorCase("subnormal_tie_up", Seq(0x0003), Seq(0x3700), 0L),
    VectorCase("subnormal", Seq(0x0001), Seq(0x3780), 0L),
    VectorCase("negative_subnormal", Seq(0x8001), Seq(0x3780), 0L),
    VectorCase("minimum_product", Seq(0x0001), Seq(0x0001), 1L),
    VectorCase("overflow", Seq(0x7f7f), Seq(0x7f7f), 0L),
    VectorCase("negative_overflow", Seq(0xff7f), Seq(0x7f7f), 0L),
    VectorCase("large_cancellation", Seq(0x7f7f, 0xff7f, 0x0001), Seq(0x7f7f, 0x7f7f, 0x3f80), 1L),
    VectorCase("nan_operand", Seq(0x7f81), Seq(0x3f80), 0x7f800000L),
    VectorCase("nan_accumulator", Seq(0x7f80), Seq(0x3f80), 0xff812345L),
    VectorCase("inf_times_zero", Seq(0x7f80), Seq(0x8000), 0L),
    VectorCase("zero_times_inf", Seq(0x0000), Seq(0xff80), 0L),
    VectorCase("opposite_products", Seq(0x7f80, 0x7f80), Seq(0x3f80, 0xbf80), 0L),
    VectorCase("opposite_accumulator", Seq(0xff80), Seq(0x3f80), 0x7f800000L),
    VectorCase("reinforcing_infinities", Seq(0xff80), Seq(0xbf80), 0x7f800000L),
    VectorCase("negative_infinity", Seq(0xff80), Seq(0x0001), 0L),
    VectorCase("negative_infinite_c", Seq(0x7f7f), Seq(0x7f7f), 0xff800000L),
    VectorCase("negative_zero", Seq(0x8000), Seq(0x3f80), 0x80000000L)
  )

  def inputs(k: Int): Seq[VectorCase] = {
    val rng = new Random(20261215L + k)
    val padded = directed.map(in => in.copy(a = in.a.padTo(k, 0), b = in.b.padTo(k, 0)))
    padded ++ (0 until 96).map { i =>
      val moderate = i % 2 == 0
      def nextCode(): Int =
        if (moderate) (rng.nextInt(2) << 15) | ((110 + rng.nextInt(35)) << 7) | rng.nextInt(128)
        else rng.nextInt(65536)
      val a = Seq.fill(k)(nextCode())
      val b = Seq.fill(k)(nextCode())
      val c = if (moderate) Binary32.fromFloat(rng.nextGaussian().toFloat)
        else rng.nextInt().toLong & 0xffffffffL
      VectorCase(s"seeded_$i", a, b, c)
    }
  }

  def configured(in: VectorCase, p: Int): Long = BF16DotAddReference(in.a, in.b, in.c, p)
  def exact(in: VectorCase): Long = BF16DotAddReference.exact(in.a, in.b, in.c)
}

class BF16DotAddSpec extends AnyFreeSpec {
  import BF16Cases._

  "directed exact output covers BF16 specials, FP32 rounding and wide cancellation" in {
    val expected = Seq(
      0x3f000000L, 0x407e0100L, 0x4b800000L, 0x4b800002L, 0L, 2L, 1L,
      0x80000001L, 1L, 0x7f800000L, 0xff800000L, 0x00010001L,
      0x7fc00000L, 0x7fc00000L, 0x7fc00000L, 0x7fc00000L, 0x7fc00000L,
      0x7fc00000L, 0x7f800000L, 0xff800000L, 0xff800000L, 0L
    )
    for ((in, bits) <- directed.zip(expected)) withClue(in.name) { assert(exact(in) == bits) }
  }

  "alignment truncates BF16 products and FP32 C at the configured precision" in {
    val cases = directed.map(in => in.name -> in).toMap
    assert(configured(cases("alignment"), 0) == 0L)
    assert(configured(cases("alignment"), 1) == 0x3f000000L)
    assert(configured(cases("product_lsb"), 14) == 0x407e0000L)
    assert(configured(cases("product_lsb"), 15) == 0x407e0100L)
    assert(configured(cases("large_cancellation"), 160) == 0L)
  }

  "single-lane exact output agrees with Java's correctly rounded float FMA" in {
    val rng = new Random(20261215L)
    for (_ <- 0 until 1024) {
      val a = rng.nextInt(65536)
      val b = rng.nextInt(65536)
      val c = rng.nextInt().toLong & 0xffffffffL
      val fma = Math.fma(Binary32.toFloat(a.toLong << 16), Binary32.toFloat(b.toLong << 16), Binary32.toFloat(c))
      val expected = if (fma.isNaN) Binary32.quietNaN else if (fma == 0.0f) 0L else Binary32.fromFloat(fma)
      assert(BF16DotAddReference.exact(Seq(a), Seq(b), c) == expected)
    }
  }

  "BF16 validates operands and elaborates across the supported group sizes" in {
    for (k <- Seq(1, 16, 64))
      assert(ChiselStage.emitCHIRRTL(new BF16DotAdd(k, 7)).contains(s"BF16DotAdd_K${k}_F7"))
    intercept[IllegalArgumentException](ChiselStage.emitCHIRRTL(new BF16DotAdd(0, 7)))
    intercept[IllegalArgumentException](ChiselStage.emitCHIRRTL(new BF16DotAdd(1, 161)))
    intercept[IllegalArgumentException](BF16DotAddReference.exact(Seq(65536), Seq(0)))
    intercept[IllegalArgumentException](BF16DotAddReference.exact(Seq(0), Seq.empty))
    intercept[IllegalArgumentException](BF16DotAddReference(Seq(0), Seq(0), 0L, -1))
  }
}

private class BF16DotAddBank(k: Int, widths: Seq[Int]) extends Module {
  val io = IO(new Bundle {
    val a = Input(Vec(k, UInt(16.W)))
    val b = Input(Vec(k, UInt(16.W)))
    val c = Input(UInt(32.W))
    val y = Output(Vec(widths.size, UInt(32.W)))
  })

  for ((p, i) <- widths.zipWithIndex) {
    val fda = Module(new BF16DotAdd(k, p))
    fda.io.a := io.a
    fda.io.b := io.b
    fda.io.c := io.c
    io.y(i) := fda.io.y
  }
}

class BF16DotAddRTLSpec extends AnyFreeSpec with ChiselSim {
  import BF16Cases._

  for (k <- groupSizes) {
    s"BF16 FDA RTL matches the Scala oracle at K=$k across all seven widths" in {
      simulate(new BF16DotAddBank(k, widths)) { dut =>
        for (in <- inputs(k)) {
          for (i <- in.a.indices) {
            dut.io.a(i).poke(in.a(i).U)
            dut.io.b(i).poke(in.b(i).U)
          }
          dut.io.c.poke(in.c.U)
          for ((p, i) <- widths.zipWithIndex) {
            withClue(s"${in.name} K=$k FracBits=$p C=${in.c.toHexString}: ") {
              dut.io.y(i).expect(configured(in, p).U(32.W))
            }
          }
        }
      }
    }
  }
}

object ExportBF16Vectors extends App {
  import BF16Cases._

  require(args.length == 1, "supply an output CSV path")
  val rows = for (k <- groupSizes; in <- inputs(k); p <- widths) yield {
    val a = in.a.map(x => f"$x%04x").mkString(" ")
    val b = in.b.map(x => f"$x%04x").mkString(" ")
    f"${in.name},$k,$a,$b,0x${in.c}%08x,$p,0x${configured(in, p)}%08x,0x${exact(in)}%08x"
  }
  val header = "case,k,a,b,c_bits,frac_bits,result_bits,exact_bits"
  val output = Paths.get(args(0))
  Option(output.getParent).foreach(path => Files.createDirectories(path))
  Files.write(output, (header +: rows).mkString("", "\n", "\n").getBytes(UTF_8))
  println(s"Exported ${rows.size} BF16 FDA vectors to $output")
}
