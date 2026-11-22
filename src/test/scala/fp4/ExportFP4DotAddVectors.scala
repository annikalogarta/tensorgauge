package tensorgauge.fp4

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Paths}

/** Produces the bit-pattern fixture consumed by the Python reference tests. */
object ExportFP4DotAddVectors extends App {
  require(args.length == 1, "supply an output CSV path")

  val directed = Seq(
    ("basic", Seq(4, 3), Seq(3, 2), 0L, Seq(0, 1, 7)),
    ("signed_truncation", Seq(11), Seq(2), 0L, Seq(0, 1)),
    ("cancellation", Seq(7, 1, 15, 0), Seq(7, 1, 7, 0), 0L, Seq(0, 3, 7)),
    ("c_in_alignment", Seq(7, 1, 0, 0), Seq(7, 1, 0, 0), 0xc2100000L, Seq(0, 3, 7)),
    ("subnormal_after_cancellation", Seq(7, 15, 0, 0), Seq(7, 7, 0, 0), 1L, Seq(24, 153, 154, 160)),
    ("lower_even_tie", Seq(2), Seq(2), 0x4b800000L, Seq(23, 24, 160)),
    ("upper_even_tie", Seq(2), Seq(2), 0x4b800001L, Seq(23, 24, 160)),
    ("rounding_carry", Seq(1), Seq(2), 0x4b7fffffL, Seq(24, 160)),
    ("signed_zero", Seq(8), Seq(7), 0x80000000L, Seq(0, 160)),
    ("negative_subnormal", Seq(8), Seq(7), 0x80000003L, Seq(0, 1, 160)),
    ("positive_infinity", Seq(7), Seq(7), 0x7f800000L, Seq(0)),
    ("negative_infinity", Seq(7), Seq(7), 0xff800000L, Seq(160)),
    ("canonical_nan", Seq(7), Seq(7), 0xffa12345L, Seq(0)),
    ("maximum_c", Seq(7), Seq(7), 0x7f7fffffL, Seq(0, 23, 160)),
    ("carry_headroom", Seq.fill(64)(7), Seq.fill(64)(7), 0x45100000L, Seq(0, 7, 160))
  )

  // Replay an initial subset of the K=4 RTL suite's full-range C cases.
  val rtlRandom = new scala.util.Random(20261120L)
  val rtlCases = (0 until 16).map { i =>
    val a = Seq.fill(4)(rtlRandom.nextInt(16))
    val b = Seq.fill(4)(rtlRandom.nextInt(16))
    val c = rtlRandom.nextInt().toLong & 0xffffffffL
    (s"rtl_seeded_$i", a, b, c, Seq(0, 3, 7, 24, 160))
  }

  val rows = for {
    (name, a, b, c, widths) <- directed ++ rtlCases
    width <- widths
  } yield {
    val actual = FP4DotAddReference(a, b, c, width)
    val exact = FP4DotAddReference.exact(a, b, c)
    f"$name,${a.map(_.toHexString).mkString},${b.map(_.toHexString).mkString},0x$c%08x,$width,0x$actual%08x,0x$exact%08x"
  }
  val header = "case,a,b,c_bits,frac_bits,result_bits,exact_bits"
  Files.write(Paths.get(args(0)), (header +: rows).mkString("", "\n", "\n").getBytes(UTF_8))
}
