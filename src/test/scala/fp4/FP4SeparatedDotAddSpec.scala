package tensorgauge.fp4

import chisel3._
import chisel3.simulator.scalatest.ChiselSim
import _root_.circt.stage.ChiselStage
import org.scalatest.freespec.AnyFreeSpec

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Paths}

private[fp4] object SeparatedDotAddCases {
  final case class Input(a: Seq[Int], b: Seq[Int], c: Long)
  val widthsByK = Seq(
    1 -> Seq(0, 1, 7, 24), 2 -> Seq(0, 3, 7), 4 -> Seq(0, 3, 7, 24, 160),
    8 -> Seq(0, 7, 24), 64 -> Seq(0, 7)
  )

  def inputs(k: Int): Seq[Input] = {
    val directed = Seq(
      Input(Seq(3), Seq(2), 0xbfc00000L),
      Input(Seq(2), Seq(2), 0x4b800000L),
      Input(Seq(2), Seq(2), 0x4b800001L),
      Input(Seq(10), Seq(2), 0x4b800000L),
      Input(Seq(0), Seq(7), 0x80000000L),
      Input(Seq(8), Seq(7), 0x80000001L),
      Input(Seq(7), Seq(7), 0x7f800000L),
      Input(Seq(7), Seq(7), 0xff800000L),
      Input(Seq(7), Seq(7), 0xffa12345L),
      Input(Seq(2, 2), Seq(2, 2), 0x40800000L),
      Input(Seq(4, 1), Seq(2, 1), 0x4c000000L),
      Input(Seq(11, 9), Seq(2, 1), 0x4c000000L),
      Input(Seq(7, 15), Seq(7, 7), 1L),
      Input(Seq(7, 15, 1), Seq(7, 7, 1), 0L)
    ).filter(_.a.size <= k).map(in => Input(in.a.padTo(k, 0), in.b.padTo(k, 0), in.c))
    val random = new scala.util.Random(20261130L + k)
    val seeded = Seq.fill(128) {
      val a = Seq.fill(k)(random.nextInt(16))
      val b = Seq.fill(k)(random.nextInt(16))
      Input(a, b, random.nextInt().toLong & 0xffffffffL)
    }
    directed ++ Seq(Input(Seq.fill(k)(7), Seq.fill(k)(7), 0L)) ++ seeded
  }
}

class FP4SeparatedDotAddSpec extends AnyFreeSpec {
  import SeparatedDotAddCases._

  "C participates only after the product group is rounded" in {
    assert(FP4SeparatedDotAddReference(Seq(2, 2), Seq(2, 2), 0x40800000L, 0) == 0x40c00000L)
    assert(FP4DotAddReference(Seq(2, 2), Seq(2, 2), 0x40800000L, 0) == 0x40800000L)
    assert(FP4SeparatedDotAddReference(Seq(3), Seq(2), 0xbfc00000L, 0) == 0xbf000000L)
    assert(FP4DotAddReference(Seq(3), Seq(2), 0xbfc00000L, 0) == 0L)
  }

  "the dyadic model agrees with independently rounded JVM binary32 addition" in {
    for ((k, widths) <- widthsByK; Input(a, b, c) <- inputs(k); p <- widths) {
      val dot = FP4DotAddReference(a, b, 0L, p)
      val sum = Binary32.toFloat(dot) + Binary32.toFloat(c)
      val expected = if (sum.isNaN) Binary32.quietNaN
        else if (sum == 0.0f) 0L else Binary32.fromFloat(sum)
      withClue(s"K=$k p=$p C=0x${c.toHexString}: ") {
        assert(FP4SeparatedDotAddReference(a, b, c, p) == expected)
        if (p >= 7) assert(expected == FP4DotAddReference.exact(a, b, c))
      }
    }
  }

  "the SDA elaborates and validates its parameter bounds" in {
    val firrtl = ChiselStage.emitCHIRRTL(new FP4SeparatedDotAdd(4, 7))
    assert(firrtl.contains("FP4SeparatedDotAdd_K4_F7"))
    Seq((0, 7), (65, 7), (4, -1), (4, 161)).foreach { case (k, p) =>
      intercept[IllegalArgumentException](ChiselStage.emitCHIRRTL(new FP4SeparatedDotAdd(k, p)))
    }
  }
}

private[fp4] class SeparatedDotAddBank(val k: Int, val widths: Seq[Int]) extends Module {
  override def desiredName: String = s"SeparatedDotAddBank_K$k"
  val io = IO(new Bundle {
    val a = Input(Vec(k, UInt(4.W)))
    val b = Input(Vec(k, UInt(4.W)))
    val c = Input(UInt(32.W))
    val y = Output(Vec(widths.size, UInt(32.W)))
  })

  for ((p, i) <- widths.zipWithIndex) {
    val unit = Module(new FP4SeparatedDotAdd(k, p))
    unit.io.a := io.a
    unit.io.b := io.b
    unit.io.c := io.c
    io.y(i) := unit.io.y
  }
}

class FP4SeparatedDotAddRTLSpec extends AnyFreeSpec with ChiselSim {
  import SeparatedDotAddCases._

  for ((k, widths) <- widthsByK) {
    s"SDA matches the Scala reference for K=$k across ${widths.mkString(",")} FracBits" in {
      simulate(new SeparatedDotAddBank(k, widths)) { dut =>
        for (Input(a, b, c) <- inputs(k)) {
          for (i <- a.indices) {
            dut.io.a(i).poke(a(i).U)
            dut.io.b(i).poke(b(i).U)
          }
          dut.io.c.poke(c.U(32.W))
          for ((p, i) <- widths.zipWithIndex) {
            withClue(s"K=$k p=$p a=$a b=$b C=0x${c.toHexString}: ") {
              dut.io.y(i).expect(FP4SeparatedDotAddReference(a, b, c, p).U(32.W))
            }
          }
        }
      }
    }
  }
}

/** Emit the same checks as a simulator-independent SystemVerilog testbench. */
object EmitSeparatedDotAddCheck extends App {
  import SeparatedDotAddCases._

  require(args.length == 1, "supply an output directory")
  val directory = Files.createDirectories(Paths.get(args(0)))
  for ((k, widths) <- widthsByK) {
    val name = s"SeparatedDotAddBank_K$k"
    val rtl = ChiselStage.emitSystemVerilog(new SeparatedDotAddBank(k, widths),
      firtoolOpts = Array("-disable-all-randomization", "-strip-debug-info", "-default-layer-specialization=enable"))
    val ports = (0 until k).flatMap(i => Seq(s"a_$i" -> 4, s"b_$i" -> 4)) ++
      Seq("c" -> 32) ++ widths.indices.map(i => s"y_$i" -> 32)
    val declarations = ports.map { case (port, width) => s"logic [${width - 1}:0] $port;" }
    val connections = ports.map { case (port, _) => s".io_$port($port)" }
    val cases = inputs(k)
    val checks = cases.zipWithIndex.flatMap { case (Input(a, b, c), index) =>
      val assign = (0 until k).map(i => s"a_$i = 4'd${a(i)}; b_$i = 4'd${b(i)};") :+
        f"c = 32'h$c%08x; #1;"
      val verify = widths.zipWithIndex.map { case (p, lane) =>
        val expected = FP4SeparatedDotAddReference(a, b, c, p)
        f"""if (y_$lane !== 32'h$expected%08x) $$fatal(1, "K=$k p=$p vector=$index got=%%h", y_$lane);"""
      }
      assign ++ verify
    }
    val tb = Seq("module tb;") ++ declarations ++
      Seq(s"$name dut(${connections.mkString(", ")});", "initial begin") ++ checks ++
      Seq(s"""$$display("SDA K=$k passed ${cases.size * widths.size} bit comparisons");""",
        "$finish;", "end", "endmodule")
    Files.write(directory.resolve(s"$name.sv"), rtl.getBytes(UTF_8))
    Files.write(directory.resolve(s"tb_$k.sv"), tb.mkString("", "\n", "\n").getBytes(UTF_8))
  }
}
