package tensorgauge

import chisel3._
import _root_.circt.stage.ChiselStage
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Paths}
import tensorgauge.fp4._

object EmitDotProducts extends App {
  require(args.forall(_ == "--systemverilog"), "usage: EmitDotProducts [--systemverilog]")
  val systemVerilog = args.contains("--systemverilog")
  val root = Paths.get("generated")
  Files.createDirectories(root)

  def emit(name: String, generator: => RawModule): Unit = {
    val code = if (systemVerilog) ChiselStage.emitSystemVerilog(generator,
      firtoolOpts = Array("-disable-all-randomization", "-strip-debug-info", "-default-layer-specialization=enable"))
      else ChiselStage.emitCHIRRTL(generator)
    val extension = if (systemVerilog) "sv" else "fir"
    val destination = root.resolve(s"$name.$extension")
    Files.write(destination, code.getBytes(UTF_8))
    println(s"Emitted $destination")
  }

  Experiments.configs.foreach(c => emit(c.name, new DotProduct(c.k, c.width, c.intermediateWidth)))
  emit("FP4Decode", new FP4Decode)
  emit("FP4Add", new FP4Add)
  emit("FP4Multiply", new FP4Multiply)
  emit("FP4FMA", new FP4FMA)
  Seq(1, 4, 8).foreach(k => emit(s"FP4DotProduct_K$k", new FP4DotProduct(k)))
  Seq((1, 0), (4, 7), (4, 24), (4, 160)).foreach { case (k, p) =>
    emit(s"FP4DotAdd_K${k}_F$p", new FP4DotAdd(k, p))
    emit(s"FP4SeparatedDotAdd_K${k}_F$p", new FP4SeparatedDotAdd(k, p))
  }
  Seq(0, 7, 24, 160).foreach(p => emit(s"MXFP4DotAdd_K32_F$p", new MXFP4DotAdd(p)))
  Seq(0, 7, 24, 160).foreach(p => emit(s"BF16DotAdd_K16_F$p", new BF16DotAdd(16, p)))
  Seq((1, 1, 1), (2, 2, 3), (2, 3, 4)).foreach { case (m, n, k) =>
    emit(s"FP4Gemm_M${m}_N${n}_K$k", new FP4Gemm(m, n, k))
  }
}
