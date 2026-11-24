package tensorgauge.fp4

/** Independent dyadic model of the FP32 boundary between the FP4 dot and addition. */
object FP4SeparatedDotAddReference {
  def apply(a: Seq[Int], b: Seq[Int], c: Long, fracBits: Int): Long = {
    Binary32.checked(c)
    val dot = FP4DotAddReference(a, b, 0L, fracBits)
    if (Binary32.isNaN(c)) Binary32.quietNaN
    else if (Binary32.isInfinity(c)) c
    else Binary32.round(Binary32.sum(Seq(Binary32.decodeFinite(dot), Binary32.decodeFinite(c))))
  }
}
