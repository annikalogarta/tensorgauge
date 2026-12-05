package tensorgauge.fp4

/** Dyadic reference for one pair of MXFP4 scaling blocks. */
object MXFP4DotAddReference {
  import Binary32.Dyadic

  private def terms(a: Seq[Int], b: Seq[Int], scaleA: Int, scaleB: Int, c: Long)
      : Either[Long, Seq[Dyadic]] = {
    require(a.size == 32 && b.size == 32, "MXFP4 requires 32 codes per block")
    require(0 <= scaleA && scaleA <= 255 && 0 <= scaleB && scaleB <= 255,
      "MXFP4 scales must be unsigned bytes")
    val products = FP4DotAddReference.products(a, b, scaleA + scaleB - 256)
    val accumulator = FP4DotAddReference.exceptional(c)
    if (scaleA == 255 || scaleB == 255) Left(Binary32.quietNaN)
    else accumulator match {
      case Some(bits) => Left(bits)
      case None => Right(products :+ Binary32.decodeFinite(c))
    }
  }

  def apply(a: Seq[Int], b: Seq[Int], scaleA: Int, scaleB: Int, c: Long, fracBits: Int): Long = {
    require(0 <= fracBits && fracBits <= FP4DotAddReference.maxFracBits, "fracBits must be in 0..160")
    terms(a, b, scaleA, scaleB, c).fold(identity, FP4DotAddReference.aligned(_, fracBits))
  }

  def exact(a: Seq[Int], b: Seq[Int], scaleA: Int, scaleB: Int, c: Long): Long =
    terms(a, b, scaleA, scaleB, c).fold(identity, terms => Binary32.round(Binary32.sum(terms)))
}
