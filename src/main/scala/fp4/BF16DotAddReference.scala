package tensorgauge.fp4

/** Bit-exact BF16 FDA oracle using arbitrary-precision dyadic products. */
object BF16DotAddReference {
  import Binary32.Dyadic

  private def widen(bits: Int): Long = {
    require(0 <= bits && bits <= 0xffff, "BF16 encoding must fit 16 bits")
    bits.toLong << 16
  }

  private def terms(a: Seq[Int], b: Seq[Int], c: Long): Either[Long, Seq[Dyadic]] = {
    require(a.nonEmpty && a.size == b.size && a.size <= FP4DotAddReference.maxGroupSize,
      "equal operand lengths in 1..64 required")
    val finite = Vector.newBuilder[Dyadic]
    var invalid = Binary32.isNaN(c)
    var infinities = Set.empty[Long]
    if (Binary32.isInfinity(c)) infinities += c
    else if (!invalid) finite += Binary32.decodeFinite(c)

    for ((aBits, bBits) <- a.zip(b)) {
      val x = widen(aBits)
      val y = widen(bBits)
      if (Binary32.isNaN(x) || Binary32.isNaN(y)) invalid = true
      else if (Binary32.isInfinity(x) || Binary32.isInfinity(y)) {
        if ((x & 0x7fffffffL) == 0L || (y & 0x7fffffffL) == 0L) invalid = true
        else infinities += Binary32.positiveInfinity | ((x ^ y) & 0x80000000L)
      } else {
        val lhs = Binary32.decodeFinite(x)
        val rhs = Binary32.decodeFinite(y)
        finite += Dyadic(lhs.coefficient * rhs.coefficient, lhs.exponent + rhs.exponent)
      }
    }

    if (invalid || infinities.size > 1) Left(Binary32.quietNaN)
    else infinities.headOption.toLeft(finite.result())
  }

  def apply(a: Seq[Int], b: Seq[Int], c: Long, fracBits: Int): Long = {
    require(0 <= fracBits && fracBits <= FP4DotAddReference.maxFracBits, "fracBits must be in 0..160")
    terms(a, b, c).fold(identity, FP4DotAddReference.aligned(_, fracBits))
  }

  def exact(a: Seq[Int], b: Seq[Int], c: Long = 0L): Long =
    terms(a, b, c).fold(identity, values => Binary32.round(Binary32.sum(values)))
}
