package hu.constellation.finder.pipeline

/**
 * Rejects frames that cannot be a night sky before any star detection runs.
 * Without it, bright textured scenes (rooms, a checkerboard on a TV) produce dozens of
 * "stars" and the classifier + matcher can hallucinate a constellation.
 */
object NightSkyGate {
    /** Mean gray level (0-255). Dark sites ~10-25, light-polluted city skies ~30-60. */
    const val MAX_MEAN_BRIGHTNESS = 70.0

    fun looksLikeNightSky(meanBrightness: Double): Boolean = meanBrightness <= MAX_MEAN_BRIGHTNESS
}
