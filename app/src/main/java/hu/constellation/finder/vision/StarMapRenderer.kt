package hu.constellation.finder.vision

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Turns detected stars into the classifier's input image (SIZE x SIZE, 0 or 255 per pixel).
 *
 * Must stay byte-identical to `training/constellation_ml/render.py` – the model was trained
 * on that output. `StarMapRendererTest` checks a golden fixture written by the Python tests.
 */
object StarMapRenderer {
    const val SIZE = 224
    const val MAX_STARS = 25
    private const val MIN_RADIUS = 1.0
    private const val RADIUS_GAIN = 3.0

    fun render(stars: List<Star>, width: Int, height: Int, size: Int = SIZE, maxStars: Int = MAX_STARS): ByteArray {
        val out = ByteArray(size * size)
        val side = min(width, height).toDouble()
        val ox = (width - side) / 2.0
        val oy = (height - side) / 2.0

        val kept = stars
            .filter { it.x >= ox && it.x < ox + side && it.y >= oy && it.y < oy + side && it.brightness > 0 }
            .sortedByDescending { it.brightness } // stable, like Python's sort
            .take(maxStars)
        if (kept.isEmpty()) return out

        val bMax = kept[0].brightness
        val scale = size / side
        for (s in kept) {
            val cx = (s.x - ox) * scale
            val cy = (s.y - oy) * scale
            val r = MIN_RADIUS + RADIUS_GAIN * sqrt(s.brightness / bMax)
            val r2 = r * r
            val c0 = max(0, floor(cx - r).toInt())
            val c1 = min(size - 1, ceil(cx + r).toInt())
            val row0 = max(0, floor(cy - r).toInt())
            val row1 = min(size - 1, ceil(cy + r).toInt())
            for (row in row0..row1) {
                val dy = row - cy
                for (col in c0..c1) {
                    val dx = col - cx
                    if (dx * dx + dy * dy <= r2) out[row * size + col] = 255.toByte()
                }
            }
        }
        return out
    }
}
