package hu.constellation.finder.draw

import hu.constellation.finder.vision.Star
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Step 3a – fits a constellation template onto detected stars with a similarity transform
 * (translation + rotation + uniform scale; never a reflection).
 *
 * Hypotheses: every ordered pair of the template's brightest stars is mapped onto every
 * ordered pair of the brightest detected stars. The hypothesis that lands the most template
 * stars near a detected star (ties: smallest error) wins – a small, exhaustive RANSAC.
 * Each detected star can be assigned to at most one template star.
 *
 * Acceptance is chance-adjusted ("a contrario"): the two anchor stars match by construction,
 * so only the other matches count as evidence. From the star density we compute the chance p
 * that a template star lands near *some* detected star at random, and accept only if
 *     NFA = (#hypotheses) * P[Binomial(n - 2, p) >= matched - 2]  <=  maxFalseAlarms.
 * Without this, a dense field of 30 random spots "matched" a constellation 94% of the time.
 */
class TemplateMatcher(
    private val anchorTemplateStars: Int = 3,
    private val anchorDetectedStars: Int = 12,
    /** Match tolerance as a fraction of the fitted figure size. */
    private val tolerance: Double = 0.03,
    private val minFigurePx: Double = 20.0,
    private val minMatchedFraction: Double = 0.6,
    /** Expected number of chance matches we tolerate over all hypotheses. */
    private val maxFalseAlarms: Double = 0.05,
) {
    data class Match(
        val template: ConstellationTemplate,
        /** Final position of each template star in frame pixels (snapped to a detected star if matched). */
        val points: List<Pair<Double, Double>>,
        /** Index into the detected star list for each template star, or null if it was not found. */
        val matchedStar: List<Int?>,
        val matchedCount: Int,
        /** Number of false alarms: how many equally good fits pure chance would produce. Lower = surer. */
        val falseAlarms: Double,
    )

    /**
     * @param frameWidth / frameHeight size of the image the stars come from (for the star density);
     *        defaults to the stars' bounding box.
     */
    fun match(template: ConstellationTemplate, stars: List<Star>, frameWidth: Int = 0, frameHeight: Int = 0): Match? {
        val n = template.points.size
        if (n < 2 || stars.size < 2) return null
        val required = max(3, ceil(minMatchedFraction * n).toInt()).coerceAtMost(n)

        val anchorsT = template.magnitudes.indices.sortedBy { template.magnitudes[it] }.take(anchorTemplateStars)
        val anchorsD = stars.indices.sortedByDescending { stars[it].brightness }.take(anchorDetectedStars)

        var bestScore = -1
        var bestError = Double.MAX_VALUE
        var bestTol = 0.0
        var hypotheses = 0
        var best: Pair<List<Pair<Double, Double>>, List<Int?>>? = null

        for (ti in anchorsT) for (tj in anchorsT) {
            if (ti == tj) continue
            val tvx = template.points[tj].x - template.points[ti].x
            val tvy = template.points[tj].y - template.points[ti].y
            val tLen2 = tvx * tvx + tvy * tvy
            if (tLen2 < 1e-9) continue
            for (da in anchorsD) for (db in anchorsD) {
                if (da == db) continue
                val dvx = stars[db].x - stars[da].x
                val dvy = stars[db].y - stars[da].y
                // z = d / t as complex numbers: rotation + scale.
                val zr = (dvx * tvx + dvy * tvy) / tLen2
                val zi = (dvy * tvx - dvx * tvy) / tLen2
                val figurePx = hypot(zr, zi) // template is normalised to size 1
                if (figurePx < minFigurePx) continue
                val tol = max(4.0, tolerance * figurePx)
                hypotheses++

                var score = 0
                var error = 0.0
                val projected = ArrayList<Pair<Double, Double>>(n)
                val matched = ArrayList<Int?>(n)
                val used = BooleanArray(stars.size)
                for (p in template.points) {
                    val px = p.x - template.points[ti].x
                    val py = p.y - template.points[ti].y
                    val x = stars[da].x + px * zr - py * zi
                    val y = stars[da].y + px * zi + py * zr
                    val (idx, dist) = nearestUnused(stars, used, x, y)
                    if (idx >= 0 && dist <= tol) {
                        used[idx] = true
                        score++
                        error += dist / tol
                        projected += stars[idx].x to stars[idx].y
                        matched += idx
                    } else {
                        error += 1.0
                        projected += x to y
                        matched += null
                    }
                }
                if (score > bestScore || (score == bestScore && error < bestError)) {
                    bestScore = score
                    bestError = error
                    bestTol = tol
                    best = projected to matched
                }
            }
        }
        val (points, matched) = best ?: return null
        if (bestScore < required) return null

        val area = if (frameWidth > 0 && frameHeight > 0) frameWidth.toDouble() * frameHeight else boundingArea(stars)
        val pChance = min(1.0, stars.size * PI * bestTol * bestTol / max(area, 1.0))
        val falseAlarms = hypotheses * binomialTail(n - 2, bestScore - 2, pChance)
        if (falseAlarms > maxFalseAlarms) return null
        return Match(template, points, matched, bestScore, falseAlarms)
    }

    private fun boundingArea(stars: List<Star>): Double =
        (stars.maxOf { it.x } - stars.minOf { it.x }) * (stars.maxOf { it.y } - stars.minOf { it.y })

    companion object {
        /** P[X >= k] for X ~ Binomial(n, p). */
        fun binomialTail(n: Int, k: Int, p: Double): Double {
            if (k <= 0) return 1.0
            if (k > n) return 0.0
            var sum = 0.0
            var coef = 1.0 // C(n, i), built incrementally
            for (i in 0..n) {
                if (i > 0) coef = coef * (n - i + 1) / i
                if (i >= k) sum += coef * p.pow(i) * (1 - p).pow(n - i)
            }
            return sum.coerceIn(0.0, 1.0)
        }
    }

    private fun nearestUnused(stars: List<Star>, used: BooleanArray, x: Double, y: Double): Pair<Int, Double> {
        var bi = -1
        var bd = Double.MAX_VALUE
        for (i in stars.indices) {
            if (used[i]) continue
            val d = hypot(stars[i].x - x, stars[i].y - y)
            if (d < bd) { bd = d; bi = i }
        }
        return bi to bd
    }
}
