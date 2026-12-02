package hu.constellation.finder.draw

import hu.constellation.finder.vision.Star
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.random.Random

class TemplateMatcherTest {
    private val templates = ConstellationTemplate.parseAll(File("src/main/assets/constellations.json").readText())
    private val matcher = TemplateMatcher()

    /** Places a template in a 640x480 frame: rotate, scale, translate, optionally mirror. */
    private fun place(t: ConstellationTemplate, angle: Double, scale: Double, tx: Double, ty: Double, mirror: Boolean = false) =
        t.points.mapIndexed { i, p ->
            val x0 = if (mirror) -p.x else p.x
            val x = (x0 * cos(angle) - p.y * sin(angle)) * scale + tx
            val y = (x0 * sin(angle) + p.y * cos(angle)) * scale + ty
            Star(x, y, Math.pow(10.0, -0.4 * t.magnitudes[i]) * 1000)
        }

    private fun background(rng: Random, n: Int) =
        List(n) { Star(rng.nextDouble(640.0), rng.nextDouble(480.0), rng.nextDouble(1.0, 30.0)) }

    @Test fun allTemplatesLoadWithValidLines() {
        assertEquals(setOf("orion", "ursa_major", "cassiopeia", "sagittarius"), templates.keys)
        for (t in templates.values) for ((a, b) in t.lines) {
            assertTrue(a in t.points.indices && b in t.points.indices)
        }
    }

    @Test fun recoversRotatedScaledConstellationAmongDistractors() {
        val rng = Random(1)
        for (t in templates.values) {
            val truth = place(t, angle = 1.1, scale = 260.0, tx = 200.0, ty = 120.0)
            val stars = (truth + background(rng, 15)).shuffled(rng)
            val m = matcher.match(t, stars, 640, 480)
            assertNotNull("no match for ${t.key}", m)
            m!!
            assertEquals(t.points.size, m.matchedCount)
            m.points.zip(truth).forEach { (p, s) -> assertTrue(hypot(p.first - s.x, p.second - s.y) < 1e-6) }
        }
    }

    @Test fun toleratesMissingStarsAndJitter() {
        val rng = Random(2)
        val t = templates.getValue("orion")
        val truth = place(t, angle = -0.4, scale = 300.0, tx = 250.0, ty = 80.0)
            .map { Star(it.x + rng.nextDouble(-2.0, 2.0), it.y + rng.nextDouble(-2.0, 2.0), it.brightness) }
        val missing = setOf(3, 7) // Mintaka, Meissa
        val present = t.points.indices.filter { it !in missing }
        val stars = present.map { truth[it] } + background(rng, 10)
        val m = matcher.match(t, stars, 640, 480)
        assertNotNull(m)
        m!!
        // Every visible star is assigned to its own detection (a background star may coincidentally
        // sit where a missing star should be, so the missing ones are not asserted).
        present.forEachIndexed { detIdx, tIdx -> assertEquals("template star $tIdx", detIdx, m.matchedStar[tIdx]) }
        assertTrue(m.matchedCount >= present.size)
    }

    @Test fun randomFieldDoesNotMatch() {
        val stars = background(Random(3), 6)
        assertNull(matcher.match(templates.getValue("orion"), stars))
    }

    @Test fun mirroredShapeIsNotAFullMatch() {
        // A reflection is not a similarity transform: the mirrored Big Dipper must not fit perfectly.
        val t = templates.getValue("ursa_major")
        val mirrored = place(t, angle = 0.3, scale = 280.0, tx = 400.0, ty = 100.0, mirror = true)
        val m = matcher.match(t, mirrored)
        assertTrue(m == null || m.matchedCount < t.points.size)
    }


    /** Realistic sky: random pose, 2 px jitter, [missing] constellation stars dropped, 15 faint background stars. */
    private fun realisticSky(t: ConstellationTemplate, rng: Random, missing: Int): List<Star> {
        val scale = rng.nextDouble(150.0, 380.0)
        val placed = place(t, rng.nextDouble(0.0, 6.28), scale, rng.nextDouble(40.0, 600.0 - scale), rng.nextDouble(40.0, 440.0 - scale * 0.8))
        val drop = placed.indices.shuffled(rng).take(missing).toSet()
        val jittered = placed.filterIndexed { i, _ -> i !in drop }
            .map { Star(it.x + rng.nextDouble(-2.0, 2.0), it.y + rng.nextDouble(-2.0, 2.0), it.brightness) }
        return (jittered + background(rng, 15)).shuffled(rng)
    }

    private fun matchRate(t: ConstellationTemplate, missing: Int, seed: Int): Double {
        val rng = Random(seed)
        return (1..100).count { matcher.match(t, realisticSky(t, rng, missing), 640, 480) != null } / 100.0
    }

    @Test fun denseRandomFieldsRarelyMatch() {
        // 30 bright spots (the detector's maximum) at random: the situation of the drawn-snapshot false positive.
        val rng = Random(10)
        var falseMatches = 0
        var trials = 0
        repeat(150) {
            val stars = List(30) { Star(rng.nextDouble(640.0), rng.nextDouble(480.0), rng.nextDouble(1.0, 100.0)) }
            for (t in templates.values) { trials++; if (matcher.match(t, stars, 640, 480) != null) falseMatches++ }
        }
        val rate = falseMatches.toDouble() / trials
        assertTrue("false match rate $rate ($falseMatches/$trials)", rate < 0.02)
    }

    @Test fun completeConstellationsAreFound() {
        for (t in templates.values) {
            val rate = matchRate(t, missing = 0, seed = 11)
            assertTrue("${t.key}: $rate", rate >= 0.95)
        }
    }

    @Test fun largerConstellationsToleratesOneMissingStar() {
        // Cassiopeia is excluded on purpose: 4 of 5 points among 15 field stars is statistically
        // indistinguishable from chance, so the matcher (correctly) refuses it.
        for (key in listOf("orion", "ursa_major", "sagittarius")) {
            val rate = matchRate(templates.getValue(key), missing = 1, seed = 12)
            assertTrue("$key: $rate", rate >= 0.85)
        }
    }

    @Test fun binomialTailIsCorrect() {
        assertEquals(1.0, TemplateMatcher.binomialTail(5, 0, 0.3), 1e-12)
        assertEquals(0.3 * 0.3 * 0.3, TemplateMatcher.binomialTail(3, 3, 0.3), 1e-12)
        assertEquals(1 - 0.7 * 0.7, TemplateMatcher.binomialTail(2, 1, 0.3), 1e-12)
        assertEquals(0.0, TemplateMatcher.binomialTail(2, 3, 0.3), 1e-12)
    }
}
