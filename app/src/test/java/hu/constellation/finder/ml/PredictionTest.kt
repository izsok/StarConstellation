package hu.constellation.finder.ml

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

class PredictionTest {
    private val labels = listOf("orion", "ursa_major", "cassiopeia", "sagittarius", "none")

    @Test fun picksArgmax() {
        val p = Prediction.fromProbabilities(labels, floatArrayOf(0.1f, 0.6f, 0.1f, 0.1f, 0.1f))
        assertEquals("ursa_major", p.label)
        assertEquals(0.6f, p.confidence, 1e-6f)
    }

    @Test fun noneIsNotAConstellation() {
        assertFalse(Prediction.fromProbabilities(labels, floatArrayOf(0f, 0f, 0f, 0f, 1f)).isConstellation)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMismatchedLabelCount() {
        Prediction.fromProbabilities(labels, floatArrayOf(1f, 0f))
    }

    @Test fun smootherAveragesLastWindow() {
        val s = PredictionSmoother(window = 2)
        s.add(floatArrayOf(1f, 0f))
        assertArrayEquals(floatArrayOf(0.5f, 0.5f), s.add(floatArrayOf(0f, 1f)), 1e-6f)
        assertArrayEquals(floatArrayOf(0f, 1f), s.add(floatArrayOf(0f, 1f)), 1e-6f) // first one dropped
        s.reset()
        assertArrayEquals(floatArrayOf(1f, 0f), s.add(floatArrayOf(1f, 0f)), 1e-6f)
    }
}
