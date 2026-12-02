package hu.constellation.finder.pipeline

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NightSkyGateTest {
    @Test fun darkFrameIsNightSky() {
        assertTrue(NightSkyGate.looksLikeNightSky(meanBrightness = 18.0))
        assertTrue(NightSkyGate.looksLikeNightSky(meanBrightness = 45.0)) // light-polluted city sky
    }

    @Test fun brightIndoorOrDaylightFrameIsRejected() {
        // Emulator's virtual room scene / a lit room / daytime sky: mean gray ~100-200.
        assertFalse(NightSkyGate.looksLikeNightSky(meanBrightness = 120.0))
        assertFalse(NightSkyGate.looksLikeNightSky(meanBrightness = 200.0))
    }
}
