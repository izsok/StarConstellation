package hu.constellation.finder.vision

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Same cases as the Python detector's shape filter; the OpenCV parts are covered by pytest. */
class StarShapeTest {
    @Test fun blurredStarDiskPasses() = assertTrue(StarDetector.isStarShaped(7, 7, 38))      // fill ~0.78
    @Test fun ringIsRejected() = assertFalse(StarDetector.isStarShaped(14, 14, 50))          // fill ~0.26
    @Test fun lineSegmentIsRejected() = assertFalse(StarDetector.isStarShaped(15, 4, 50))     // aspect 3.75
    @Test fun largeBlobIsRejected() = assertFalse(StarDetector.isStarShaped(22, 21, 400))    // > 15 px
}
