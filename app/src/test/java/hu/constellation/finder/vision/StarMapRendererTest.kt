package hu.constellation.finder.vision

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.security.MessageDigest

class StarMapRendererTest {
    private fun lit(img: ByteArray) = img.count { it == 255.toByte() }
    private fun px(img: ByteArray, row: Int, col: Int) = img[row * StarMapRenderer.SIZE + col].toInt() and 0xFF

    @Test fun emptyInputGivesBlackImage() {
        val img = StarMapRenderer.render(emptyList(), 640, 480)
        assertEquals(StarMapRenderer.SIZE * StarMapRenderer.SIZE, img.size)
        assertEquals(0, lit(img))
    }

    @Test fun singleBrightestStarIsDiskOfRadiusFour() {
        val img = StarMapRenderer.render(listOf(Star(112.0, 112.0, 5.0)), 224, 224)
        assertEquals(49, lit(img))
        assertEquals(255, px(img, 112, 116))
        assertEquals(0, px(img, 112, 117))
    }

    @Test fun starsOutsideCentreCropAreIgnored() {
        val img = StarMapRenderer.render(listOf(Star(10.0, 240.0, 1.0), Star(600.0, 240.0, 1.0)), 640, 480)
        assertEquals(0, lit(img))
    }

    /** Byte-for-byte equality with training/constellation_ml/render.py (fixture written by pytest). */
    @Test fun matchesPythonGoldenFixture() {
        val text = javaClass.classLoader!!.getResource("starmap_golden.json")!!.readText()
        val cases = JSONObject(text).getJSONArray("cases")
        assertTrue(cases.length() > 0)
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val arr = c.getJSONArray("stars")
            val stars = (0 until arr.length()).map {
                val s = arr.getJSONArray(it)
                Star(s.getDouble(0), s.getDouble(1), s.getDouble(2))
            }
            val img = StarMapRenderer.render(stars, c.getInt("width"), c.getInt("height"))
            assertEquals("case $i lit pixels", c.getInt("litPixels"), lit(img))
            val sha = MessageDigest.getInstance("SHA-256").digest(img).joinToString("") { "%02x".format(it) }
            assertEquals("case $i sha256", c.getString("sha256"), sha)
        }
    }
}
