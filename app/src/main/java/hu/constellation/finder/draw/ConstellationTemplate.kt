package hu.constellation.finder.draw

import org.json.JSONObject

/** Stick-figure template, generated from the catalog by `training/export_tflite.py`. */
data class ConstellationTemplate(
    val key: String,
    val nameHu: String,
    val nameLatin: String,
    val starNames: List<String>,
    /** Normalised positions (longer side = 1), image orientation (x right, y down, north up). */
    val points: List<Point>,
    val magnitudes: List<Double>,
    val lines: List<Pair<Int, Int>>,
) {
    data class Point(val x: Double, val y: Double)

    /** "Göncölszekér (Ursa Major)", or just "Orion" when both names are the same. */
    val displayName: String get() = if (nameHu == nameLatin) nameHu else "$nameHu ($nameLatin)"

    companion object {
        fun parseAll(json: String): Map<String, ConstellationTemplate> {
            val arr = JSONObject(json).getJSONArray("constellations")
            return (0 until arr.length()).associate { i ->
                val c = arr.getJSONObject(i)
                val stars = c.getJSONArray("stars")
                val lines = c.getJSONArray("lines")
                val t = ConstellationTemplate(
                    key = c.getString("key"),
                    nameHu = c.getString("nameHu"),
                    nameLatin = c.getString("nameLatin"),
                    starNames = (0 until stars.length()).map { stars.getJSONObject(it).getString("name") },
                    points = (0 until stars.length()).map {
                        val s = stars.getJSONObject(it)
                        Point(s.getDouble("x"), s.getDouble("y"))
                    },
                    magnitudes = (0 until stars.length()).map { stars.getJSONObject(it).getDouble("mag") },
                    lines = (0 until lines.length()).map {
                        val l = lines.getJSONArray(it)
                        l.getInt(0) to l.getInt(1)
                    },
                )
                t.key to t
            }
        }
    }
}
