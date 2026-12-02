package hu.constellation.finder.ml

/** Moving average over the last [window] probability vectors, so the label does not flicker. */
class PredictionSmoother(private val window: Int = 5) {
    private val history = ArrayDeque<FloatArray>()

    fun add(probs: FloatArray): FloatArray {
        if (history.isNotEmpty() && history.first().size != probs.size) history.clear()
        history.addLast(probs.copyOf())
        while (history.size > window) history.removeFirst()
        val avg = FloatArray(probs.size)
        for (p in history) for (i in avg.indices) avg[i] += p[i] / history.size
        return avg
    }

    fun reset() = history.clear()
}
