package hu.constellation.finder.ml

data class Prediction(val label: String, val confidence: Float, val probabilities: FloatArray) {
    val isConstellation: Boolean get() = label != NONE_LABEL

    companion object {
        const val NONE_LABEL = "none"

        fun fromProbabilities(labels: List<String>, probs: FloatArray): Prediction {
            require(labels.size == probs.size) { "labels (${labels.size}) != outputs (${probs.size})" }
            val best = probs.indices.maxBy { probs[it] }
            return Prediction(labels[best], probs[best], probs)
        }
    }
}
