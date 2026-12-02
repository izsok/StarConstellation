package hu.constellation.finder.pipeline

import android.content.Context
import hu.constellation.finder.draw.ConstellationTemplate
import hu.constellation.finder.draw.TemplateMatcher
import hu.constellation.finder.ml.ConstellationClassifier
import hu.constellation.finder.ml.Prediction
import hu.constellation.finder.ml.PredictionSmoother
import hu.constellation.finder.vision.Star
import hu.constellation.finder.vision.StarDetector
import hu.constellation.finder.vision.StarMapRenderer
import org.opencv.core.Core
import org.opencv.core.Mat
import java.io.Closeable

/** Glues the three steps together: detect -> classify -> match. Not thread-safe; use from one thread. */
class ConstellationPipeline(context: Context) : Closeable {
    data class Result(
        val frameWidth: Int,
        val frameHeight: Int,
        val stars: List<Star>,
        val prediction: Prediction?,
        /** Non-null only if the prediction is confident AND the template could be fitted. */
        val match: TemplateMatcher.Match?,
        val processingMs: Long,
        /** False if the frame is far too bright to be a night sky; nothing else was computed. */
        val isNightSky: Boolean = true,
    )

    private val detector = StarDetector()
    private val classifier = ConstellationClassifier(context)
    private val matcher = TemplateMatcher()
    private val smoother = PredictionSmoother()
    val templates: Map<String, ConstellationTemplate> =
        ConstellationTemplate.parseAll(context.assets.open(TEMPLATES_FILE).bufferedReader().readText())

    /** @param smooth average over recent frames (live mode) or not (single photo). */
    fun process(gray: Mat, threshold: Double?, smooth: Boolean): Result {
        val start = System.nanoTime()
        val w = gray.cols()
        val h = gray.rows()
        if (!NightSkyGate.looksLikeNightSky(Core.mean(gray).`val`[0])) {
            if (smooth) smoother.reset()
            return Result(w, h, emptyList(), null, null, (System.nanoTime() - start) / 1_000_000, isNightSky = false)
        }
        val stars = detector.detect(gray, threshold)

        var prediction: Prediction? = null
        var match: TemplateMatcher.Match? = null
        if (stars.size >= MIN_STARS) {
            val raw = classifier.classify(StarMapRenderer.render(stars, w, h))
            prediction = if (smooth) Prediction.fromProbabilities(classifier.labels, smoother.add(raw.probabilities)) else raw
            if (prediction.isConstellation && prediction.confidence >= CONFIDENCE_THRESHOLD) {
                templates[prediction.label]?.let { match = matcher.match(it, stars, w, h) }
            }
        } else if (smooth) {
            smoother.reset()
        }
        return Result(w, h, stars, prediction, match, (System.nanoTime() - start) / 1_000_000)
    }

    fun resetSmoothing() = smoother.reset()

    override fun close() = classifier.close()

    companion object {
        const val TEMPLATES_FILE = "constellations.json"
        const val CONFIDENCE_THRESHOLD = 0.6f
        const val MIN_STARS = 3
    }
}
