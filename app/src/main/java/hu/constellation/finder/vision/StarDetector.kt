package hu.constellation.finder.vision

import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Step 1 – finds the brightest point sources in a grayscale night-sky frame.
 *
 * Kotlin twin of `training/constellation_ml/detect.py` (same constants, same steps):
 * blur -> top-hat background removal -> threshold -> morphological opening -> contours
 * -> intensity-weighted centroid + integrated flux -> top-N by brightness.
 */
class StarDetector {
    companion object {
        const val BLUR_KERNEL = 5.0
        const val TOPHAT_KERNEL = 15.0
        const val AUTO_SIGMA = 3.0
        const val AUTO_MIN = 28.0
        const val AUTO_MAX = 200.0
        const val MIN_AREA = 2.0
        const val MAX_AREA_FRACTION = 0.002
        const val MAX_STARS = 30

        // Star-shape filter (same as detect.py): a blurred star is a small, compact, filled disk
        // that is brightest in the middle. Drawn rings, lines and letters fail at least one test.
        const val MAX_ASPECT = 2.0
        const val MIN_FILL = 0.45
        const val MAX_SIDE = 15
        const val MIN_CENTER_RATIO = 0.6

        fun isStarShaped(w: Int, h: Int, litPixels: Int): Boolean =
            maxOf(w, h) <= MAX_SIDE && maxOf(w, h) <= MAX_ASPECT * minOf(w, h) && litPixels >= MIN_FILL * w * h
    }

    private val tophatKernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(TOPHAT_KERNEL, TOPHAT_KERNEL))
    private val openKernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0))

    /** @param threshold null = automatic (mean + 3·std of the background-subtracted frame). */
    fun detect(gray: Mat, threshold: Double? = null, maxStars: Int = MAX_STARS): List<Star> {
        val blur = Mat()
        val tophat = Mat()
        val binary = Mat()
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        try {
            Imgproc.GaussianBlur(gray, blur, Size(BLUR_KERNEL, BLUR_KERNEL), 0.0)
            Imgproc.morphologyEx(blur, tophat, Imgproc.MORPH_TOPHAT, tophatKernel)

            val t = threshold ?: autoThreshold(tophat)
            Imgproc.threshold(tophat, binary, t, 255.0, Imgproc.THRESH_BINARY)
            Imgproc.morphologyEx(binary, binary, Imgproc.MORPH_OPEN, openKernel)
            Imgproc.findContours(binary, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            val maxArea = MAX_AREA_FRACTION * gray.rows() * gray.cols()
            val stars = ArrayList<Star>(contours.size)
            for (c in contours) {
                val area = Imgproc.contourArea(c)
                val rect = Imgproc.boundingRect(c)
                if (rect.width * rect.height < MIN_AREA || area > maxArea) continue
                val maskRoi = binary.submat(rect)
                if (!isStarShaped(rect.width, rect.height, Core.countNonZero(maskRoi))) { maskRoi.release(); continue }
                val weighted = Mat()
                val tophatRoi = tophat.submat(rect)
                Core.bitwise_and(tophatRoi, tophatRoi, weighted, maskRoi)
                val m = Imgproc.moments(weighted, false)
                if (m.m00 <= 0) { weighted.release(); tophatRoi.release(); maskRoi.release(); continue }
                val cx = m.m10 / m.m00
                val cy = m.m01 / m.m00
                val peak = Core.minMaxLoc(weighted).maxVal
                val centre = weighted.get(minOf(rect.height - 1, Math.round(cy).toInt()), minOf(rect.width - 1, Math.round(cx).toInt()))[0]
                weighted.release(); tophatRoi.release(); maskRoi.release()
                if (centre < MIN_CENTER_RATIO * peak) continue
                stars += Star(rect.x + cx, rect.y + cy, m.m00)
            }
            return stars.sortedByDescending { it.brightness }.take(maxStars)
        } finally {
            blur.release(); tophat.release(); binary.release(); hierarchy.release()
            contours.forEach { it.release() }
        }
    }

    private fun autoThreshold(tophat: Mat): Double {
        val mean = MatOfDouble()
        val std = MatOfDouble()
        Core.meanStdDev(tophat, mean, std)
        val t = mean.get(0, 0)[0] + AUTO_SIGMA * std.get(0, 0)[0]
        mean.release(); std.release()
        return t.coerceIn(AUTO_MIN, AUTO_MAX)
    }
}
