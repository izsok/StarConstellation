package hu.constellation.finder.camera

import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.imgproc.Imgproc

/**
 * CameraX analyzer: converts each RGBA_8888 frame to an upright grayscale Mat and hands it on.
 * Frames are rate-limited; CameraX's KEEP_ONLY_LATEST drops frames we are too slow for.
 */
class FrameAnalyzer(
    private val minIntervalMs: Long = 200,
    private val onFrame: (gray: Mat) -> Unit,
) : ImageAnalysis.Analyzer {
    private var lastRun = 0L

    override fun analyze(image: ImageProxy) {
        image.use {
            val now = System.currentTimeMillis()
            if (now - lastRun < minIntervalMs) return
            lastRun = now
            val gray = toUprightGray(it)
            try {
                onFrame(gray)
            } finally {
                gray.release()
            }
        }
    }

    private fun toUprightGray(image: ImageProxy): Mat {
        val plane = image.planes[0]
        val buffer = plane.buffer.apply { rewind() }
        val stridePixels = plane.rowStride / plane.pixelStride
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)

        val rgbaFull = Mat(image.height, stridePixels, CvType.CV_8UC4)
        rgbaFull.put(0, 0, bytes.copyOf(image.height * plane.rowStride))
        val rgba = rgbaFull.submat(Rect(0, 0, image.width, image.height))
        val gray = Mat()
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
        rgba.release(); rgbaFull.release()

        val code = when (image.imageInfo.rotationDegrees) {
            90 -> Core.ROTATE_90_CLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_COUNTERCLOCKWISE
            else -> return gray
        }
        val upright = Mat()
        Core.rotate(gray, upright, code)
        gray.release()
        return upright
    }
}
