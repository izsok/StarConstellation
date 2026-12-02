package hu.constellation.finder.draw

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import hu.constellation.finder.R
import hu.constellation.finder.pipeline.ConstellationPipeline
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Step 3b – draws detected stars and the fitted constellation on top of the camera preview
 * (or the selected photo). Maps frame pixels to view pixels the same way the underlying view
 * scales its content: FILL (PreviewView FILL_CENTER) or FIT (ImageView fitCenter).
 */
class OverlayView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    enum class ScaleMode { FILL, FIT }

    var scaleMode = ScaleMode.FILL
        set(value) { field = value; invalidate() }
    var nightMode = false
        set(value) { field = value; applyColors(); invalidate() }

    private var result: ConstellationPipeline.Result? = null

    private val density = resources.displayMetrics.density
    private val starPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 1.5f * density }
    private val figureStarPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2.5f * density }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 3f * density; strokeCap = Paint.Cap.ROUND
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 22f * density; isFakeBoldText = true; setShadowLayer(4f * density, 0f, 0f, Color.BLACK)
    }
    private val starNamePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 11f * density; setShadowLayer(3f * density, 0f, 0f, Color.BLACK)
    }

    init { applyColors() }

    fun setResult(r: ConstellationPipeline.Result?) {
        result = r
        invalidate()
    }

    private fun applyColors() {
        val star = if (nightMode) 0x99FF5252.toInt() else 0x8890CAF9.toInt()
        val figure = if (nightMode) 0xFFFF1744.toInt() else 0xFFFFD54F.toInt()
        starPaint.color = star
        figureStarPaint.color = figure
        linePaint.color = if (nightMode) 0xCCD50000.toInt() else 0xCC80D8FF.toInt()
        labelPaint.color = figure
        starNamePaint.color = if (nightMode) 0xFFFF8A80.toInt() else Color.WHITE
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val r = result ?: return
        if (r.frameWidth == 0 || r.frameHeight == 0) return
        val s = if (scaleMode == ScaleMode.FILL) {
            max(width.toFloat() / r.frameWidth, height.toFloat() / r.frameHeight)
        } else {
            min(width.toFloat() / r.frameWidth, height.toFloat() / r.frameHeight)
        }
        val ox = (width - r.frameWidth * s) / 2f
        val oy = (height - r.frameHeight * s) / 2f
        fun vx(x: Double) = (x * s + ox).toFloat()
        fun vy(y: Double) = (y * s + oy).toFloat()

        for (star in r.stars) canvas.drawCircle(vx(star.x), vy(star.y), 7f * density, starPaint)

        val m = r.match ?: return
        for ((a, b) in m.template.lines) {
            val (ax, ay) = m.points[a]
            val (bx, by) = m.points[b]
            canvas.drawLine(vx(ax), vy(ay), vx(bx), vy(by), linePaint)
        }
        m.points.forEachIndexed { i, (x, y) ->
            val radius = if (m.matchedStar[i] != null) 10f else 6f
            canvas.drawCircle(vx(x), vy(y), radius * density, figureStarPaint)
            val name = m.template.starNames[i]
            val nameWidth = starNamePaint.measureText(name)
            // Put the name on the left of the star if it would run off the right edge.
            val nx = if (vx(x) + 12f * density + nameWidth > width) vx(x) - 12f * density - nameWidth else vx(x) + 12f * density
            canvas.drawText(name, nx, vy(y) - 8f * density, starNamePaint)
        }

        val top = m.points.minBy { it.second }
        val cx = m.points.sumOf { it.first } / m.points.size
        val pct = ((r.prediction?.confidence ?: 0f) * 100).roundToInt()
        val text = context.getString(R.string.overlay_label, m.template.nameHu, pct)
        val tx = (vx(cx) - labelPaint.measureText(text) / 2).coerceIn(8f, max(8f, width - labelPaint.measureText(text) - 8f))
        val ty = (vy(top.second) - 24f * density).coerceAtLeast(labelPaint.textSize + 8f)
        canvas.drawText(text, tx, ty, labelPaint)
    }
}
