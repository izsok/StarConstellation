package hu.constellation.finder.draw

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import hu.constellation.finder.R
import hu.constellation.finder.pipeline.ConstellationPipeline
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Step 3b – draws detected stars and the fitted constellation on top of the camera preview
 * (or the selected photo). Maps frame pixels to view pixels the same way the underlying view
 * scales its content: FILL (PreviewView FILL_CENTER) or FIT (ImageView fitCenter).
 *
 * Visual language follows iOS: hairline strokes, system yellow accents, a frosted capsule for
 * the constellation name, and lines that stop short of each star instead of crossing it.
 */
class OverlayView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    enum class ScaleMode { FILL, FIT }

    var scaleMode = ScaleMode.FILL
        set(value) { field = value; invalidate() }
    var nightMode = false
        set(value) { field = value; applyColors(); invalidate() }

    private var result: ConstellationPipeline.Result? = null

    private val dp = resources.displayMetrics.density
    private val ringRadius = 9f * dp
    private val fieldRadius = 4.5f * dp

    private val fieldStarPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 1f * dp }
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 1.5f * dp }
    private val estimatedRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 1.2f * dp; pathEffect = DashPathEffect(floatArrayOf(3f * dp, 3f * dp), 0f)
    }
    private val corePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 1.75f * dp; strokeCap = Paint.Cap.ROUND
    }
    private val starNamePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 11f * resources.displayMetrics.scaledDensity
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        setShadowLayer(3f * dp, 0f, 0f, Color.BLACK)
    }
    private val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 15f * resources.displayMetrics.scaledDensity
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val pillFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL; color = ContextCompat.getColor(context, R.color.material_fill)
    }
    private val pillStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 0.5f * dp; color = ContextCompat.getColor(context, R.color.hairline)
    }
    private val pillRect = RectF()

    init { applyColors() }

    fun setResult(r: ConstellationPipeline.Result?) {
        result = r
        invalidate()
    }

    private fun applyColors() {
        val accent = ContextCompat.getColor(context, if (nightMode) R.color.ios_red else R.color.ios_yellow)
        val line = if (nightMode) 0xD9FF453A.toInt() else 0xE6FFFFFF.toInt()
        val glow = if (nightMode) 0x80B71C1C.toInt() else 0x990A84FF.toInt()
        fieldStarPaint.color = if (nightMode) 0x66FF453A else 0x59FFFFFF
        ringPaint.color = accent
        estimatedRingPaint.color = if (nightMode) 0x99FF453A.toInt() else 0x99FFFFFF.toInt()
        corePaint.color = if (nightMode) accent else Color.WHITE
        linePaint.color = line
        linePaint.setShadowLayer(5f * dp, 0f, 0f, glow)
        starNamePaint.color = if (nightMode) 0xFFFF8A80.toInt() else 0xD9FFFFFF.toInt()
        titlePaint.color = if (nightMode) accent else Color.WHITE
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

        val m = r.match
        val figureStars = m?.matchedStar?.filterNotNull()?.toSet() ?: emptySet()
        r.stars.forEachIndexed { i, star ->
            if (i !in figureStars) canvas.drawCircle(vx(star.x), vy(star.y), fieldRadius, fieldStarPaint)
        }
        if (m == null) return

        val pts = m.points.map { (x, y) -> vx(x) to vy(y) }

        // Lines stop short of each ring, so stars read as nodes rather than being crossed out.
        val gap = ringRadius + 3f * dp
        for ((a, b) in m.template.lines) {
            val (ax, ay) = pts[a]
            val (bx, by) = pts[b]
            val len = hypot(bx - ax, by - ay)
            if (len <= 2 * gap) continue
            val ux = (bx - ax) / len
            val uy = (by - ay) / len
            canvas.drawLine(ax + ux * gap, ay + uy * gap, bx - ux * gap, by - uy * gap, linePaint)
        }

        pts.forEachIndexed { i, (x, y) ->
            if (m.matchedStar[i] != null) {
                canvas.drawCircle(x, y, ringRadius, ringPaint)
                canvas.drawCircle(x, y, 2.2f * dp, corePaint)
            } else {
                canvas.drawCircle(x, y, ringRadius * 0.8f, estimatedRingPaint) // position estimated, star not seen
            }
            drawStarName(canvas, m.template.starNames[i], x, y, labelDirection(i, pts, m.template.lines))
        }

        drawTitlePill(canvas, m.template.nameHu, pts)
    }

    /** Unit vector pointing away from the star's connected lines, so its label never sits on a line. */
    private fun labelDirection(i: Int, pts: List<Pair<Float, Float>>, lines: List<Pair<Int, Int>>): Pair<Float, Float> {
        var sx = 0f
        var sy = 0f
        var firstDir: Pair<Float, Float>? = null
        for ((a, b) in lines) {
            val other = when (i) { a -> b; b -> a; else -> continue }
            val dx = pts[other].first - pts[i].first
            val dy = pts[other].second - pts[i].second
            val len = hypot(dx, dy).takeIf { it > 0f } ?: continue
            sx += dx / len
            sy += dy / len
            if (firstDir == null) firstDir = dx / len to dy / len
        }
        val len = hypot(sx, sy)
        if (len >= 0.2f) return -sx / len to -sy / len
        // Star in the middle of a straight run (e.g. Orion's belt): go perpendicular, alternating
        // sides so neighbouring labels don't collide.
        val d = firstDir ?: return 1f to 0f
        return if (i % 2 == 0) -d.second to d.first else d.second to -d.first
    }

    /** Places the name on the side given by [dir] (snapped to left/right/above/below), kept on screen. */
    private fun drawStarName(canvas: Canvas, name: String, x: Float, y: Float, dir: Pair<Float, Float>) {
        val w = starNamePaint.measureText(name)
        val off = ringRadius + 5f * dp
        val half = starNamePaint.textSize * 0.35f
        var (tx, ty) = if (kotlin.math.abs(dir.first) >= kotlin.math.abs(dir.second)) {
            (if (dir.first >= 0) x + off else x - off - w) to y + half
        } else {
            (x - w / 2f) to (if (dir.second >= 0) y + off + 2 * half else y - off)
        }
        if (tx + w > width - 4f * dp) tx = x - off - w
        if (tx < 4f * dp) tx = x + off
        canvas.drawText(name, tx, ty, starNamePaint)
    }

    /** Frosted capsule with the constellation name, centred above the figure (kept on screen). */
    private fun drawTitlePill(canvas: Canvas, text: String, pts: List<Pair<Float, Float>>) {
        val padH = 14f * dp
        val padV = 7f * dp
        val textW = titlePaint.measureText(text)
        val fm = titlePaint.fontMetrics
        val pillW = textW + 2 * padH
        val pillH = (fm.descent - fm.ascent) + 2 * padV
        val cx = (pts.minOf { it.first } + pts.maxOf { it.first }) / 2f
        val top = pts.minOf { it.second } - ringRadius - 14f * dp - pillH
        val left = (cx - pillW / 2f).coerceIn(12f * dp, max(12f * dp, width - pillW - 12f * dp))
        val pillTop = top.coerceIn(12f * dp, max(12f * dp, height - pillH - 12f * dp))
        pillRect.set(left, pillTop, left + pillW, pillTop + pillH)
        canvas.drawRoundRect(pillRect, pillH / 2f, pillH / 2f, pillFill)
        canvas.drawRoundRect(pillRect, pillH / 2f, pillH / 2f, pillStroke)
        canvas.drawText(text, left + padH, pillTop + padV - fm.ascent, titlePaint)
    }
}
