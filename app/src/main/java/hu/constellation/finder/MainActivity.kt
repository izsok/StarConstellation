package hu.constellation.finder

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.util.Log
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.SeekBar
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.graphics.createBitmap
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.core.view.updatePadding
import androidx.lifecycle.lifecycleScope
import hu.constellation.finder.camera.FrameAnalyzer
import hu.constellation.finder.databinding.ActivityMainBinding
import hu.constellation.finder.draw.OverlayView
import hu.constellation.finder.pipeline.ConstellationPipeline
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var analysisExecutor: ExecutorService
    private var pipeline: ConstellationPipeline? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var photo: Bitmap? = null
    private var nightMode = false
    private var hudText: Pair<String, String?>? = null

    /** 0 = automatic threshold, otherwise the manual threshold value. Read from the analysis thread. */
    @Volatile private var threshold = 0

    private val requestCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else showHud(getString(R.string.hud_no_camera_title), getString(R.string.hud_no_camera_subtitle))
    }
    private val requestStorage = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) saveSnapshot() else showToast(getString(R.string.save_failed), success = false)
    }
    private val pickPhoto = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) loadPhoto(uri) else if (photo == null) setModeSelected(live = true)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        applyInsets()
        analysisExecutor = Executors.newSingleThreadExecutor()

        if (!OpenCVLoader.initLocal()) {
            showHud(getString(R.string.hud_opencv_failed))
            return
        }
        try {
            pipeline = ConstellationPipeline(this)
        } catch (e: Exception) {
            Log.e(TAG, "Model loading failed", e)
            showHud(getString(R.string.hud_model_failed), e.message)
            return
        }
        setupControls()
        showLiveMode()
    }

    /** Viewport stays full-bleed; only the floating bars move clear of the system bars. */
    private fun applyInsets() {
        val top = binding.topBar.paddingTop
        val bottom = binding.bottomBar.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            binding.topBar.updatePadding(left = bars.left, top = top + bars.top, right = bars.right)
            binding.bottomBar.updatePadding(left = bars.left, bottom = bottom + bars.bottom, right = bars.right)
            insets
        }
    }

    private fun setupControls() {
        binding.threshold.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                threshold = progress
                binding.thresholdValue.text = if (progress == 0) getString(R.string.threshold_auto) else progress.toString()
                if (fromUser && progress == 0) seekBar.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) { photo?.let { analyzePhoto(it) } }
        })
        binding.modeLive.setOnClickListener {
            if (photo != null) { tap(it); showLiveMode() }
        }
        binding.modePhoto.setOnClickListener { tap(it); openPicker() }
        binding.gallery.setOnClickListener { tap(it); openPicker() }
        binding.nightMode.setOnClickListener { tap(it); applyNightMode(!nightMode) }
        binding.shutter.setOnClickListener {
            it.performHapticFeedback(
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) HapticFeedbackConstants.CONFIRM else HapticFeedbackConstants.VIRTUAL_KEY,
            )
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q &&
                ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED
            ) requestStorage.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE) else saveSnapshot()
        }
    }

    private fun openPicker() {
        setModeSelected(live = false)
        pickPhoto.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    }

    private fun setModeSelected(live: Boolean) {
        binding.modeLive.isSelected = live
        binding.modePhoto.isSelected = !live
    }

    // ---- Live camera mode -------------------------------------------------------------

    private fun showLiveMode() {
        photo = null
        setModeSelected(live = true)
        binding.photoView.isVisible = false
        binding.previewView.isVisible = true
        binding.overlay.scaleMode = OverlayView.ScaleMode.FILL
        binding.overlay.setResult(null)
        analysisExecutor.execute { pipeline?.resetSmoothing() }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestCamera.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get().also { cameraProvider = it }
            val preview = Preview.Builder().build().also { it.surfaceProvider = binding.previewView.surfaceProvider }
            binding.previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(analysisExecutor, FrameAnalyzer { gray ->
                val p = pipeline ?: return@FrameAnalyzer
                val result = p.process(gray, threshold.takeIf { it > 0 }?.toDouble(), smooth = true)
                runOnUiThread { if (photo == null) showResult(result) }
            })
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                showHud(getString(R.string.hud_point_title), getString(R.string.hud_point_subtitle))
            } catch (e: Exception) {
                Log.e(TAG, "Camera binding failed", e)
                showHud(getString(R.string.hud_camera_failed))
            }
        }, ContextCompat.getMainExecutor(this))
    }

    // ---- Photo mode -------------------------------------------------------------------

    private fun loadPhoto(uri: Uri) {
        cameraProvider?.unbindAll()
        setModeSelected(live = false)
        binding.previewView.isVisible = false
        binding.photoView.isVisible = true
        binding.overlay.scaleMode = OverlayView.ScaleMode.FIT
        binding.overlay.setResult(null)
        showHud(getString(R.string.hud_processing))
        lifecycleScope.launch {
            val bmp = withContext(Dispatchers.IO) { runCatching { decodeScaled(uri) }.getOrNull() }
            if (bmp == null) {
                showToast(getString(R.string.photo_failed), success = false)
                showLiveMode()
                return@launch
            }
            photo = bmp
            binding.photoView.setImageBitmap(bmp)
            analyzePhoto(bmp)
        }
    }

    private fun analyzePhoto(bmp: Bitmap) {
        val t = threshold.takeIf { it > 0 }?.toDouble()
        lifecycleScope.launch {
            val result = withContext(analysisExecutor.asCoroutineDispatcher()) {
                val rgba = Mat()
                val gray = Mat()
                try {
                    Utils.bitmapToMat(bmp, rgba)
                    Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
                    pipeline?.process(gray, t, smooth = false)
                } finally {
                    rgba.release(); gray.release()
                }
            }
            if (photo === bmp && result != null) showResult(result)
        }
    }

    private fun decodeScaled(uri: Uri): Bitmap {
        val full = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(contentResolver, uri)) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val longest = max(info.size.width, info.size.height)
                if (longest > MAX_PHOTO_SIDE) {
                    val f = MAX_PHOTO_SIDE.toDouble() / longest
                    decoder.setTargetSize((info.size.width * f).roundToInt(), (info.size.height * f).roundToInt())
                }
            }
        } else {
            contentResolver.openInputStream(uri).use { BitmapFactory.decodeStream(it) }
                ?: error("Cannot decode $uri")
        }
        return full.copy(Bitmap.Config.ARGB_8888, false)
    }

    // ---- Result HUD -------------------------------------------------------------------

    private fun showResult(r: ConstellationPipeline.Result) {
        binding.overlay.setResult(r)
        val pred = r.prediction
        val match = r.match
        when {
            !r.isNightSky -> showHud(getString(R.string.hud_not_sky_title), getString(R.string.hud_not_sky_subtitle))
            match != null -> {
                val t = match.template
                val pct = (pred!!.confidence * 100).roundToInt()
                val subtitle = if (t.nameLatin != t.nameHu) {
                    getString(R.string.hud_found_subtitle_latin, t.nameLatin, pct, r.stars.size)
                } else {
                    getString(R.string.hud_found_subtitle, pct, r.stars.size, r.processingMs)
                }
                showHud(t.nameHu, subtitle)
            }
            r.stars.size < ConstellationPipeline.MIN_STARS ->
                showHud(getString(R.string.hud_too_few_title), getString(R.string.hud_too_few_subtitle, r.stars.size))
            pred != null && pred.isConstellation && pred.confidence >= ConstellationPipeline.CONFIDENCE_THRESHOLD ->
                showHud(
                    getString(R.string.hud_no_fit_title, pipeline?.templates?.get(pred.label)?.nameHu ?: pred.label),
                    getString(R.string.hud_no_fit_subtitle),
                )
            else -> showHud(getString(R.string.hud_unknown_title), getString(R.string.hud_star_count, r.stars.size))
        }
    }

    /** Updates the status pill; skipped when unchanged so the live 5 fps loop does not re-layout it. */
    private fun showHud(title: String, subtitle: String? = null) {
        if (hudText == title to subtitle) return
        hudText = title to subtitle
        binding.hudTitle.text = title
        binding.hudSubtitle.text = subtitle
        binding.hudSubtitle.isVisible = subtitle != null
    }

    private fun showToast(text: String, success: Boolean) {
        val toast = binding.toast
        binding.toastText.text = text
        binding.toastIcon.isVisible = success
        toast.animate().cancel()
        toast.isVisible = true
        toast.alpha = 0f
        toast.scaleX = 0.92f
        toast.scaleY = 0.92f
        toast.animate().alpha(1f).scaleX(1f).scaleY(1f).setDuration(180).withEndAction {
            toast.animate().alpha(0f).setStartDelay(1400).setDuration(250).withEndAction { toast.isVisible = false }
        }
    }

    private fun flash() {
        val f = binding.flash
        f.animate().cancel()
        f.isVisible = true
        f.alpha = 0.85f
        f.animate().alpha(0f).setDuration(320).withEndAction { f.isVisible = false }
    }

    private fun applyNightMode(on: Boolean) {
        nightMode = on
        binding.nightMode.isActivated = on
        binding.nightMode.contentDescription = getString(if (on) R.string.night_on else R.string.night_off)
        binding.overlay.nightMode = on
        binding.nightFilter.isVisible = on
        binding.hudTitle.setTextColor(getColor(if (on) R.color.night_red else R.color.label))
    }

    private fun tap(v: View) = v.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)

    // ---- Saving -----------------------------------------------------------------------

    private fun saveSnapshot() {
        val base = if (photo != null) viewToBitmap(binding.photoView) else binding.previewView.bitmap
        if (base == null) { showToast(getString(R.string.save_failed), success = false); return }
        flash()
        val out = base.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        canvas.scale(out.width.toFloat() / binding.overlay.width, out.height.toFloat() / binding.overlay.height)
        binding.overlay.draw(canvas)

        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "csillagkep_${System.currentTimeMillis()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/CsillagkepKereso")
        }
        val ok = runCatching {
            val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)!!
            contentResolver.openOutputStream(uri)!!.use { out.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        }.isSuccess
        showToast(getString(if (ok) R.string.save_ok else R.string.save_failed), success = ok)
    }

    private fun viewToBitmap(v: View): Bitmap = createBitmap(v.width, v.height).also {
        Canvas(it).apply { drawColor(getColor(R.color.sky_black)); v.draw(this) }
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.execute { pipeline?.close() }
        analysisExecutor.shutdown()
    }

    companion object {
        private const val TAG = "ConstellationFinder"
        private const val MAX_PHOTO_SIDE = 1600
    }
}
