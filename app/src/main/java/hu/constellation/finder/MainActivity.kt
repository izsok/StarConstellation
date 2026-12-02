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
import android.view.View
import android.widget.SeekBar
import android.widget.Toast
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

    /** 0 = automatic threshold, otherwise the manual threshold value. Read from the analysis thread. */
    @Volatile private var threshold = 0

    private val requestCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else binding.status.setText(R.string.status_no_camera_permission)
    }
    private val requestStorage = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) saveSnapshot() else toast(R.string.save_failed)
    }
    private val pickPhoto = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) loadPhoto(uri) else if (photo == null) binding.modeToggle.check(R.id.modeLive)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        // Android 15+ draws edge-to-edge: keep the status text and controls clear of the system bars.
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            WindowInsetsCompat.CONSUMED
        }
        analysisExecutor = Executors.newSingleThreadExecutor()

        if (!OpenCVLoader.initLocal()) {
            binding.status.setText(R.string.status_opencv_failed)
            return
        }
        try {
            pipeline = ConstellationPipeline(this)
        } catch (e: Exception) {
            Log.e(TAG, "Model loading failed", e)
            binding.status.text = getString(R.string.status_model_failed, e.message)
            return
        }
        setupControls()
        showLiveMode()
    }

    private fun setupControls() {
        binding.threshold.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                threshold = progress
                binding.thresholdLabel.text = if (progress == 0) getString(R.string.threshold_auto)
                else getString(R.string.threshold_value, progress)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar) { photo?.let { analyzePhoto(it) } }
        })
        binding.modeToggle.addOnButtonCheckedListener { _, id, checked ->
            if (!checked) return@addOnButtonCheckedListener
            when (id) {
                R.id.modeLive -> showLiveMode()
                R.id.modePhoto -> pickPhoto.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            }
        }
        binding.nightMode.setOnCheckedChangeListener { _, on -> applyNightMode(on) }
        binding.save.setOnClickListener {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q &&
                ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED
            ) requestStorage.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE) else saveSnapshot()
        }
    }

    // ---- Live camera mode -------------------------------------------------------------

    private fun showLiveMode() {
        photo = null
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
                binding.status.setText(R.string.status_point_at_sky)
            } catch (e: Exception) {
                Log.e(TAG, "Camera binding failed", e)
                binding.status.setText(R.string.status_camera_failed)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    // ---- Photo mode -------------------------------------------------------------------

    private fun loadPhoto(uri: Uri) {
        cameraProvider?.unbindAll()
        binding.previewView.isVisible = false
        binding.photoView.isVisible = true
        binding.overlay.scaleMode = OverlayView.ScaleMode.FIT
        binding.overlay.setResult(null)
        binding.status.setText(R.string.status_processing)
        lifecycleScope.launch {
            val bmp = withContext(Dispatchers.IO) { runCatching { decodeScaled(uri) }.getOrNull() }
            if (bmp == null) {
                toast(R.string.photo_failed)
                binding.modeToggle.check(R.id.modeLive)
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

    // ---- UI helpers -------------------------------------------------------------------

    private fun showResult(r: ConstellationPipeline.Result) {
        binding.overlay.setResult(r)
        val pred = r.prediction
        binding.status.text = when {
            !r.isNightSky -> getString(R.string.status_not_night_sky)
            r.match != null -> getString(
                R.string.status_found, r.match.template.displayName,
                (pred!!.confidence * 100).roundToInt(), r.stars.size, r.processingMs,
            )
            r.stars.size < ConstellationPipeline.MIN_STARS -> getString(R.string.status_too_few_stars, r.stars.size)
            pred != null && pred.isConstellation && pred.confidence >= ConstellationPipeline.CONFIDENCE_THRESHOLD ->
                getString(R.string.status_no_fit, pipeline?.templates?.get(pred.label)?.nameHu ?: pred.label)
            else -> getString(R.string.status_unknown, r.stars.size)
        }
    }

    private fun applyNightMode(on: Boolean) {
        binding.overlay.nightMode = on
        binding.nightFilter.isVisible = on
        val tint = if (on) getColor(R.color.night_red) else getColor(R.color.text_primary)
        binding.status.setTextColor(tint)
        binding.thresholdLabel.setTextColor(tint)
    }

    private fun saveSnapshot() {
        val base = if (photo != null) viewToBitmap(binding.photoView) else binding.previewView.bitmap
        if (base == null) { toast(R.string.save_failed); return }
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
        toast(if (ok) R.string.save_ok else R.string.save_failed)
    }

    private fun viewToBitmap(v: View): Bitmap = createBitmap(v.width, v.height).also { v.draw(Canvas(it)) }

    private fun toast(res: Int) = Toast.makeText(this, res, Toast.LENGTH_SHORT).show()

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
