package hu.constellation.finder.ml

import android.content.Context
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/** Step 2 – on-device TFLite classifier. Accepts the uint8 star map from [StarMapRenderer]. */
class ConstellationClassifier(context: Context) : Closeable {
    val labels: List<String> = context.assets.open(LABELS_FILE).bufferedReader().readLines().filter { it.isNotBlank() }
    private val interpreter = Interpreter(loadModel(context), Interpreter.Options().setNumThreads(2))
    private val inputType = interpreter.getInputTensor(0).dataType()
    private val outputTensor = interpreter.getOutputTensor(0)
    private val inputSize = interpreter.getInputTensor(0).shape()[1]
    private val input: ByteBuffer = ByteBuffer
        .allocateDirect(inputSize * inputSize * if (inputType == DataType.UINT8) 1 else 4)
        .order(ByteOrder.nativeOrder())

    init {
        require(outputTensor.shape().last() == labels.size) { "Model has ${outputTensor.shape().last()} outputs, labels.txt has ${labels.size}" }
    }

    fun classify(starMap: ByteArray): Prediction {
        require(starMap.size == inputSize * inputSize) { "Expected ${inputSize}x$inputSize star map" }
        input.rewind()
        if (inputType == DataType.UINT8) input.put(starMap) else starMap.forEach { input.putFloat((it.toInt() and 0xFF).toFloat()) }
        input.rewind()

        val probs = FloatArray(labels.size)
        if (outputTensor.dataType() == DataType.UINT8) {
            val raw = Array(1) { ByteArray(labels.size) }
            interpreter.run(input, raw)
            val q = outputTensor.quantizationParams()
            for (i in probs.indices) probs[i] = ((raw[0][i].toInt() and 0xFF) - q.zeroPoint) * q.scale
        } else {
            val raw = Array(1) { FloatArray(labels.size) }
            interpreter.run(input, raw)
            raw[0].copyInto(probs)
        }
        val sum = probs.sum().takeIf { it > 0f } ?: 1f
        for (i in probs.indices) probs[i] /= sum
        return Prediction.fromProbabilities(labels, probs)
    }

    override fun close() = interpreter.close()

    private fun loadModel(context: Context): MappedByteBuffer =
        context.assets.openFd(MODEL_FILE).use { fd ->
            FileInputStream(fd.fileDescriptor).channel.use { ch ->
                ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }

    companion object {
        const val MODEL_FILE = "constellation_classifier.tflite"
        const val LABELS_FILE = "labels.txt"
    }
}
