package com.stopwatch.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.os.SystemClock
import android.view.View
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.pose.Pose
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.defaults.PoseDetectorOptions
import com.google.mlkit.vision.pose.PoseLandmark
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max

class MainActivity : AppCompatActivity() {
    private lateinit var preview: PreviewView
    private lateinit var status: TextView
    private lateinit var timerText: TextView
    private lateinit var phase: TextView
    private lateinit var zoneFrame: View
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val detector by lazy {
        PoseDetection.getClient(PoseDetectorOptions.Builder()
            .setDetectorMode(PoseDetectorOptions.STREAM_MODE).build())
    }
    private val tone by lazy { ToneGenerator(AudioManager.STREAM_NOTIFICATION, 80) }
    private val processing = AtomicBoolean(false)

    // Image-space ROI and estimated floor-contact band.
    // These are starter calibration values, not a guaranteed physical 1x1 m measurement.
    private val zoneLeft = 0.18f
    private val zoneRight = 0.82f
    private val zoneTop = 0.48f
    private val zoneBottom = 0.98f
    private val floorBand = 0.075f

    private var accumulatedMs = 0L
    private var contactStartedAt = 0L
    private var inContact = false
    private var reached1 = false
    private var reached3 = false
    private var reached5 = false
    private var lastUiUpdate = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        preview = findViewById(R.id.preview)
        status = findViewById(R.id.status)
        timerText = findViewById(R.id.timer)
        phase = findViewById(R.id.phase)
        zoneFrame = findViewById(R.id.zoneFrame)
        findViewById<Button>(R.id.reset).setOnClickListener { resetTimer() }
        if (hasCameraPermission()) startCamera()
        else ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 40)
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, results)
        if (requestCode == 40 && results.firstOrNull() == PackageManager.PERMISSION_GRANTED) startCamera()
        else status.text = "НУЖНО РАЗРЕШЕНИЕ НА КАМЕРУ"
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val previewUseCase = Preview.Builder().build().also {
                it.setSurfaceProvider(preview.surfaceProvider)
            }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            analysis.setAnalyzer(cameraExecutor) { proxy ->
                val media = proxy.image
                if (media == null || !processing.compareAndSet(false, true)) {
                    proxy.close()
                    return@setAnalyzer
                }
                val image = InputImage.fromMediaImage(media, proxy.imageInfo.rotationDegrees)
                detector.process(image)
                    .addOnSuccessListener { pose -> evaluatePose(pose, image.width, image.height) }
                    .addOnFailureListener { runOnUiThread { status.text = "ОШИБКА РАСПОЗНАВАНИЯ" } }
                    .addOnCompleteListener {
                        processing.set(false)
                        proxy.close()
                    }
            }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, previewUseCase, analysis)
                status.text = "ИЩУ НОГИ В ЗОНЕ"
            } catch (e: Exception) {
                status.text = "НЕ УДАЛОСЬ ЗАПУСТИТЬ КАМЕРУ"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun evaluatePose(pose: Pose, imageWidth: Int, imageHeight: Int) {
        val left = pose.getPoseLandmark(PoseLandmark.LEFT_FOOT_INDEX)
        val right = pose.getPoseLandmark(PoseLandmark.RIGHT_FOOT_INDEX)
        val leftHeel = pose.getPoseLandmark(PoseLandmark.LEFT_HEEL)
        val rightHeel = pose.getPoseLandmark(PoseLandmark.RIGHT_HEEL)
        val leftAnkle = pose.getPoseLandmark(PoseLandmark.LEFT_ANKLE)
        val rightAnkle = pose.getPoseLandmark(PoseLandmark.RIGHT_ANKLE)

        fun valid(lm: PoseLandmark?) = lm != null && lm.inFrameLikelihood >= 0.55f
        fun insideZone(lm: PoseLandmark?): Boolean {
            if (!valid(lm)) return false
            val x = lm!!.position.x / imageWidth
            val y = lm.position.y / imageHeight
            return x in zoneLeft..zoneRight && y in zoneTop..zoneBottom
        }
        fun nearFloor(lm: PoseLandmark?): Boolean {
            if (!insideZone(lm)) return false
            val y = lm!!.position.y / imageHeight
            return y >= zoneBottom - floorBand
        }

        // Treat either foot as supporting contact; pause only when both feet are clearly airborne.
        val leftContact = nearFloor(left) || nearFloor(leftHeel) || nearFloor(leftAnkle)
        val rightContact = nearFloor(right) || nearFloor(rightHeel) || nearFloor(rightAnkle)
        val anyFootVisible = valid(left) || valid(right) || valid(leftHeel) || valid(rightHeel)
        val contactNow = leftContact || rightContact
        val now = SystemClock.elapsedRealtime()

        if (contactNow) {
            if (!inContact) {
                inContact = true
                contactStartedAt = now
            }
        } else if (inContact && anyFootVisible) {
            accumulatedMs += now - contactStartedAt
            inContact = false
        }

        val total = accumulatedMs + if (inContact) now - contactStartedAt else 0L
        runOnUiThread {
            if (now - lastUiUpdate > 100) {
                timerText.text = formatTime(total)
                lastUiUpdate = now
            }
            when {
                total >= 5000 && !reached5 -> {
                    reached5 = true; reached3 = true; reached1 = true
                    phase.text = "ШТРАФ"
                    phase.setTextColor(Color.RED)
                    status.text = "5 СЕКУНД — СОБЫТИЕ ЗАФИКСИРОВАНО"
                    tone.startTone(ToneGenerator.TONE_CDMA_ALERT_CALL_GUARD, 900)
                }
                total >= 3000 && !reached3 -> {
                    reached3 = true; reached1 = true
                    phase.text = "ПРЕДУПРЕЖДЕНИЕ"
                    phase.setTextColor(Color.YELLOW)
                    tone.startTone(ToneGenerator.TONE_PROP_BEEP2, 500)
                }
                total >= 1000 && !reached1 -> {
                    reached1 = true
                    phase.text = "ВНИМАНИЕ"
                    phase.setTextColor(Color.GREEN)
                    tone.startTone(ToneGenerator.TONE_PROP_BEEP, 250)
                }
                inContact -> {
                    phase.text = "КОНТАКТ"
                    phase.setTextColor(Color.GREEN)
                    status.text = "НОГА В КОНТРОЛЬНОЙ ЗОНЕ"
                }
                else -> {
                    phase.text = "ПАУЗА"
                    phase.setTextColor(Color.LTGRAY)
                    status.text = if (anyFootVisible) "ОТРЫВ — ТАЙМЕР НА ПАУЗЕ" else "НОГИ НЕ ОБНАРУЖЕНЫ"
                }
            }
        }
    }

    private fun resetTimer() {
        accumulatedMs = 0L
        contactStartedAt = 0L
        inContact = false
        reached1 = false; reached3 = false; reached5 = false
        timerText.text = "00:00.0"
        phase.text = "ОЖИДАНИЕ"
        phase.setTextColor(Color.GREEN)
        status.text = "ИЩУ НОГИ В ЗОНЕ"
    }

    private fun formatTime(ms: Long): String {
        val tenths = ms / 100
        val minutes = tenths / 600
        val seconds = (tenths / 10) % 60
        val tenth = tenths % 10
        return "%02d:%02d.%d".format(minutes, seconds, tenth)
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        detector.close()
        tone.release()
    }
}
