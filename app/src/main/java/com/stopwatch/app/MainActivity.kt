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
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {
    private lateinit var preview: PreviewView
    private lateinit var status: TextView
    private lateinit var timerText: TextView
    private lateinit var phase: TextView
    private lateinit var greenLight: TextView
    private lateinit var yellowLight: TextView
    private lateinit var redLight: TextView
    private lateinit var penaltyLog: TextView
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val detector by lazy {
        PoseDetection.getClient(PoseDetectorOptions.Builder()
            .setDetectorMode(PoseDetectorOptions.STREAM_MODE).build())
    }
    // Alarm stream + maximum ToneGenerator volume. Actual loudness also depends on phone volume.
    private val tone by lazy { ToneGenerator(AudioManager.STREAM_ALARM, 100) }
    private val processing = AtomicBoolean(false)

    // Image-space zone. Calibrate these values for the actual camera position.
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
        greenLight = findViewById(R.id.greenLight)
        yellowLight = findViewById(R.id.yellowLight)
        redLight = findViewById(R.id.redLight)
        penaltyLog = findViewById(R.id.penaltyLog)
        findViewById<Button>(R.id.reset).setOnClickListener { resetTimer("СБРОС ВРУЧНУЮ") }
        loadPenaltyLog()
        updateLights(0L)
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
            val previewUseCase = Preview.Builder().build().also { it.setSurfaceProvider(preview.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
            analysis.setAnalyzer(cameraExecutor) { proxy ->
                val media = proxy.image
                if (media == null || !processing.compareAndSet(false, true)) {
                    proxy.close()
                    return@setAnalyzer
                }
                val image = InputImage.fromMediaImage(media, proxy.imageInfo.rotationDegrees)
                detector.process(image)
                    .addOnSuccessListener { pose -> evaluatePose(pose, image.width, image.height) }
                    .addOnFailureListener {
                        runOnUiThread { status.text = "ОШИБКА РАСПОЗНАВАНИЯ" }
                    }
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

    @Synchronized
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

        val anyFootVisible = valid(left) || valid(right) || valid(leftHeel) || valid(rightHeel) || valid(leftAnkle) || valid(rightAnkle)
        val leftContact = nearFloor(left) || nearFloor(leftHeel) || nearFloor(leftAnkle)
        val rightContact = nearFloor(right) || nearFloor(rightHeel) || nearFloor(rightAnkle)
        val contactNow = leftContact || rightContact
        val now = SystemClock.elapsedRealtime()

        // IMPORTANT: if neither foot is detected, clear the whole attempt, not pause it.
        if (!anyFootVisible) {
            accumulatedMs = 0L
            contactStartedAt = 0L
            inContact = false
            reached1 = false
            reached3 = false
            reached5 = false
            runOnUiThread {
                timerText.text = "00:00.0"
                phase.text = "ОЖИДАНИЕ"
                phase.setTextColor(Color.WHITE)
                status.text = "НОГИ НЕ ОБНАРУЖЕНЫ — ТАЙМЕР СБРОШЕН"
                updateLights(0L)
            }
            return
        }

        if (contactNow) {
            if (!inContact) {
                inContact = true
                contactStartedAt = now
            }
        } else if (inContact) {
            accumulatedMs += now - contactStartedAt
            inContact = false
            contactStartedAt = 0L
        }

        val total = accumulatedMs + if (inContact) now - contactStartedAt else 0L
        runOnUiThread {
            if (now - lastUiUpdate > 80) {
                timerText.text = formatTime(total)
                updateLights(total)
                lastUiUpdate = now
            }
            when {
                total >= 5000 && !reached5 -> {
                    reached5 = true; reached3 = true; reached1 = true
                    phase.text = "ШТРАФ"
                    phase.setTextColor(Color.RED)
                    status.text = "5 СЕКУНД — ШТРАФ ЗАПИСАН"
                    playLoudAlert()
                    addPenalty("5 секунд контакта")
                }
                total >= 3000 && !reached3 -> {
                    reached3 = true; reached1 = true
                    phase.text = "ПРЕДУПРЕЖДЕНИЕ"
                    phase.setTextColor(Color.YELLOW)
                    status.text = "3 СЕКУНДЫ — ПРЕДУПРЕЖДЕНИЕ"
                    tone.startTone(ToneGenerator.TONE_CDMA_ALERT_CALL_GUARD, 900)
                }
                total >= 1000 && !reached1 -> {
                    reached1 = true
                    phase.text = "ВНИМАНИЕ"
                    phase.setTextColor(Color.GREEN)
                    status.text = "1 СЕКУНДА — ВНИМАНИЕ"
                    tone.startTone(ToneGenerator.TONE_PROP_BEEP2, 650)
                }
                inContact -> {
                    phase.text = "КОНТАКТ"
                    phase.setTextColor(Color.GREEN)
                    status.text = "НОГА В КОНТРОЛЬНОЙ ЗОНЕ"
                }
                else -> {
                    phase.text = "ПАУЗА"
                    phase.setTextColor(Color.LTGRAY)
                    status.text = "НОГИ В КАДРЕ, НО КОНТАКТА НЕТ — ТАЙМЕР НА ПАУЗЕ"
                }
            }
        }
    }

    private fun updateLights(ms: Long) {
        val greenOn = ms >= 1000L
        val yellowOn = ms >= 3000L
        val redOn = ms >= 5000L
        greenLight.setTextColor(if (greenOn) Color.rgb(0, 255, 70) else Color.rgb(55, 75, 60))
        yellowLight.setTextColor(if (yellowOn) Color.YELLOW else Color.rgb(80, 75, 45))
        redLight.setTextColor(if (redOn) Color.RED else Color.rgb(85, 45, 45))
    }

    private fun playLoudAlert() {
        tone.startTone(ToneGenerator.TONE_CDMA_EMERGENCY_RINGBACK, 1800)
    }

    private fun addPenalty(reason: String) {
        val stamp = SimpleDateFormat("dd.MM.yyyy HH:mm:ss", Locale.getDefault()).format(Date())
        val entry = "$stamp — ШТРАФ: $reason"
        val prefs = getSharedPreferences("stop_watch", MODE_PRIVATE)
        val old = prefs.getString("penalties", "") ?: ""
        val updated = if (old.isBlank()) entry else "$entry\n$old"
        prefs.edit().putString("penalties", updated).apply()
        penaltyLog.text = updated
    }

    private fun loadPenaltyLog() {
        penaltyLog.text = getSharedPreferences("stop_watch", MODE_PRIVATE)
            .getString("penalties", "Журнал пока пуст") ?: "Журнал пока пуст"
    }

    @Synchronized
    private fun resetTimer(message: String) {
        accumulatedMs = 0L
        contactStartedAt = 0L
        inContact = false
        reached1 = false; reached3 = false; reached5 = false
        timerText.text = "00:00.0"
        phase.text = "ОЖИДАНИЕ"
        phase.setTextColor(Color.WHITE)
        status.text = message
        updateLights(0L)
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
