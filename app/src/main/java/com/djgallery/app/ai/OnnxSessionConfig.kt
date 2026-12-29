package com.djgallery.app.ai

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File

/**
 * Configures ONNX Runtime sessions for mobile big.LITTLE CPUs (e.g. Galaxy M14 5G Exynos 1330):
 * - Auto-detects performance (big) core count so threads do not stall on slow efficiency cores.
 * - Disables busy-wait thread spinning to cut thermal throttling during long gallery scans.
 * - Uses XNNPACK EP on Android when supported, with safe fallback to standard CPU EP.
 */
object OnnxSessionConfig {
    private val isAndroid: Boolean by lazy {
        System.getProperty("java.runtime.name")?.contains("Android", ignoreCase = true) == true
    }

    private val optimalThreads: Int by lazy { detectOptimalThreads() }

    private fun detectOptimalThreads(): Int {
        if (!isAndroid) {
            return Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
        }
        val bigCores = detectBigCoreCount()
        return if (bigCores != null) {
            bigCores.coerceIn(2, 4)
        } else {
            // Safe default on mobile big.LITTLE SoCs to avoid fast+slow core barrier stalls
            2
        }
    }

    private fun detectBigCoreCount(): Int? {
        return try {
            val cpuDir = File("/sys/devices/system/cpu")
            val freqs = cpuDir.listFiles { f ->
                f.isDirectory && f.name.startsWith("cpu") && f.name.drop(3).all(Char::isDigit)
            }?.mapNotNull { dir ->
                val freqFile = File(dir, "cpufreq/cpuinfo_max_freq")
                if (freqFile.canRead()) freqFile.readText().trim().toLongOrNull() else null
            }.orEmpty()
            if (freqs.size < 2) return null
            val minFreq = freqs.minOrNull() ?: return null
            val maxFreq = freqs.maxOrNull() ?: return null
            if (maxFreq <= (minFreq * 1.05).toLong()) {
                return freqs.size.coerceIn(1, 4)
            }
            val cutoff = (minFreq * 1.05).toLong()
            freqs.count { it > cutoff }.takeIf { it > 0 }
        } catch (_: Throwable) {
            null
        }
    }

    private fun buildOptions(useXnnpack: Boolean): OrtSession.SessionOptions {
        val threads = optimalThreads
        return OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
            setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setMemoryPatternOptimization(true)
            setCPUArenaAllocator(true)
            try {
                addConfigEntry("session.intra_op.allow_spinning", "0")
            } catch (_: Throwable) {
            }
            if (useXnnpack) {
                addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
            }
        }
    }

    fun cpuOptions(): OrtSession.SessionOptions = buildOptions(useXnnpack = false)

    fun createSession(env: OrtEnvironment, modelPath: String): OrtSession {
        if (isAndroid) {
            try {
                return buildOptions(useXnnpack = true).use { opts ->
                    env.createSession(modelPath, opts)
                }
            } catch (_: Throwable) {
                // Fall back to standard CPU EP if XNNPACK is unavailable or rejects an op
            }
        }
        return cpuOptions().use { opts ->
            env.createSession(modelPath, opts)
        }
    }

    fun createSession(env: OrtEnvironment, modelBytes: ByteArray): OrtSession {
        if (isAndroid) {
            try {
                return buildOptions(useXnnpack = true).use { opts ->
                    env.createSession(modelBytes, opts)
                }
            } catch (_: Throwable) {
            }
        }
        return cpuOptions().use { opts ->
            env.createSession(modelBytes, opts)
        }
    }
}
