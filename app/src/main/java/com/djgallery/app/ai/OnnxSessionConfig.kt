package com.djgallery.app.ai

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession

/**
 * Configures ONNX Runtime sessions with hardware offload (NNAPI / XNNPACK) on Android
 * while safely falling back to pure CPU if the device driver rejects acceleration.
 */
object OnnxSessionConfig {
    private fun numThreads(): Int = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)

    private fun isAndroidRuntime(): Boolean =
        System.getProperty("java.vm.name")?.contains("Dalvik", ignoreCase = true) == true

    fun cpuOptions(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(numThreads())
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }

    private fun acceleratedOptions(): OrtSession.SessionOptions = cpuOptions().apply {
        if (isAndroidRuntime()) {
            try {
                addNnapi()
            } catch (_: Throwable) {
                // NNAPI unavailable or unsupported on this device
            }
            try {
                addXnnpack(mapOf("intra_op_num_threads" to numThreads().toString()))
            } catch (_: Throwable) {
                // XNNPACK unavailable on this build/ABI
            }
        }
    }

    fun createSession(env: OrtEnvironment, modelPath: String): OrtSession {
        return try {
            env.createSession(modelPath, acceleratedOptions())
        } catch (_: Throwable) {
            env.createSession(modelPath, cpuOptions())
        }
    }

    fun createSession(env: OrtEnvironment, modelBytes: ByteArray): OrtSession {
        return try {
            env.createSession(modelBytes, acceleratedOptions())
        } catch (_: Throwable) {
            env.createSession(modelBytes, cpuOptions())
        }
    }
}
