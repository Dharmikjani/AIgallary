package com.djgallery.app.ai

data class FacePoint(val x: Float, val y: Float)

data class DetectedFace(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val score: Float,
    val keypoints: List<FacePoint> // 5 points: leftEye, rightEye, nose, mouthLeft, mouthRight
)

data class RgbImageBuffer(
    val width: Int,
    val height: Int,
    val argbPixels: IntArray
)
