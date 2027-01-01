package com.djgallery.app.ui.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Fullscreen
import androidx.compose.material.icons.filled.FullscreenExit
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.AsyncImage
import coil.request.ImageRequest
import com.djgallery.app.ai.FaceClusterMember
import com.djgallery.app.ai.FaceIslandData
import com.djgallery.app.ai.FaceIslandSummary
import com.djgallery.app.ai.FaceRadarData
import com.djgallery.app.ai.FaceRadarNode
import com.djgallery.app.ai.FaceUniverseData
import com.djgallery.app.ai.PhotoCompareResult
import com.djgallery.app.ai.PhotoCosmosData
import com.djgallery.app.ai.PhotoRadarData
import com.djgallery.app.ai.PhotoUniverseNode
import com.djgallery.app.ai.RawFaceNode
import com.djgallery.app.ai.RawFacesData
import com.djgallery.app.ai.UniverseEngine
import com.djgallery.app.ai.UniverseSnapshot
import com.djgallery.app.ai.Vec3
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.ui.GalleryViewModel
import com.djgallery.app.ui.components.FaceCropTransformation
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

private enum class UniverseDomain(val label: String) {
    FACES("Faces"),
    PHOTOS("Photos")
}

private enum class FaceMode(val label: String) {
    COSMOS("3D"),
    ISLAND("Island"),
    RAW_PCA("Raw PCA"),
    RAW_AXES("Raw 3 Axes"),
    FACE_RADAR("Face Radar")
}

private enum class PhotoMode(val label: String) {
    COSMOS("Cosmos"),
    RADAR("Exact Radar")
}

private enum class FaceLens(val label: String) {
    IDENTITY("Identity"),
    ERA("Era"),
    MATCH("Tight"),
    VIDEO("Video")
}

private enum class LinkMode(val label: String) {
    OFF("Off"),
    SIM("512-D"),
    TOGETHER("Together")
}

private enum class PhotoLens(val label: String) {
    ERA("Era"),
    ALBUM("Album"),
    SIZE("Size"),
    DIST("Dist")
}

private val UNIVERSE_PALETTE = listOf(
    Color(0xFF38BDF8), Color(0xFF818CF8), Color(0xFFF472B6), Color(0xFF34D399),
    Color(0xFFFBBF24), Color(0xFFFB923C), Color(0xFFA78CFA), Color(0xFF2DD4BF),
    Color(0xFFF87171), Color(0xFF60A5FA)
)

private fun idColor(id: Long?): Color {
    val k = abs((id ?: 0L).toInt()) % UNIVERSE_PALETTE.size
    return UNIVERSE_PALETTE[k]
}

private fun hashColor(name: String): Color {
    var h = 0
    for (c in name) h = (h shl 5) - h + c.code
    return UNIVERSE_PALETTE[abs(h) % UNIVERSE_PALETTE.size]
}

private fun eraColor(year: Int?, minY: Int?, maxY: Int?): Color {
    if (year == null || minY == null || maxY == null) return Color(0xFF64748B)
    val t = ((year - minY).toFloat() / max(1, maxY - minY).toFloat()).coerceIn(0f, 1f)
    return if (t < 0.5f) lerp(Color(0xFF38BDF8), Color(0xFFA78BFA), t * 2f)
    else lerp(Color(0xFFA78BFA), Color(0xFFFBBF24), (t - 0.5f) * 2f)
}

private fun distColor(d: Float): Color {
    val t = (d / 0.85f).coerceIn(0f, 1f)
    return if (t < 0.5f) lerp(Color(0xFF34D399), Color(0xFFFBBF24), t * 2f)
    else lerp(Color(0xFFFBBF24), Color(0xFFF43F5E), (t - 0.5f) * 2f)
}

private fun simColor(sim: Float, lo: Float = 0.28f, hi: Float = 0.80f): Color {
    val t = ((sim - lo) / max(0.01f, hi - lo)).coerceIn(0f, 1f)
    return if (t < 0.5f) lerp(Color(0xFFF87171), Color(0xFFFBBF24), t * 2f)
    else lerp(Color(0xFFFBBF24), Color(0xFF34D399), (t - 0.5f) * 2f)
}

private data class ProjectedHit(
    val id: Long,
    val sx: Float,
    val sy: Float,
    val depth: Float,
    val halfW: Float,
    val halfH: Float,
    val worldPos: Vec3
)

private fun project3d(p: Vec3, w: Float, h: Float, yaw: Float, pitch: Float, zoom: Float, tx: Float, ty: Float, tz: Float): Triple<Float, Float, Pair<Float, Float>>? {
    val px = p.x - tx; val py = p.y - ty; val pz = p.z - tz
    val cy = cos(yaw); val sy = sin(yaw)
    val cp = cos(pitch); val sp = sin(pitch)
    val x1 = px * cy - pz * sy
    val z1 = px * sy + pz * cy
    val y2 = py * cp - z1 * sp
    val z2 = py * sp + z1 * cp
    val fov = 3.1f
    val denom = fov + z2
    if (denom <= 0.20f) return null
    val persp = fov / denom
    val base = min(w, h) * 0.42f * zoom
    return Triple(w * 0.5f + x1 * base * persp, h * 0.5f - y2 * base * persp, z2 to persp)
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun UniverseScreen(
    viewModel: GalleryViewModel,
    isFullscreen: Boolean,
    onToggleFullscreen: () -> Unit,
    onOpenPerson: (Long) -> Unit,
    onOpenMedia: (MediaEntity) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var domain by remember { mutableStateOf(UniverseDomain.FACES) }
    var faceMode by remember { mutableStateOf(FaceMode.COSMOS) }
    var photoMode by remember { mutableStateOf(PhotoMode.COSMOS) }
    var usePcaLayout by remember { mutableStateOf(false) }
    var faceLens by remember { mutableStateOf(FaceLens.IDENTITY) }
    var linkMode by remember { mutableStateOf(LinkMode.SIM) }
    var photoLens by remember { mutableStateOf(PhotoLens.ERA) }
    var photoFilter by remember { mutableStateOf("all") }
    var radarIncludeFar by remember { mutableStateOf(false) }
    var autoDrift by remember { mutableStateOf(false) } // NEVER auto-scroll until user enables!

    var dimX by remember { mutableIntStateOf(0) }
    var dimY by remember { mutableIntStateOf(1) }
    var dimZ by remember { mutableIntStateOf(2) }
    var showAxesDialog by remember { mutableStateOf(false) }

    var snapshot by remember { mutableStateOf<UniverseSnapshot?>(null) }
    var loading by remember { mutableStateOf(true) }
    var errorMsg by remember { mutableStateOf<String?>(null) }
    var reloadNonce by remember { mutableIntStateOf(0) }

    var faceCosmos by remember { mutableStateOf<FaceUniverseData?>(null) }
    var faceIsland by remember { mutableStateOf<FaceIslandData?>(null) }
    var rawFaces by remember { mutableStateOf<RawFacesData?>(null) }
    var faceRadar by remember { mutableStateOf<FaceRadarData?>(null) }
    var photoCosmos by remember { mutableStateOf<PhotoCosmosData?>(null) }
    var photoRadar by remember { mutableStateOf<PhotoRadarData?>(null) }
    var compareResult by remember { mutableStateOf<PhotoCompareResult?>(null) }

    var islandPersonId by remember { mutableStateOf<Long?>(null) }
    var outlierThreshOverride by remember { mutableStateOf<Float?>(null) }
    var radarFaceId by remember { mutableStateOf<Long?>(null) }
    var radarMediaId by remember { mutableStateOf<Long?>(null) }
    var selectedId by remember { mutableStateOf<Long?>(null) }
    var renameTarget by remember { mutableStateOf<Pair<Long, String>?>(null) }
    var pendingOutlierRemove by remember { mutableStateOf<Pair<Long, List<Long>>?>(null) }
    var showGestureHint by remember { mutableStateOf(true) }

    // Camera state (static until user drags/pinches/taps!)
    var yaw by remember { mutableFloatStateOf(0.52f) }
    var pitch by remember { mutableFloatStateOf(0.24f) }
    var zoom by remember { mutableFloatStateOf(1.05f) }
    var tx by remember { mutableFloatStateOf(0f) }
    var ty by remember { mutableFloatStateOf(0f) }
    var tz by remember { mutableFloatStateOf(0f) }
    var flyTarget by remember { mutableStateOf<Vec3?>(null) }
    var flyZoom by remember { mutableFloatStateOf(1.5f) }
    var canvasTick by remember { mutableIntStateOf(0) }
    val lastHitsRef = remember { java.util.concurrent.atomic.AtomicReference<List<ProjectedHit>>(emptyList()) }

    val spriteCache = remember(context) {
        UniverseSpriteCache(context) { canvasTick++ }
    }
    DisposableEffect(spriteCache) {
        onDispose { spriteCache.close() }
    }

    // Load deterministic ambient background stars once
    val ambientStars = remember {
        var seed = 1337L
        fun rnd(): Float {
            seed = (seed * 1664525L + 1013904223L) and 0xFFFFFFFFL
            return seed.toFloat() / 4294967296f
        }
        List(140) { Triple(rnd(), rnd(), 0.6f + rnd() * 1.4f) }
    }

    fun resetCamera(defaultZoom: Float = 1.05f) {
        flyTarget = Vec3(0f, 0f, 0f)
        flyZoom = defaultZoom
        yaw = 0.52f
        pitch = 0.24f
    }

    androidx.activity.compose.BackHandler(
        enabled = !isFullscreen && (selectedId != null || faceMode != FaceMode.COSMOS || photoMode != PhotoMode.COSMOS)
    ) {
        when {
            selectedId != null -> {
                selectedId = null
                compareResult = null
            }
            domain == UniverseDomain.FACES && faceMode != FaceMode.COSMOS -> {
                faceMode = FaceMode.COSMOS
                outlierThreshOverride = null
                resetCamera()
            }
            domain == UniverseDomain.PHOTOS && photoMode != PhotoMode.COSMOS -> {
                photoMode = PhotoMode.COSMOS
                compareResult = null
                resetCamera()
            }
        }
    }

    var lastRefreshedNonce by remember { mutableIntStateOf(0) }

    // Load / compute active view off the main thread
    LaunchedEffect(reloadNonce, domain, faceMode, photoMode, usePcaLayout, photoFilter, radarIncludeFar, islandPersonId, radarFaceId, radarMediaId, dimX, dimY, dimZ) {
        loading = true
        errorMsg = null
        try {
            val shouldForceRefresh = reloadNonce > lastRefreshedNonce
            val snap = withContext(Dispatchers.Default) {
                viewModel.loadUniverseSnapshot(forceRefresh = shouldForceRefresh)
            }
            if (shouldForceRefresh) lastRefreshedNonce = reloadNonce
            snapshot = snap
            if (snap.faceCount == 0) {
                loading = false
                return@LaunchedEffect
            }
            val layoutStr = if (usePcaLayout) "pca" else "umap"
            when (domain) {
                UniverseDomain.FACES -> when (faceMode) {
                    FaceMode.COSMOS -> {
                        val res = withContext(Dispatchers.Default) {
                            UniverseEngine.buildFaceUniverse(snap, minPhotos = 2, maxPeople = 110, layout = layoutStr)
                        }
                        faceCosmos = res
                    }
                    FaceMode.ISLAND -> {
                        val pid = islandPersonId ?: faceCosmos?.nodes?.firstOrNull()?.personId ?: snap.entries.firstOrNull { it.face.personId != null }?.face?.personId
                        if (pid != null) {
                            val res = withContext(Dispatchers.Default) {
                                UniverseEngine.buildFaceIsland(snap, pid)
                            }
                            if (islandPersonId != pid) islandPersonId = pid
                            faceIsland = res
                        }
                    }
                    FaceMode.RAW_PCA -> {
                        val res = withContext(Dispatchers.Default) {
                            UniverseEngine.buildRawFacesSpace(snap, mode = "raw_pca", maxFaces = 340)
                        }
                        rawFaces = res
                    }
                    FaceMode.RAW_AXES -> {
                        val res = withContext(Dispatchers.Default) {
                            UniverseEngine.buildRawFacesSpace(snap, mode = "raw_axes", maxFaces = 340, dimX = dimX, dimY = dimY, dimZ = dimZ)
                        }
                        rawFaces = res
                    }
                    FaceMode.FACE_RADAR -> {
                        val fid = radarFaceId ?: faceCosmos?.nodes?.firstOrNull()?.coverFaceRef?.faceId ?: snap.entries.first().face.faceId
                        val res = withContext(Dispatchers.Default) {
                            UniverseEngine.buildFaceMetricRadar(snap, fid, limit = 110, includeFar = radarIncludeFar)
                        }
                        if (radarFaceId != fid) radarFaceId = fid
                        faceRadar = res
                    }
                }
                UniverseDomain.PHOTOS -> when (photoMode) {
                    PhotoMode.COSMOS -> {
                        val res = withContext(Dispatchers.Default) {
                            UniverseEngine.buildPhotoCosmos(snap, maxPhotos = 100, groupFilter = photoFilter, layout = layoutStr)
                        }
                        photoCosmos = res
                    }
                    PhotoMode.RADAR -> {
                        val mid = radarMediaId ?: photoCosmos?.nodes?.firstOrNull()?.mediaStoreId ?: snap.entries.first().media.mediaStoreId
                        val res = withContext(Dispatchers.Default) {
                            UniverseEngine.buildPhotoMetricRadar(snap, mid, limit = 80)
                        }
                        if (radarMediaId != mid) radarMediaId = mid
                        photoRadar = res
                    }
                }
            }
        } catch (t: Throwable) {
            errorMsg = t.message ?: t.javaClass.simpleName
        } finally {
            loading = false
        }
    }

    // Drive smooth fly-to lerp or optional user-enabled Drift ONLY when needed (zero idle CPU burn!)
    LaunchedEffect(flyTarget, autoDrift) {
        while (flyTarget != null || autoDrift) {
            withFrameNanos {
                val ft = flyTarget
                if (ft != null) {
                    val k = 0.16f
                    tx += (ft.x - tx) * k
                    ty += (ft.y - ty) * k
                    tz += (ft.z - tz) * k
                    zoom += (flyZoom - zoom) * k
                    if (abs(ft.x - tx) < 0.005f && abs(ft.y - ty) < 0.005f && abs(ft.z - tz) < 0.005f && abs(flyZoom - zoom) < 0.015f) {
                        tx = ft.x; ty = ft.y; tz = ft.z; zoom = flyZoom
                        flyTarget = null
                    }
                } else if (autoDrift) {
                    yaw += 0.004f
                }
            }
        }
    }

    val cosmicBg = remember {
        Brush.radialGradient(
            colors = listOf(Color(0xFF0C152B), Color(0xFF060B18), Color(0xFF02040A))
        )
    }

    val textPaint = remember {
        android.graphics.Paint().apply {
            isAntiAlias = true
            textAlign = android.graphics.Paint.Align.CENTER
            textSize = 26f
            color = android.graphics.Color.WHITE
            typeface = android.graphics.Typeface.DEFAULT_BOLD
        }
    }
    val pillBgPaint = remember {
        android.graphics.Paint().apply {
            isAntiAlias = true
            color = android.graphics.Color.argb(210, 5, 10, 22)
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(cosmicBg)
    ) {
        // ── Main 3D Canvas ──
        if (!loading && errorMsg == null && (snapshot?.faceCount ?: 0) > 0) {
            Canvas(
                modifier = Modifier
                    .fillMaxSize()
                    .pointerInput(Unit) {
                        detectTransformGestures { _, pan, gestureZoom, _ ->
                            flyTarget = null
                            if (gestureZoom != 1f) {
                                zoom = (zoom * gestureZoom).coerceIn(0.45f, 5.2f)
                            }
                            if (pan != Offset.Zero) {
                                yaw += pan.x * 0.007f
                                pitch = (pitch + pan.y * 0.007f).coerceIn(-1.42f, 1.42f)
                            }
                        }
                    }
                    .pointerInput(domain, faceMode, photoMode) {
                        val minHitPx = 24.dp.toPx()
                        detectTapGestures(
                            onTap = { pos ->
                                showGestureHint = false
                                val hit = lastHitsRef.get().asReversed().firstOrNull {
                                    abs(pos.x - it.sx) <= max(minHitPx, it.halfW + 10f) &&
                                        abs(pos.y - it.sy) <= max(minHitPx, it.halfH + 10f)
                                }
                                if (hit != null) {
                                    selectedId = hit.id
                                    compareResult = null
                                    flyTarget = hit.worldPos
                                    flyZoom = max(zoom, 1.55f)
                                } else {
                                    selectedId = null
                                    compareResult = null
                                }
                            },
                            onDoubleTap = { pos ->
                                showGestureHint = false
                                val hit = lastHitsRef.get().asReversed().firstOrNull {
                                    abs(pos.x - it.sx) <= max(minHitPx, it.halfW + 10f) &&
                                        abs(pos.y - it.sy) <= max(minHitPx, it.halfH + 10f)
                                }
                                if (hit == null) {
                                    resetCamera()
                                    return@detectTapGestures
                                }
                                when (domain) {
                                    UniverseDomain.FACES -> when (faceMode) {
                                        FaceMode.COSMOS -> {
                                            islandPersonId = hit.id
                                            outlierThreshOverride = null
                                            selectedId = null
                                            tx = 0f; ty = 0f; tz = 0f; zoom = 1.12f
                                            faceMode = FaceMode.ISLAND
                                        }
                                        FaceMode.RAW_PCA, FaceMode.RAW_AXES, FaceMode.FACE_RADAR -> {
                                            radarFaceId = hit.id
                                            selectedId = hit.id
                                            tx = 0f; ty = 0f; tz = 0f; zoom = 1.1f
                                            faceMode = FaceMode.FACE_RADAR
                                        }
                                        FaceMode.ISLAND -> {
                                            val f = faceIsland?.neighbors?.firstOrNull { it.faceId == hit.id }
                                            if (f?.personId != null) {
                                                islandPersonId = f.personId
                                                selectedId = null
                                                tx = 0f; ty = 0f; tz = 0f; zoom = 1.12f
                                            } else {
                                                radarFaceId = hit.id
                                                selectedId = hit.id
                                                tx = 0f; ty = 0f; tz = 0f; zoom = 1.1f
                                                faceMode = FaceMode.FACE_RADAR
                                            }
                                        }
                                    }
                                    UniverseDomain.PHOTOS -> {
                                        radarMediaId = hit.id
                                        selectedId = hit.id
                                        compareResult = null
                                        tx = 0f; ty = 0f; tz = 0f; zoom = 1.08f
                                        photoMode = PhotoMode.RADAR
                                    }
                                }
                            }
                        )
                    }
            ) {
                // Force redraw when async sprites decode
                @Suppress("UNUSED_EXPRESSION")
                canvasTick
                val w = size.width
                val h = size.height

                // Ambient parallax micro-stars
                for ((sx, sy, sr) in ambientStars) {
                    val ox = (((sx + yaw * 0.05f) % 1f) + 1f) % 1f
                    val oy = (((sy + pitch * 0.05f) % 1f) + 1f) % 1f
                    drawCircle(Color(0x55DCEBFF), radius = sr, center = Offset(ox * w, oy * h))
                }

                // Draw orbital / calibrated metric distance rings
                val isMetricRadar = (domain == UniverseDomain.FACES && faceMode == FaceMode.FACE_RADAR) ||
                    (domain == UniverseDomain.PHOTOS && photoMode == PhotoMode.RADAR)
                val ringSpecs = if (isMetricRadar) {
                    listOf(
                        Triple(0.2f, "d=0.20 • 80%", Color(0xFF34D399)),
                        Triple(0.4f, "d=0.40 • 60%", Color(0xFF38BDF8)),
                        Triple(0.6f, "d=0.60 • 40%", Color(0xFFFBBF24)),
                        Triple(0.8f, "d=0.80 • 20%", Color(0xFFF43F5E))
                    )
                } else {
                    listOf(
                        Triple(0.65f, "", Color(0xFF38BDF8)),
                        Triple(1.05f, "", Color(0xFFA78BFA))
                    )
                }
                for ((r, lbl, col) in ringSpecs) {
                    val path = Path()
                    var started = false
                    for (i in 0..64) {
                        val a = (i / 64.0) * 2.0 * PI
                        val pr = project3d(Vec3((cos(a) * r).toFloat(), 0f, (sin(a) * r).toFloat()), w, h, yaw, pitch, zoom, tx, ty, tz)
                        if (pr == null) { started = false; continue }
                        if (!started) { path.moveTo(pr.first, pr.second); started = true }
                        else path.lineTo(pr.first, pr.second)
                    }
                    drawPath(path, col.copy(alpha = if (isMetricRadar) 0.34f else 0.14f), style = Stroke(width = if (isMetricRadar) 2f else 1.2f))
                    if (lbl.isNotEmpty()) {
                        project3d(Vec3(r, 0f, 0f), w, h, yaw, pitch, zoom, tx, ty, tz)?.let { lp ->
                            drawPillText(lbl, lp.first, lp.second, col, textPaint, pillBgPaint)
                        }
                    }
                }

                // Draw X/Y/Z axes for untouched raw views
                if (domain == UniverseDomain.FACES && (faceMode == FaceMode.RAW_PCA || faceMode == FaceMode.RAW_AXES)) {
                    val labels = if (faceMode == FaceMode.RAW_AXES) {
                        val d = rawFaces?.dims ?: intArrayOf(0, 1, 2)
                        listOf("dim[${d[0]}]", "dim[${d[1]}]", "dim[${d[2]}]")
                    } else listOf("PC1", "PC2", "PC3")
                    val ends = listOf(Vec3(1.05f, 0f, 0f), Vec3(0f, 1.05f, 0f), Vec3(0f, 0f, 1.05f))
                    for (i in 0..2) {
                        val neg = Vec3(-ends[i].x, -ends[i].y, -ends[i].z)
                        val a = project3d(neg, w, h, yaw, pitch, zoom, tx, ty, tz)
                        val b = project3d(ends[i], w, h, yaw, pitch, zoom, tx, ty, tz)
                        if (a != null && b != null) {
                            drawLine(Color(0x4494A3B8), Offset(a.first, a.second), Offset(b.first, b.second), strokeWidth = 1.5f)
                            drawPillText(labels[i], b.first + 18f, b.second, Color(0xFF93C5FD), textPaint, pillBgPaint)
                        }
                    }
                }

                val hits = ArrayList<ProjectedHit>()

                when (domain) {
                    UniverseDomain.FACES -> when (faceMode) {
                        FaceMode.COSMOS -> {
                            val data = faceCosmos ?: return@Canvas
                            for (st in data.stars) {
                                val pr = project3d(st, w, h, yaw, pitch, zoom, tx, ty, tz) ?: continue
                                drawCircle(Color(0x5594A3B8), radius = (2.2f * pr.third.second).coerceIn(1f, 3.5f), center = Offset(pr.first, pr.second))
                            }
                            val projMap = HashMap<Long, Pair<FaceIslandSummary, Triple<Float, Float, Pair<Float, Float>>>>()
                            for (n in data.nodes) {
                                val pr = project3d(n.pos, w, h, yaw, pitch, zoom, tx, ty, tz) ?: continue
                                projMap[n.personId] = n to pr
                            }
                            val selNode = data.nodes.firstOrNull { it.personId == selectedId }
                            if (linkMode == LinkMode.TOGETHER) {
                                for (e in data.coEdges) {
                                    val isSel = selectedId != null && (e.a == selectedId || e.b == selectedId)
                                    if (selectedId != null && !isSel) continue
                                    if (selectedId == null && e.count < 4) continue
                                    val pa = projMap[e.a]?.second ?: continue
                                    val pb = projMap[e.b]?.second ?: continue
                                    drawLine(
                                        Color(0xFFFBBF24).copy(alpha = if (isSel) 0.85f else 0.25f),
                                        Offset(pa.first, pa.second), Offset(pb.first, pb.second),
                                        strokeWidth = if (isSel) 3.2f else 1.4f
                                    )
                                }
                            } else if (linkMode == LinkMode.SIM && selNode != null) {
                                val sp = projMap[selNode.personId]?.second
                                if (sp != null) {
                                    for (nb in selNode.topNeighbors) {
                                        val dp = projMap[nb.personId]?.second ?: continue
                                        val col = simColor(nb.sim)
                                        drawLine(col.copy(alpha = 0.85f), Offset(sp.first, sp.second), Offset(dp.first, dp.second), strokeWidth = 2.6f)
                                        drawPillText("${(nb.sim * 100).roundToInt()}%", (sp.first + dp.first) * 0.5f, (sp.second + dp.second) * 0.5f, col, textPaint, pillBgPaint)
                                    }
                                }
                            }

                            val sorted = data.nodes.mapNotNull { n -> projMap[n.personId]?.let { n to it.second } }
                                .sortedByDescending { it.second.third.first }
                            for ((n, pr) in sorted) {
                                val baseR = (18f + sqrt(n.photoCount.toFloat()) * 4.2f).coerceAtMost(54f)
                                val r = (baseR * pr.third.second * sqrt(zoom.coerceAtLeast(0.55f))).coerceIn(10f, 82f)
                                val isSel = n.personId == selectedId
                                val drawR = if (isSel) r * 1.2f else r
                                val col = when (faceLens) {
                                    FaceLens.ERA -> eraColor(n.medianYear, data.yearMin, data.yearMax)
                                    FaceLens.MATCH -> simColor(n.cohesion, 0.36f, 0.80f)
                                    FaceLens.VIDEO -> if (n.videoFaceCount > 0) Color(0xFFFBBF24) else simColor(n.avgQuality)
                                    FaceLens.IDENTITY -> idColor(n.personId)
                                }
                                val spr = if (drawR >= 14f || isSel) spriteCache.getFaceSprite(n.coverFaceRef) else null
                                if (spr != null) {
                                    drawImage(spr, dstOffset = IntOffset((pr.first - drawR).roundToInt(), (pr.second - drawR).roundToInt()), dstSize = IntSize((drawR * 2).roundToInt(), (drawR * 2).roundToInt()))
                                } else {
                                    drawCircle(col, radius = drawR, center = Offset(pr.first, pr.second))
                                }
                                drawCircle(if (isSel) Color.White else col, radius = drawR, center = Offset(pr.first, pr.second), style = Stroke(if (isSel) 5f else 2.8f))
                                if (isSel || n.isPinned || (n.isNamed && drawR >= 24f)) {
                                    val short = if (n.name.length > 14) n.name.take(13) + "…" else n.name
                                    drawPillText(short, pr.first, pr.second + drawR + 18f, Color.White, textPaint, pillBgPaint)
                                }
                                hits.add(ProjectedHit(n.personId, pr.first, pr.second, pr.third.first, drawR, drawR, n.pos))
                            }
                        }

                        FaceMode.ISLAND -> {
                            val data = faceIsland ?: return@Canvas
                            val outTh = outlierThreshOverride ?: data.outlierThresh
                            val all = data.faces + data.neighbors
                            val sorted = all.mapNotNull { f -> project3d(f.pos, w, h, yaw, pitch, zoom, tx, ty, tz)?.let { f to it } }
                                .sortedByDescending { it.second.third.first }
                            for ((f, pr) in sorted) {
                                val baseR = if (f.isForeign) 26f else (20f + f.qualityScore * 12f)
                                val r = (baseR * pr.third.second * sqrt(zoom.coerceAtLeast(0.55f))).coerceIn(9f, 70f)
                                val isSel = f.faceId == selectedId
                                val isOut = !f.isForeign && f.sim < outTh
                                val col = when {
                                    isSel -> Color.White
                                    f.isForeign -> Color(0xFFF472B6)
                                    isOut -> Color(0xFFEF4444)
                                    faceLens == FaceLens.ERA -> eraColor(f.year, data.yearMin, data.yearMax)
                                    faceLens == FaceLens.VIDEO && f.isVideo -> Color(0xFFFBBF24)
                                    else -> simColor(f.sim, 0.28f, 0.80f)
                                }
                                val spr = if (r >= 12f || isSel) spriteCache.getFaceSprite(f.cropRef) else null
                                if (spr != null) {
                                    drawImage(spr, dstOffset = IntOffset((pr.first - r).roundToInt(), (pr.second - r).roundToInt()), dstSize = IntSize((r * 2).roundToInt(), (r * 2).roundToInt()))
                                } else {
                                    drawCircle(col, radius = r, center = Offset(pr.first, pr.second))
                                }
                                drawCircle(
                                    col, radius = r, center = Offset(pr.first, pr.second),
                                    style = Stroke(width = if (isSel || isOut) 4.2f else 2.4f, pathEffect = if (f.isForeign && !isSel) PathEffect.dashPathEffect(floatArrayOf(8f, 6f)) else null)
                                )
                                hits.add(ProjectedHit(f.faceId, pr.first, pr.second, pr.third.first, r, r, f.pos))
                            }
                        }

                        FaceMode.RAW_PCA, FaceMode.RAW_AXES -> {
                            val data = rawFaces ?: return@Canvas
                            val sorted = data.faces.mapNotNull { f -> project3d(f.pos, w, h, yaw, pitch, zoom, tx, ty, tz)?.let { f to it } }
                                .sortedByDescending { it.second.third.first }
                            for ((f, pr) in sorted) {
                                val r = (15f * pr.third.second * sqrt(zoom.coerceAtLeast(0.55f))).coerceIn(7f, 52f)
                                val isSel = f.faceId == selectedId
                                val col = if (isSel) Color.White else idColor(f.personId)
                                val spr = if (r >= 12f || isSel) spriteCache.getFaceSprite(f.cropRef) else null
                                if (spr != null) {
                                    drawImage(spr, dstOffset = IntOffset((pr.first - r).roundToInt(), (pr.second - r).roundToInt()), dstSize = IntSize((r * 2).roundToInt(), (r * 2).roundToInt()))
                                } else {
                                    drawCircle(col, radius = r, center = Offset(pr.first, pr.second))
                                }
                                drawCircle(col, radius = r, center = Offset(pr.first, pr.second), style = Stroke(if (isSel) 4.5f else 2f))
                                hits.add(ProjectedHit(f.faceId, pr.first, pr.second, pr.third.first, r, r, f.pos))
                            }
                        }

                        FaceMode.FACE_RADAR -> {
                            val data = faceRadar ?: return@Canvas
                            val all = listOf(data.target) + data.faces
                            val tp = project3d(data.target.pos, w, h, yaw, pitch, zoom, tx, ty, tz)
                            val sel = data.faces.firstOrNull { it.faceId == selectedId }
                            if (tp != null && sel != null) {
                                project3d(sel.pos, w, h, yaw, pitch, zoom, tx, ty, tz)?.let { sp ->
                                    val col = if (sel.samePerson) Color(0xFF34D399) else Color(0xFFF472B6)
                                    drawLine(col, Offset(tp.first, tp.second), Offset(sp.first, sp.second), strokeWidth = 3.2f)
                                    drawPillText(
                                        String.format(Locale.US, "d=%.3f • %d%% • %.1f°", sel.cosineDist, (sel.sim * 100).roundToInt(), sel.angleDeg),
                                        (tp.first + sp.first) * 0.5f, (tp.second + sp.second) * 0.5f, col, textPaint, pillBgPaint
                                    )
                                }
                            }
                            val sorted = all.mapNotNull { f -> project3d(f.pos, w, h, yaw, pitch, zoom, tx, ty, tz)?.let { f to it } }
                                .sortedByDescending { it.second.third.first }
                            for ((f, pr) in sorted) {
                                val r = ((if (f.isTarget) 42f else 24f) * pr.third.second * sqrt(zoom.coerceAtLeast(0.55f))).coerceIn(10f, 76f)
                                val isSel = f.faceId == selectedId || f.isTarget
                                val col = if (f.isTarget) Color.White else if (f.samePerson) Color(0xFF34D399) else Color(0xFFF472B6)
                                val spr = spriteCache.getFaceSprite(f.cropRef)
                                if (spr != null) {
                                    drawImage(spr, dstOffset = IntOffset((pr.first - r).roundToInt(), (pr.second - r).roundToInt()), dstSize = IntSize((r * 2).roundToInt(), (r * 2).roundToInt()))
                                } else {
                                    drawCircle(col, radius = r, center = Offset(pr.first, pr.second))
                                }
                                drawCircle(col, radius = r, center = Offset(pr.first, pr.second), style = Stroke(if (isSel) 4.8f else 2.6f))
                                hits.add(ProjectedHit(f.faceId, pr.first, pr.second, pr.third.first, r, r, f.pos))
                            }
                        }
                    }

                    UniverseDomain.PHOTOS -> {
                        val isRadar = photoMode == PhotoMode.RADAR
                        val nodes = if (isRadar) {
                            val r = photoRadar ?: return@Canvas
                            listOf(r.target) + r.nodes
                        } else {
                            val c = photoCosmos ?: return@Canvas
                            for (st in c.stars) {
                                val pr = project3d(st, w, h, yaw, pitch, zoom, tx, ty, tz) ?: continue
                                drawCircle(Color(0x5594A3B8), radius = (2.2f * pr.third.second).coerceIn(1f, 3.2f), center = Offset(pr.first, pr.second))
                            }
                            c.nodes
                        }
                        val yMin = photoCosmos?.yearMin
                        val yMax = photoCosmos?.yearMax
                        val nodeMap = nodes.associateBy { it.mediaStoreId }
                        val selNode = nodeMap[selectedId] ?: if (isRadar) photoRadar?.target else null

                        // Exact distance ruler beam
                        if (isRadar && photoRadar != null && selNode != null && !selNode.isTarget) {
                            val tp = project3d(photoRadar!!.target.pos, w, h, yaw, pitch, zoom, tx, ty, tz)
                            val sp = project3d(selNode.pos, w, h, yaw, pitch, zoom, tx, ty, tz)
                            if (tp != null && sp != null) {
                                val col = distColor(selNode.cosineDist)
                                drawLine(col, Offset(tp.first, tp.second), Offset(sp.first, sp.second), strokeWidth = 3.2f)
                                drawPillText(
                                    String.format(Locale.US, "d=%.3f • %d%% • %.1f°", selNode.cosineDist, (selNode.sim * 100).roundToInt(), selNode.angleDeg),
                                    (tp.first + sp.first) * 0.5f, (tp.second + sp.second) * 0.5f, col, textPaint, pillBgPaint
                                )
                            }
                        } else if (!isRadar && selNode != null && linkMode != LinkMode.OFF) {
                            val sp = project3d(selNode.pos, w, h, yaw, pitch, zoom, tx, ty, tz)
                            if (sp != null) {
                                for (nb in selNode.topNeighbors) {
                                    val np = nodeMap[nb.mediaStoreId]?.let { project3d(it.pos, w, h, yaw, pitch, zoom, tx, ty, tz) } ?: continue
                                    val col = distColor(nb.cosineDist)
                                    drawLine(col.copy(alpha = 0.8f), Offset(sp.first, sp.second), Offset(np.first, np.second), strokeWidth = 2.4f)
                                }
                            }
                        }

                        val sorted = nodes.mapNotNull { n -> project3d(n.pos, w, h, yaw, pitch, zoom, tx, ty, tz)?.let { n to it } }
                            .sortedByDescending { it.second.third.first }
                        for ((n, pr) in sorted) {
                            val baseLong = if (n.isTarget) 96f else if (isRadar) 62f else (50f + min(24f, n.faceCount * 4.5f))
                            val longSide = (baseLong * pr.third.second * Math.pow(zoom.coerceAtLeast(0.55f).toDouble(), 0.72).toFloat()).coerceIn(22f, 150f)
                            val cw = if (n.aspect >= 1f) longSide else max(18f, longSide * n.aspect)
                            val ch = if (n.aspect >= 1f) max(18f, longSide / n.aspect) else longSide
                            val isSel = n.mediaStoreId == selectedId || n.isTarget
                            val dw = if (isSel) cw * 1.18f else cw
                            val dh = if (isSel) ch * 1.18f else ch
                            val x0 = pr.first - dw * 0.5f; val y0 = pr.second - dh * 0.5f
                            val col = when {
                                isSel -> Color.White
                                isRadar -> distColor(n.cosineDist)
                                photoLens == PhotoLens.ALBUM -> hashColor(n.albumName)
                                photoLens == PhotoLens.SIZE -> when {
                                    n.faceCount >= 5 -> Color(0xFFF472B6)
                                    n.faceCount >= 3 -> Color(0xFFFBBF24)
                                    n.faceCount == 2 -> Color(0xFF34D399)
                                    else -> Color(0xFF38BDF8)
                                }
                                photoLens == PhotoLens.DIST && selNode != null -> {
                                    val nb = selNode.topNeighbors.firstOrNull { it.mediaStoreId == n.mediaStoreId }
                                    if (nb != null) distColor(nb.cosineDist) else Color(0xFF334155)
                                }
                                else -> eraColor(n.year, yMin, yMax)
                            }
                            val spr = spriteCache.getPhotoSprite(n.mediaStoreId, n.contentUri, n.isVideo)
                            if (spr != null) {
                                drawImage(spr, dstOffset = IntOffset(x0.roundToInt(), y0.roundToInt()), dstSize = IntSize(dw.roundToInt(), dh.roundToInt()))
                            } else {
                                drawRoundRect(Color(0xFF1E293B), Offset(x0, y0), Size(dw, dh), CornerRadius(10f, 10f))
                            }
                            drawRoundRect(col, Offset(x0, y0), Size(dw, dh), CornerRadius(10f, 10f), style = Stroke(if (isSel) 4.5f else 2.2f))
                            if (dw >= 40f && n.faceCount >= 2) {
                                drawPillText("${n.faceCount}f", x0 + dw - 18f, y0 + 14f, Color(0xFFFDE68A), textPaint, pillBgPaint)
                            }
                            hits.add(ProjectedHit(n.mediaStoreId, pr.first, pr.second, pr.third.first, dw * 0.5f, dh * 0.5f, n.pos))
                        }
                    }
                }
                lastHitsRef.set(hits)
            }
        }

        // ── Loading / Empty / Error overlay ──
        if (loading) {
            Column(Modifier.align(Alignment.Center), horizontalAlignment = Alignment.CenterHorizontally) {
                CircularProgressIndicator(color = Color(0xFF38BDF8))
                Spacer(Modifier.height(10.dp))
                Text("Mapping 3D Universe…", color = Color(0xFFE2E8F0), fontSize = 14.sp)
            }
        } else if (errorMsg != null) {
            Column(Modifier.align(Alignment.Center).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text("Universe unavailable", color = Color.White, fontWeight = FontWeight.Bold)
                Text(errorMsg ?: "", color = Color(0xFF94A3B8), fontSize = 12.sp)
                Spacer(Modifier.height(8.dp))
                Button(onClick = { reloadNonce++ }) { Text("Retry") }
            }
        } else if ((snapshot?.faceCount ?: 0) == 0) {
            Column(Modifier.align(Alignment.Center).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text("No scanned faces yet", color = Color.White, style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.height(6.dp))
                Text("Run a face scan from the People tab to populate your 3D Face & Photo Universe.", color = Color(0xFF94A3B8), fontSize = 13.sp)
            }
        } else {
            val activeEmpty = when (domain) {
                UniverseDomain.FACES -> when (faceMode) {
                    FaceMode.COSMOS -> faceCosmos?.nodes?.isEmpty() == true
                    FaceMode.ISLAND -> faceIsland == null
                    FaceMode.RAW_PCA, FaceMode.RAW_AXES -> rawFaces?.faces?.isEmpty() == true
                    FaceMode.FACE_RADAR -> faceRadar == null
                }
                UniverseDomain.PHOTOS -> when (photoMode) {
                    PhotoMode.COSMOS -> photoCosmos?.nodes?.isEmpty() == true
                    PhotoMode.RADAR -> photoRadar == null
                }
            }
            if (activeEmpty) {
                Column(Modifier.align(Alignment.Center).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Text("Nothing matches this filter", color = Color.White, style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(6.dp))
                    Text("Switch filter or return to Cosmos to see more items.", color = Color(0xFF94A3B8), fontSize = 13.sp)
                    Spacer(Modifier.height(10.dp))
                    Button(onClick = {
                        photoFilter = "all"
                        faceMode = FaceMode.COSMOS
                        photoMode = PhotoMode.COSMOS
                        selectedId = null
                        resetCamera()
                    }) { Text("Show All") }
                }
            }
        }

        // ── Top Floating Glass HUD (hidden in Fullscreen except tiny exit button) ──
        if (!isFullscreen) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .statusBarsPadding()
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    UniverseDomain.entries.forEach { d ->
                        FilterChip(
                            selected = domain == d,
                            onClick = {
                                domain = d; selectedId = null; compareResult = null; resetCamera()
                            },
                            label = { Text(d.label, fontSize = 12.sp) }
                        )
                    }
                    Spacer(Modifier.weight(1f))
                    IconButton(onClick = { resetCamera() }) {
                        Icon(Icons.Filled.Refresh, contentDescription = "Reset", tint = Color.White)
                    }
                    IconButton(onClick = onToggleFullscreen) {
                        Icon(Icons.Filled.Fullscreen, contentDescription = "Fullscreen", tint = Color.White)
                    }
                }

                // Mode pills row
                Row(
                    modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    if (domain == UniverseDomain.FACES) {
                        listOf(FaceMode.COSMOS, FaceMode.RAW_PCA, FaceMode.RAW_AXES, FaceMode.FACE_RADAR).forEach { m ->
                            FilterChip(
                                selected = faceMode == m || (m == FaceMode.COSMOS && faceMode == FaceMode.ISLAND),
                                onClick = { faceMode = m; selectedId = null; outlierThreshOverride = null; resetCamera() },
                                label = { Text(m.label, fontSize = 11.5.sp) }
                            )
                        }
                        if (faceMode == FaceMode.COSMOS) {
                            FilterChip(selected = usePcaLayout, onClick = { usePcaLayout = !usePcaLayout }, label = { Text(if (usePcaLayout) "PCA" else "k-NN", fontSize = 11.5.sp) })
                            FilterChip(selected = linkMode == LinkMode.TOGETHER, onClick = { linkMode = if (linkMode == LinkMode.TOGETHER) LinkMode.SIM else LinkMode.TOGETHER }, label = { Text(linkMode.label, fontSize = 11.5.sp) })
                        }
                        if (faceMode == FaceMode.RAW_AXES) {
                            FilterChip(selected = true, onClick = { showAxesDialog = true }, label = { Text("[$dimX,$dimY,$dimZ]", fontSize = 11.5.sp) })
                        }
                        if (faceMode == FaceMode.FACE_RADAR) {
                            FilterChip(selected = radarIncludeFar, onClick = { radarIncludeFar = !radarIncludeFar }, label = { Text(if (radarIncludeFar) "Near+Far" else "Closest", fontSize = 11.5.sp) })
                        }
                        if (faceMode != FaceMode.COSMOS) {
                            FilterChip(selected = false, onClick = { faceMode = FaceMode.COSMOS; selectedId = null; resetCamera() }, label = { Text("← Cosmos", fontSize = 11.5.sp) })
                        }
                    } else {
                        PhotoMode.entries.forEach { pm ->
                            FilterChip(
                                selected = photoMode == pm,
                                onClick = { photoMode = pm; selectedId = null; compareResult = null; resetCamera() },
                                label = { Text(pm.label, fontSize = 11.5.sp) }
                            )
                        }
                        if (photoMode == PhotoMode.RADAR) {
                            FilterChip(selected = false, onClick = { photoMode = PhotoMode.COSMOS; selectedId = null; compareResult = null; resetCamera() }, label = { Text("← Cosmos", fontSize = 11.5.sp) })
                        }
                        if (photoMode == PhotoMode.COSMOS) {
                            listOf("all" to "All", "solo" to "Solo", "duo" to "Duo", "group" to "Group", "video" to "Video").forEach { (k, lbl) ->
                                FilterChip(selected = photoFilter == k, onClick = { photoFilter = k; selectedId = null }, label = { Text(lbl, fontSize = 11.5.sp) })
                            }
                            FilterChip(selected = usePcaLayout, onClick = { usePcaLayout = !usePcaLayout }, label = { Text(if (usePcaLayout) "PCA" else "k-NN", fontSize = 11.5.sp) })
                        }
                    }
                    FilterChip(selected = autoDrift, onClick = { autoDrift = !autoDrift }, label = { Text("Drift", fontSize = 11.5.sp) })
                }

                // Compact live math fidelity readout
                val infoText = when {
                    domain == UniverseDomain.FACES && faceMode == FaceMode.COSMOS && faceCosmos != null ->
                        "${faceCosmos!!.nodes.size} islands • ${faceCosmos!!.totalFacesAll} faces • ${faceCosmos!!.computeMs}ms"
                    domain == UniverseDomain.FACES && faceMode == FaceMode.RAW_PCA && rawFaces != null -> {
                        val ev = rawFaces!!.explainedPct
                        String.format(Locale.US, "Raw PCA • %.1f%% var • r=%.2f • 0 repulsion", ev[0] + ev[1] + ev[2], rawFaces!!.distanceFidelity)
                    }
                    domain == UniverseDomain.FACES && faceMode == FaceMode.RAW_AXES && rawFaces != null ->
                        String.format(Locale.US, "Raw [%d,%d,%d] • r=%.2f • exact DB coords", dimX, dimY, dimZ, rawFaces!!.distanceFidelity)
                    domain == UniverseDomain.FACES && faceMode == FaceMode.FACE_RADAR && faceRadar != null ->
                        "Exact Radar • r = 1−sim • ${faceRadar!!.sameCount} same / ${faceRadar!!.diffCount} diff"
                    domain == UniverseDomain.FACES && faceMode == FaceMode.ISLAND && faceIsland != null ->
                        "${faceIsland!!.name} • ${faceIsland!!.shownFaces}/${faceIsland!!.totalFaces} faces + ${faceIsland!!.neighbors.size} lookalikes"
                    domain == UniverseDomain.PHOTOS && photoMode == PhotoMode.COSMOS && photoCosmos != null ->
                        String.format(Locale.US, "%d/%d photos • %d faces • Fidelity r=%.2f", photoCosmos!!.nodes.size, photoCosmos!!.totalIndexedPhotos, photoCosmos!!.totalFaces, photoCosmos!!.distanceFidelity)
                    domain == UniverseDomain.PHOTOS && photoMode == PhotoMode.RADAR && photoRadar != null ->
                        "Exact Metric Radar • ${photoRadar!!.searchedPhotos} photos searched"
                    else -> null
                }
                if (infoText != null) {
                    Text(
                        text = infoText,
                        color = Color(0xFF93C5FD),
                        fontSize = 11.sp,
                        modifier = Modifier
                            .background(Color(0xAA040812), RoundedCornerShape(999.dp))
                            .padding(horizontal = 10.dp, vertical = 3.dp)
                    )
                }
                if (showGestureHint && !loading && errorMsg == null && (snapshot?.faceCount ?: 0) > 0) {
                    Text(
                        text = "Drag to orbit • Pinch to zoom • Double-tap to enter  ✕",
                        color = Color(0xFFE2E8F0),
                        fontSize = 10.5.sp,
                        modifier = Modifier
                            .background(Color(0x990F172A), RoundedCornerShape(999.dp))
                            .clickable { showGestureHint = false }
                            .padding(horizontal = 10.dp, vertical = 3.dp)
                    )
                }
            }
        } else {
            IconButton(
                onClick = onToggleFullscreen,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .statusBarsPadding()
                    .padding(12.dp)
                    .background(Color(0xAA050A16), CircleShape)
            ) {
                Icon(Icons.Filled.FullscreenExit, contentDescription = "Exit Fullscreen", tint = Color.White)
            }
        }

        // ── Bottom Floating Inspector Card (compact, only shown when item selected or Island outlier slider) ──
        if (!isFullscreen && !loading && errorMsg == null) {
            Box(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 10.dp, vertical = 8.dp)
            ) {
                when {
                    domain == UniverseDomain.FACES && faceMode == FaceMode.COSMOS && selectedId != null -> {
                        val sel = faceCosmos?.nodes?.firstOrNull { it.personId == selectedId }
                        if (sel != null) {
                            Surface(color = Color(0xEB0B1222), shape = RoundedCornerShape(20.dp), modifier = Modifier.fillMaxWidth().border(1.dp, Color(0x3338BDF8), RoundedCornerShape(20.dp))) {
                                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                        AsyncImage(
                                            model = ImageRequest.Builder(context).data(sel.coverFaceRef.contentUri).transformations(FaceCropTransformation(sel.coverFaceRef.leftNorm, sel.coverFaceRef.topNorm, sel.coverFaceRef.rightNorm, sel.coverFaceRef.bottomNorm)).build(),
                                            contentDescription = null,
                                            modifier = Modifier.size(46.dp).clip(CircleShape).border(2.dp, idColor(sel.personId), CircleShape),
                                            contentScale = ContentScale.Crop
                                        )
                                        Column(Modifier.weight(1f)) {
                                            Text(sel.name, color = Color.White, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                            Text("${sel.photoCount}p • Tight ${(sel.cohesion * 100).roundToInt()}%${sel.firstYear?.let { " • $it–${sel.lastYear}" } ?: ""}", color = Color(0xFF94A3B8), fontSize = 11.5.sp)
                                        }
                                        IconButton(onClick = { selectedId = null }) { Icon(Icons.Filled.Close, null, tint = Color(0xFF94A3B8)) }
                                    }
                                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                        Button(onClick = { islandPersonId = sel.personId; selectedId = null; tx = 0f; ty = 0f; tz = 0f; zoom = 1.12f; faceMode = FaceMode.ISLAND }, modifier = Modifier.weight(1f)) { Text("Warp In", fontSize = 12.sp) }
                                        OutlinedButton(onClick = { onOpenPerson(sel.personId) }, modifier = Modifier.weight(1f)) { Text("Album", fontSize = 12.sp) }
                                        OutlinedButton(onClick = { renameTarget = sel.personId to (if (sel.isNamed) sel.name else "") }, modifier = Modifier.weight(1f)) { Text("Rename", fontSize = 12.sp) }
                                    }
                                }
                            }
                        }
                    }

                    domain == UniverseDomain.FACES && faceMode == FaceMode.ISLAND -> {
                        val isl = faceIsland
                        val selFace = isl?.let { (it.faces + it.neighbors).firstOrNull { f -> f.faceId == selectedId } }
                        if (isl != null && selFace != null) {
                            Surface(color = Color(0xEB0B1222), shape = RoundedCornerShape(20.dp), modifier = Modifier.fillMaxWidth().border(1.dp, Color(0x3338BDF8), RoundedCornerShape(20.dp))) {
                                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                        AsyncImage(
                                            model = ImageRequest.Builder(context).data(selFace.cropRef.contentUri).transformations(FaceCropTransformation(selFace.cropRef.leftNorm, selFace.cropRef.topNorm, selFace.cropRef.rightNorm, selFace.cropRef.bottomNorm)).build(),
                                            contentDescription = null,
                                            modifier = Modifier.size(44.dp).clip(CircleShape).border(2.dp, if (selFace.isForeign) Color(0xFFF472B6) else Color(0xFF38BDF8), CircleShape),
                                            contentScale = ContentScale.Crop
                                        )
                                        Column(Modifier.weight(1f)) {
                                            Text(if (selFace.isForeign) "${selFace.personName} (Lookalike)" else isl.name, color = Color.White, fontWeight = FontWeight.Bold, fontSize = 13.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                            Text("${(selFace.sim * 100).roundToInt()}% match • Q ${(selFace.qualityScore * 100).roundToInt()}% • ${selFace.year ?: "—"}", color = Color(0xFF94A3B8), fontSize = 11.5.sp)
                                        }
                                        IconButton(onClick = { selectedId = null }) { Icon(Icons.Filled.Close, null, tint = Color(0xFF94A3B8)) }
                                    }
                                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                        Button(onClick = { snapshot?.mediaById?.get(selFace.mediaStoreId)?.let(onOpenMedia) }) { Text("Photo", fontSize = 11.5.sp) }
                                        OutlinedButton(onClick = { radarFaceId = selFace.faceId; selectedId = selFace.faceId; faceMode = FaceMode.FACE_RADAR; resetCamera(1.1f) }) { Text("Radar", fontSize = 11.5.sp) }
                                        if (!selFace.isForeign) {
                                            OutlinedButton(onClick = { viewModel.setPersonCoverFace(isl.personId, selFace.faceId); selectedId = null; reloadNonce++ }) { Text("Cover", fontSize = 11.5.sp) }
                                            OutlinedButton(onClick = { viewModel.splitSingleFaceToNewPerson(selFace.faceId, isl.personId, null); selectedId = null; reloadNonce++ }) { Text("Split", fontSize = 11.5.sp) }
                                            OutlinedButton(onClick = { viewModel.rejectFaceFromPerson(selFace.faceId, isl.personId); selectedId = null; reloadNonce++ }, colors = ButtonDefaults.outlinedButtonColors(contentColor = Color(0xFFF87171))) { Text("Eject", fontSize = 11.5.sp) }
                                            OutlinedButton(onClick = { viewModel.ignoreFace(selFace.faceId); selectedId = null; reloadNonce++ }) { Text("Ignore", fontSize = 11.5.sp) }
                                        } else if (selFace.personId != null) {
                                            OutlinedButton(onClick = { islandPersonId = selFace.personId; selectedId = null; resetCamera(1.12f) }) { Text("Warp", fontSize = 11.5.sp) }
                                            OutlinedButton(onClick = { viewModel.mergePersons(listOf(selFace.personId), isl.personId); selectedId = null; reloadNonce++ }) { Text("Merge", fontSize = 11.5.sp) }
                                        }
                                    }
                                }
                            }
                        } else if (isl != null) {
                            val outTh = outlierThreshOverride ?: isl.outlierThresh
                            val outIds = isl.faces.filter { it.sim < outTh }.map { it.faceId }
                            Surface(color = Color(0xDD0B1222), shape = RoundedCornerShape(18.dp), modifier = Modifier.fillMaxWidth()) {
                                Row(Modifier.padding(horizontal = 12.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Text("Outlier < ${(outTh * 100).roundToInt()}%", color = Color.White, fontSize = 11.5.sp)
                                    Slider(value = outTh, onValueChange = { outlierThreshOverride = it }, valueRange = 0.15f..0.70f, modifier = Modifier.weight(1f))
                                    if (outIds.isNotEmpty()) {
                                        Button(
                                            onClick = { pendingOutlierRemove = isl.personId to outIds },
                                            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFDC2626))
                                        ) { Text("Remove ${outIds.size}", fontSize = 11.sp) }
                                    }
                                }
                            }
                        }
                    }

                    domain == UniverseDomain.FACES && (faceMode == FaceMode.RAW_PCA || faceMode == FaceMode.RAW_AXES || faceMode == FaceMode.FACE_RADAR) && selectedId != null -> {
                        val rNode = if (faceMode == FaceMode.FACE_RADAR) faceRadar?.let { (listOf(it.target) + it.faces).firstOrNull { f -> f.faceId == selectedId } } else null
                        val rawNode = if (faceMode != FaceMode.FACE_RADAR) rawFaces?.faces?.firstOrNull { it.faceId == selectedId } else null
                        val title = rNode?.personName ?: rawNode?.personName
                        val fid = rNode?.faceId ?: rawNode?.faceId
                        val mid = rNode?.mediaStoreId ?: rawNode?.mediaStoreId
                        val pid = rNode?.personId ?: rawNode?.personId
                        val ref = rNode?.cropRef ?: rawNode?.cropRef
                        if (title != null && fid != null && mid != null && ref != null) {
                            Surface(color = Color(0xEB0B1222), shape = RoundedCornerShape(20.dp), modifier = Modifier.fillMaxWidth().border(1.dp, Color(0x3338BDF8), RoundedCornerShape(20.dp))) {
                                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                        AsyncImage(
                                            model = ImageRequest.Builder(context).data(ref.contentUri).transformations(FaceCropTransformation(ref.leftNorm, ref.topNorm, ref.rightNorm, ref.bottomNorm)).build(),
                                            contentDescription = null, modifier = Modifier.size(44.dp).clip(CircleShape), contentScale = ContentScale.Crop
                                        )
                                        Column(Modifier.weight(1f)) {
                                            Text(title, color = Color.White, fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                            val sub = if (rNode != null) String.format(Locale.US, "d=%.4f • %.1f° • chord=%.4f • %s", rNode.cosineDist, rNode.angleDeg, rNode.chordDist, if (rNode.samePerson) "Same" else "Diff")
                                            else String.format(Locale.US, "[%.4f, %.4f, %.4f]", rawNode!!.rawX, rawNode.rawY, rawNode.rawZ)
                                            Text(sub, color = Color(0xFF93C5FD), fontSize = 11.sp)
                                        }
                                        IconButton(onClick = { selectedId = null }) { Icon(Icons.Filled.Close, null, tint = Color(0xFF94A3B8)) }
                                    }
                                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                        Button(onClick = { snapshot?.mediaById?.get(mid)?.let(onOpenMedia) }, modifier = Modifier.weight(1f)) { Text("Photo", fontSize = 11.5.sp) }
                                        OutlinedButton(onClick = { radarFaceId = fid; selectedId = fid; faceMode = FaceMode.FACE_RADAR; resetCamera(1.1f) }, modifier = Modifier.weight(1f)) { Text("Radar Here", fontSize = 11.5.sp) }
                                        if (pid != null) OutlinedButton(onClick = { onOpenPerson(pid) }, modifier = Modifier.weight(1f)) { Text("Person", fontSize = 11.5.sp) }
                                    }
                                }
                            }
                        }
                    }

                    domain == UniverseDomain.PHOTOS && selectedId != null -> {
                        val isRadar = photoMode == PhotoMode.RADAR
                        val all = if (isRadar) listOfNotNull(photoRadar?.target) + (photoRadar?.nodes ?: emptyList()) else (photoCosmos?.nodes ?: emptyList())
                        val sel = all.firstOrNull { it.mediaStoreId == selectedId }
                        if (sel != null) {
                            Surface(color = Color(0xEB0B1222), shape = RoundedCornerShape(20.dp), modifier = Modifier.fillMaxWidth().border(1.dp, Color(0x3338BDF8), RoundedCornerShape(20.dp))) {
                                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                        AsyncImage(
                                            model = sel.contentUri, contentDescription = null,
                                            modifier = Modifier.size(width = 62.dp, height = 46.dp).clip(RoundedCornerShape(8.dp)),
                                            contentScale = ContentScale.Crop
                                        )
                                        Column(Modifier.weight(1f)) {
                                            Text(sel.fileName, color = Color.White, fontWeight = FontWeight.Bold, fontSize = 13.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                            val meta = if (isRadar && !sel.isTarget) String.format(Locale.US, "d=%.3f • %d%% • %.1f° • %df", sel.cosineDist, (sel.sim * 100).roundToInt(), sel.angleDeg, sel.faceCount)
                                            else "${sel.albumName} • ${sel.year ?: "—"} • ${sel.faceCount} face(s)"
                                            Text(meta, color = Color(0xFF94A3B8), fontSize = 11.sp)
                                        }
                                        IconButton(onClick = { selectedId = null; compareResult = null }) { Icon(Icons.Filled.Close, null, tint = Color(0xFF94A3B8)) }
                                    }
                                    // ALL faces inside this photo (never just 1 main face!)
                                    if (sel.faces.isNotEmpty()) {
                                        LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                            items(sel.faces, key = { it.faceId }) { f ->
                                                Column(
                                                    horizontalAlignment = Alignment.CenterHorizontally,
                                                    modifier = Modifier.width(48.dp).clickable { f.personId?.let(onOpenPerson) }
                                                ) {
                                                    AsyncImage(
                                                        model = ImageRequest.Builder(context).data(f.cropRef.contentUri).transformations(FaceCropTransformation(f.cropRef.leftNorm, f.cropRef.topNorm, f.cropRef.rightNorm, f.cropRef.bottomNorm)).build(),
                                                        contentDescription = null,
                                                        modifier = Modifier.size(34.dp).clip(CircleShape).border(1.dp, idColor(f.personId), CircleShape),
                                                        contentScale = ContentScale.Crop
                                                    )
                                                    Text(f.personName.take(8), color = Color(0xFFCBD5E1), fontSize = 9.sp, maxLines = 1)
                                                }
                                            }
                                        }
                                    }
                                    compareResult?.let { cmp ->
                                        Text(
                                            String.format(Locale.US, "Compare: d=%.3f • %d%% • %.1f° • %d shared people", cmp.cosineDist, (cmp.sim * 100).roundToInt(), cmp.angleDeg, cmp.sharedPeopleCount),
                                            color = Color(0xFF34D399), fontSize = 11.sp, fontWeight = FontWeight.SemiBold
                                        )
                                    }
                                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                        Button(onClick = { snapshot?.mediaById?.get(sel.mediaStoreId)?.let(onOpenMedia) }, modifier = Modifier.weight(1f)) { Text("Open", fontSize = 11.5.sp) }
                                        OutlinedButton(onClick = { radarMediaId = sel.mediaStoreId; selectedId = sel.mediaStoreId; photoMode = PhotoMode.RADAR; compareResult = null; resetCamera(1.08f) }, modifier = Modifier.weight(1f)) { Text("Exact Radar", fontSize = 11.5.sp) }
                                        if (isRadar && photoRadar != null && !sel.isTarget) {
                                            OutlinedButton(onClick = {
                                                val s = snapshot ?: return@OutlinedButton
                                                scope.launch {
                                                    compareResult = withContext(Dispatchers.Default) {
                                                        UniverseEngine.compareTwoPhotos(s, photoRadar!!.target.mediaStoreId, sel.mediaStoreId)
                                                    }
                                                }
                                            }, modifier = Modifier.weight(1f)) { Text("Compare", fontSize = 11.5.sp) }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Raw 3 Axes Picker Dialog
    if (showAxesDialog) {
        val maxDim = (rawFaces?.embDim ?: 512) - 1
        var xStr by remember { mutableStateOf(dimX.toString()) }
        var yStr by remember { mutableStateOf(dimY.toString()) }
        var zStr by remember { mutableStateOf(dimZ.toString()) }
        AlertDialog(
            onDismissRequest = { showAxesDialog = false },
            title = { Text("Pick Raw 3 Axes (0..$maxDim)") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedTextField(value = xStr, onValueChange = { xStr = it }, label = { Text("X") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.weight(1f), singleLine = true)
                        OutlinedTextField(value = yStr, onValueChange = { yStr = it }, label = { Text("Y") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.weight(1f), singleLine = true)
                        OutlinedTextField(value = zStr, onValueChange = { zStr = it }, label = { Text("Z") }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.weight(1f), singleLine = true)
                    }
                    rawFaces?.topVarDims?.take(6)?.let { tv ->
                        Text("Top variance dims: ${tv.joinToString(", ")}", fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        TextButton(onClick = {
                            dimX = tv.getOrElse(0) { 0 }; dimY = tv.getOrElse(1) { 1 }; dimZ = tv.getOrElse(2) { 2 }
                            showAxesDialog = false
                        }) { Text("Use Top-3 Variance Axes") }
                    }
                }
            },
            confirmButton = {
                Button(onClick = {
                    dimX = (xStr.toIntOrNull() ?: dimX).coerceIn(0, maxDim)
                    dimY = (yStr.toIntOrNull() ?: dimY).coerceIn(0, maxDim)
                    dimZ = (zStr.toIntOrNull() ?: dimZ).coerceIn(0, maxDim)
                    showAxesDialog = false
                }) { Text("Apply") }
            },
            dismissButton = { TextButton(onClick = { showAxesDialog = false }) { Text("Cancel") } }
        )
    }

    pendingOutlierRemove?.let { (pid, outIds) ->
        AlertDialog(
            onDismissRequest = { pendingOutlierRemove = null },
            title = { Text("Remove ${outIds.size} outliers?") },
            text = { Text("These faces will be removed and blocked from this person in a single batch.") },
            confirmButton = {
                Button(
                    onClick = {
                        viewModel.rejectSimilarWrongFaces(outIds, pid)
                        pendingOutlierRemove = null
                        selectedId = null
                        reloadNonce++
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFDC2626))
                ) { Text("Remove ${outIds.size}") }
            },
            dismissButton = {
                TextButton(onClick = { pendingOutlierRemove = null }) { Text("Cancel") }
            }
        )
    }

    renameTarget?.let { (pid, cur) ->
        var txt by remember { mutableStateOf(cur) }
        AlertDialog(
            onDismissRequest = { renameTarget = null },
            title = { Text("Rename Person") },
            text = { OutlinedTextField(value = txt, onValueChange = { txt = it }, label = { Text("Name (blank = Unnamed)") }, singleLine = true) },
            confirmButton = {
                Button(onClick = {
                    viewModel.renamePerson(pid, txt.trim().ifBlank { null })
                    renameTarget = null
                    reloadNonce++
                }) { Text("Save") }
            },
            dismissButton = { TextButton(onClick = { renameTarget = null }) { Text("Cancel") } }
        )
    }
}

private fun DrawScope.drawPillText(
    text: String,
    cx: Float,
    cy: Float,
    color: Color,
    textPaint: android.graphics.Paint,
    bgPaint: android.graphics.Paint
) {
    val tw = textPaint.measureText(text)
    val padX = 12f
    val halfH = 17f
    textPaint.color = android.graphics.Color.argb(
        (color.alpha * 255).toInt(),
        (color.red * 255).toInt(),
        (color.green * 255).toInt(),
        (color.blue * 255).toInt()
    )
    val nc = drawContext.canvas.nativeCanvas
    nc.drawRoundRect(cx - tw * 0.5f - padX, cy - halfH, cx + tw * 0.5f + padX, cy + halfH, halfH, halfH, bgPaint)
    nc.drawText(text, cx, cy + 9f, textPaint)
}
