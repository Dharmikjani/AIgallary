package com.djgallery.app.ai

import com.djgallery.app.data.local.EmbeddingCodec
import com.djgallery.app.data.local.FaceEntity
import com.djgallery.app.data.local.MediaEntity
import com.djgallery.app.data.local.PersonEntity
import java.util.Calendar
import java.util.TimeZone
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

// ── Shared Data Structures ──────────────────────────────────────────────────

data class Vec3(val x: Float, val y: Float, val z: Float)

data class FaceCropRef(
    val faceId: Long,
    val mediaStoreId: Long,
    val contentUri: String,
    val leftNorm: Float,
    val topNorm: Float,
    val rightNorm: Float,
    val bottomNorm: Float,
    val videoTimestampMs: Long? = null
)

data class CachedEmbeddingEntry(
    val face: FaceEntity,
    val vector: FloatArray,
    val media: MediaEntity
)

data class UniverseSnapshot(
    val modelVersion: Int,
    val faceCount: Int,
    val maxFaceId: Long,
    val embDim: Int,
    val entries: List<CachedEmbeddingEntry>,
    val entryByFaceId: Map<Long, CachedEmbeddingEntry>,
    val personsById: Map<Long, PersonEntity>,
    val mediaById: Map<Long, MediaEntity>
)

data class UniverseNeighbor(
    val personId: Long,
    val sim: Float,
    val rejected: Boolean = false
)

data class CoOccurRef(val personId: Long, val count: Int)
data class CoOccurEdge(val a: Long, val b: Long, val count: Int)

data class FaceIslandSummary(
    val personId: Long,
    val name: String,
    val isNamed: Boolean,
    val isPinned: Boolean,
    val photoCount: Int,
    val faceCount: Int,
    val videoFaceCount: Int,
    val coverFaceRef: FaceCropRef,
    val pos: Vec3,
    val cohesion: Float,
    val avgQuality: Float,
    val firstYear: Int?,
    val lastYear: Int?,
    val medianYear: Int?,
    val topNeighbors: List<UniverseNeighbor>,
    val coPeople: List<CoOccurRef>
)

data class FaceUniverseData(
    val nodes: List<FaceIslandSummary>,
    val stars: List<Vec3>,
    val coEdges: List<CoOccurEdge>,
    val yearMin: Int?,
    val yearMax: Int?,
    val layout: String,
    val totalPeopleAll: Int,
    val totalFacesAll: Int,
    val computeMs: Long
)

data class FaceClusterMember(
    val faceId: Long,
    val mediaStoreId: Long,
    val personId: Long?,
    val personName: String,
    val cropRef: FaceCropRef,
    val fileName: String,
    val year: Int?,
    val isVideo: Boolean,
    val videoTimestampMs: Long?,
    val qualityScore: Float,
    val isLocked: Boolean,
    val sim: Float,
    val pos: Vec3,
    val isForeign: Boolean
)

data class FaceIslandData(
    val personId: Long,
    val name: String,
    val isNamed: Boolean,
    val coverFaceRef: FaceCropRef?,
    val totalFaces: Int,
    val shownFaces: Int,
    val cohesion: Float,
    val outlierThresh: Float,
    val faces: List<FaceClusterMember>,
    val neighbors: List<FaceClusterMember>,
    val yearMin: Int?,
    val yearMax: Int?,
    val computeMs: Long
)

data class RawFaceNode(
    val faceId: Long,
    val mediaStoreId: Long,
    val personId: Long?,
    val personName: String,
    val cropRef: FaceCropRef,
    val fileName: String,
    val year: Int?,
    val isVideo: Boolean,
    val qualityScore: Float,
    val pos: Vec3,
    val rawX: Float,
    val rawY: Float,
    val rawZ: Float
)

data class RawFacesData(
    val mode: String, // "raw_pca" | "raw_axes"
    val dims: IntArray,
    val embDim: Int,
    val topVarDims: List<Int>,
    val explainedPct: FloatArray,
    val distanceFidelity: Float,
    val totalFacesAll: Int,
    val faces: List<RawFaceNode>,
    val yearMin: Int?,
    val yearMax: Int?,
    val computeMs: Long
)

data class FaceRadarNode(
    val faceId: Long,
    val mediaStoreId: Long,
    val personId: Long?,
    val personName: String,
    val cropRef: FaceCropRef,
    val fileName: String,
    val year: Int?,
    val isVideo: Boolean,
    val qualityScore: Float,
    val sim: Float,
    val cosineDist: Float,
    val angleDeg: Float,
    val chordDist: Float,
    val pos: Vec3,
    val isTarget: Boolean,
    val samePerson: Boolean
)

data class FaceRadarData(
    val target: FaceRadarNode,
    val faces: List<FaceRadarNode>,
    val sameCount: Int,
    val diffCount: Int,
    val searchedFaces: Int,
    val includeFar: Boolean,
    val computeMs: Long
)

data class PhotoFaceMeta(
    val faceId: Long,
    val personId: Long?,
    val personName: String,
    val quality: Float,
    val cropRef: FaceCropRef
)

data class PhotoUniverseNeighbor(
    val mediaStoreId: Long,
    val sim: Float,
    val cosineDist: Float,
    val angleDeg: Float,
    val chordDist: Float,
    val sharedPeopleCount: Int
)

data class PhotoUniverseNode(
    val mediaStoreId: Long,
    val contentUri: String,
    val fileName: String,
    val albumName: String,
    val isVideo: Boolean,
    val aspect: Float,
    val year: Int?,
    val faceCount: Int,
    val avgQuality: Float,
    val personIds: Set<Long>,
    val faces: List<PhotoFaceMeta>,
    val pos: Vec3,
    val sim: Float = 1f,
    val cosineDist: Float = 0f,
    val angleDeg: Float = 0f,
    val chordDist: Float = 0f,
    val sharedPeopleCount: Int = 0,
    val isTarget: Boolean = false,
    val topNeighbors: List<PhotoUniverseNeighbor> = emptyList()
)

data class PhotoCosmosData(
    val nodes: List<PhotoUniverseNode>,
    val stars: List<Vec3>,
    val albums: List<String>,
    val yearMin: Int?,
    val yearMax: Int?,
    val totalIndexedPhotos: Int,
    val matchingPhotos: Int,
    val totalFaces: Int,
    val layout: String,
    val distanceFidelity: Float,
    val computeMs: Long
)

data class PhotoRadarData(
    val target: PhotoUniverseNode,
    val nodes: List<PhotoUniverseNode>,
    val searchedPhotos: Int,
    val totalFaces: Int,
    val computeMs: Long
)

data class FacePairMatch(
    val faceA: FaceCropRef,
    val faceB: FaceCropRef,
    val personAName: String,
    val personBName: String,
    val sim: Float,
    val angleDeg: Float
)

data class PhotoCompareResult(
    val mediaA: Long,
    val mediaB: Long,
    val fileA: String,
    val fileB: String,
    val faceCountA: Int,
    val faceCountB: Int,
    val sim: Float,
    val cosineDist: Float,
    val angleDeg: Float,
    val chordDist: Float,
    val sharedPeopleCount: Int,
    val matchedPairs: List<FacePairMatch>
)

/**
 * Pure Kotlin 3D Face & Photo Universe math engine (ZERO Android imports — fully JVM testable).
 * Mirrors Web vector_lab.py + photo_universe.py with power-iteration PCA tuned for mobile CPUs.
 */
object UniverseEngine {

    private const val MIN_VALID_MS = 631_152_000_000L // 1990-01-01
    private const val MAX_VALID_MS = 2_524_608_000_000L // 2050-01-01

    fun buildSnapshot(
        faces: List<FaceEntity>,
        persons: List<PersonEntity>,
        mediaList: List<MediaEntity>,
        modelVersion: Int
    ): UniverseSnapshot {
        val mediaById = HashMap<Long, MediaEntity>(mediaList.size)
        for (m in mediaList) if (!m.isTrashed) mediaById[m.mediaStoreId] = m
        val personsById = persons.associateBy { it.personId }

        val entries = ArrayList<CachedEmbeddingEntry>()
        val entryByFaceId = HashMap<Long, CachedEmbeddingEntry>()
        var embDim = 512
        var maxFid = 0L

        for (f in faces) {
            if (f.isIgnored || f.modelVersion != modelVersion) continue
            val blob = f.embedding ?: continue
            if (blob.isEmpty() || (blob.size % 4) != 0) continue
            val media = mediaById[f.mediaStoreId] ?: continue
            val vec = EmbeddingCodec.decode(blob)
            if (vec.isEmpty()) continue
            if (entries.isEmpty()) embDim = vec.size
            else if (vec.size != embDim) continue
            l2NormalizeInPlace(vec)
            val entry = CachedEmbeddingEntry(f, vec, media)
            entries.add(entry)
            entryByFaceId[f.faceId] = entry
            if (f.faceId > maxFid) maxFid = f.faceId
        }

        return UniverseSnapshot(
            modelVersion = modelVersion,
            faceCount = entries.size,
            maxFaceId = maxFid,
            embDim = embDim,
            entries = entries,
            entryByFaceId = entryByFaceId,
            personsById = personsById,
            mediaById = mediaById
        )
    }

    private fun cropRefOf(entry: CachedEmbeddingEntry): FaceCropRef = FaceCropRef(
        faceId = entry.face.faceId,
        mediaStoreId = entry.media.mediaStoreId,
        contentUri = entry.media.contentUri,
        leftNorm = entry.face.leftNorm,
        topNorm = entry.face.topNorm,
        rightNorm = entry.face.rightNorm,
        bottomNorm = entry.face.bottomNorm,
        videoTimestampMs = entry.face.videoTimestampMs
    )

    private fun safeYear(ms: Long): Int? {
        if (ms < MIN_VALID_MS || ms > MAX_VALID_MS) return null
        val cal = Calendar.getInstance(TimeZone.getTimeZone("UTC"))
        cal.timeInMillis = ms
        return cal.get(Calendar.YEAR)
    }

    fun l2NormalizeInPlace(v: FloatArray): FloatArray {
        var sumSq = 0.0
        for (x in v) sumSq += x * x
        val n = sqrt(sumSq).toFloat()
        if (n >= 1e-8f) {
            val inv = 1f / n
            for (i in v.indices) v[i] *= inv
        }
        return v
    }

    fun dot(a: FloatArray, b: FloatArray): Float {
        val len = min(a.size, b.size)
        var s = 0f
        for (i in 0 until len) s += a[i] * b[i]
        return s
    }

    private fun meanCentroid(vecs: List<FloatArray>, dim: Int): FloatArray {
        val c = FloatArray(dim)
        if (vecs.isEmpty()) return c
        for (v in vecs) for (i in 0 until dim) c[i] += v[i]
        return l2NormalizeInPlace(c)
    }

    private fun vecDist(a: Vec3, b: Vec3): Float {
        val dx = a.x - b.x
        val dy = a.y - b.y
        val dz = a.z - b.z
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    private fun vecNorm(a: Vec3): Float = sqrt(a.x * a.x + a.y * a.y + a.z * a.z)

    private fun fibonacciSphere(n: Int, radius: Float = 0.85f): Array<Vec3> {
        if (n <= 0) return emptyArray()
        val golden = PI * (1.0 + sqrt(5.0))
        return Array(n) { i ->
            val idx = i + 0.5
            val phi = acos((1.0 - 2.0 * idx / max(1.0, n.toDouble())).coerceIn(-1.0, 1.0))
            val theta = golden * idx
            Vec3(
                x = (sin(phi) * cos(theta) * radius).toFloat(),
                y = (cos(phi) * radius).toFloat(),
                z = (sin(phi) * sin(theta) * radius).toFloat()
            )
        }
    }

    internal data class PcaBasis(
        val coords: Array<Vec3>,
        val mean: FloatArray,
        val evecs: Array<FloatArray>, // 3 x dim
        val explainedPct: FloatArray
    )

    /**
     * Fast O(N * D * 3) power-iteration PCA with deflation — exact top-3 principal directions
     * without allocating a 512x512 covariance matrix or running full Jacobi eigendecomposition.
     */
    internal fun computePcaBasis3d(vectors: List<FloatArray>, dim: Int, iters: Int = 26): PcaBasis {
        val n = vectors.size
        val mean = FloatArray(dim)
        val evecs = Array(3) { FloatArray(dim) }
        val pct = FloatArray(3)
        if (n == 0) return PcaBasis(emptyArray(), mean, evecs, pct)
        for (v in vectors) for (i in 0 until dim) mean[i] += v[i]
        val invN = 1f / n.toFloat()
        for (i in 0 until dim) mean[i] *= invN

        if (n == 1) return PcaBasis(arrayOf(Vec3(0f, 0f, 0f)), mean, evecs, floatArrayOf(100f, 0f, 0f))

        val centered = Array(n) { idx ->
            val src = vectors[idx]
            FloatArray(dim) { d -> src[d] - mean[d] }
        }
        var totalVar = 0.0
        for (row in centered) for (x in row) totalVar += x * x

        val coords = Array(n) { FloatArray(3) }
        val foundVars = DoubleArray(3)
        val residual = Array(n) { idx -> centered[idx].copyOf() }

        for (comp in 0 until 3) {
            // Deterministic seed vector (avoid symmetry trapping)
            val w = FloatArray(dim) { d ->
                val a = (d + 1) * (comp + 3)
                sin(a * 0.713).toFloat()
            }
            l2NormalizeInPlace(w)

            val next = FloatArray(dim)
            val proj = FloatArray(n)
            for (it in 0 until iters) {
                next.fill(0f)
                for (i in 0 until n) {
                    val p = dot(residual[i], w)
                    proj[i] = p
                    val row = residual[i]
                    for (d in 0 until dim) next[d] += row[d] * p
                }
                // Orthogonalize against previously extracted components
                for (prev in 0 until comp) {
                    val ov = dot(next, evecs[prev])
                    val pe = evecs[prev]
                    for (d in 0 until dim) next[d] -= pe[d] * ov
                }
                var ns = 0.0
                for (x in next) ns += x * x
                if (ns < 1e-12) break
                val inv = (1.0 / sqrt(ns)).toFloat()
                for (d in 0 until dim) w[d] = next[d] * inv
            }

            // Compute final scores and variance for this PC
            var vSum = 0.0
            for (i in 0 until n) {
                val s = dot(residual[i], w)
                coords[i][comp] = s
                vSum += s * s
            }
            foundVars[comp] = vSum
            evecs[comp] = w
            // Deflate residual
            for (i in 0 until n) {
                val s = coords[i][comp]
                val row = residual[i]
                for (d in 0 until dim) row[d] -= w[d] * s
            }
        }

        if (totalVar > 1e-12) {
            for (c in 0 until 3) {
                pct[c] = ((foundVars[c] / totalVar) * 100.0).toFloat()
            }
        }
        return PcaBasis(
            coords = Array(n) { i -> Vec3(coords[i][0], coords[i][1], coords[i][2]) },
            mean = mean,
            evecs = evecs,
            explainedPct = pct
        )
    }

    private fun projectOntoBasis(vec: FloatArray, mean: FloatArray, evecs: Array<FloatArray>): Vec3 {
        var x = 0f; var y = 0f; var z = 0f
        val e0 = evecs[0]; val e1 = evecs[1]; val e2 = evecs[2]
        for (d in vec.indices) {
            val dv = vec[d] - mean[d]
            x += dv * e0[d]
            y += dv * e1[d]
            z += dv * e2[d]
        }
        return Vec3(x, y, z)
    }

    private fun percentile(vals: FloatArray, pct: Float): Float {
        if (vals.isEmpty()) return 0f
        val copy = vals.copyOf()
        copy.sort()
        val idx = ((pct / 100f) * (copy.size - 1)).toInt().coerceIn(0, copy.size - 1)
        return copy[idx]
    }

    private fun normalizeCoords(coords: Array<Vec3>, clampOuter: Float = 1.22f): Array<Vec3> {
        val n = coords.size
        if (n == 0) return coords
        val radii = FloatArray(n) { vecNorm(coords[it]) }
        val rRef = if (n >= 8) percentile(radii, 96f) else (radii.maxOrNull() ?: 1f)
        if (rRef < 1e-5f) return fibonacciSphere(n, 0.5f)
        val inv = 1f / rRef
        return Array(n) { i ->
            var x = coords[i].x * inv
            var y = coords[i].y * inv
            var z = coords[i].z * inv
            val r = sqrt(x * x + y * y + z * z)
            if (r > clampOuter) {
                val s = clampOuter / r
                x *= s; y *= s; z *= s
            }
            Vec3(x, y, z)
        }
    }

    private fun layoutFromSimMatrix(
        simMat: Array<FloatArray>,
        pcaBasis: PcaBasis,
        k: Int = 10,
        iters: Int = 65,
        distStretch: Float = 0.62f
    ): Pair<Array<Vec3>, Float> {
        val n = simMat.size
        if (n == 0) return emptyArray<Vec3>() to 1f
        if (n <= 2) {
            val maxAbs = pcaBasis.coords.maxOfOrNull { max(abs(it.x), max(abs(it.y), abs(it.z))) } ?: 0f
            val c = if (maxAbs > 1e-5f) Array(n) { i ->
                Vec3(pcaBasis.coords[i].x / maxAbs, pcaBasis.coords[i].y / maxAbs, pcaBasis.coords[i].z / maxAbs)
            } else fibonacciSphere(n, 0.45f)
            return c to 1f
        }

        val initRadii = FloatArray(n) { vecNorm(pcaBasis.coords[it]) }
        val pScale = percentile(initRadii, 95f)
        val fib = fibonacciSphere(n, 0.04f)
        val px = FloatArray(n)
        val py = FloatArray(n)
        val pz = FloatArray(n)
        if (pScale < 1e-5f) {
            val fs = fibonacciSphere(n, 0.78f)
            for (i in 0 until n) { px[i] = fs[i].x; py[i] = fs[i].y; pz[i] = fs[i].z }
        } else {
            val s = 0.85f / pScale
            for (i in 0 until n) {
                px[i] = pcaBasis.coords[i].x * s + fib[i].x
                py[i] = pcaBasis.coords[i].y * s + fib[i].y
                pz[i] = pcaBasis.coords[i].z * s + fib[i].z
            }
        }

        val kEff = min(k, n - 1).coerceAtLeast(1)
        val weights = Array(n) { FloatArray(n) }
        for (i in 0 until n) {
            val order = (0 until n).filter { it != i }.sortedByDescending { simMat[i][it] }.take(kEff)
            for (j in order) {
                val sv = simMat[i][j].coerceIn(0f, 1f)
                val w = 0.25f + sv * sv * 1.45f
                weights[i][j] += w * 0.5f
                weights[j][i] += w * 0.5f
            }
        }

        val repScale = 1.15f / max(10f, n.toFloat())
        val gx = FloatArray(n)
        val gy = FloatArray(n)
        val gz = FloatArray(n)
        val effIters = if (n > 200) min(iters, 45) else iters

        for (step in 0 until effIters) {
            val t = step.toFloat() / max(1, effIters - 1)
            val lr = 0.40f * (1f - 0.80f * t)
            val maxStep = 0.095f * (1f - 0.65f * t)
            gx.fill(0f); gy.fill(0f); gz.fill(0f)

            for (i in 0 until n) {
                val wi = weights[i]
                for (j in (i + 1) until n) {
                    val dx = px[i] - px[j]
                    val dy = py[i] - py[j]
                    val dz = pz[i] - pz[j]
                    val d2 = dx * dx + dy * dy + dz * dz + 1e-4f
                    val d = sqrt(d2)
                    val w = wi[j]
                    val f = if (w > 0f) {
                        val td = 0.14f + distStretch * (1f - simMat[i][j].coerceIn(0f, 1f))
                        -w * (d - td) / d
                    } else {
                        repScale / (d2 + 0.14f)
                    }
                    val fx = f * dx; val fy = f * dy; val fz = f * dz
                    gx[i] += fx; gy[i] += fy; gz[i] += fz
                    gx[j] -= fx; gy[j] -= fy; gz[j] -= fz
                }
            }

            var mx = 0f; var my = 0f; var mz = 0f
            for (i in 0 until n) {
                val r = sqrt(px[i] * px[i] + py[i] * py[i] + pz[i] * pz[i])
                if (r > 1.15f) {
                    val pull = (r - 1.15f) * 0.55f
                    gx[i] -= px[i] * pull; gy[i] -= py[i] * pull; gz[i] -= pz[i] * pull
                }
                val gn = sqrt(gx[i] * gx[i] + gy[i] * gy[i] + gz[i] * gz[i])
                val sc = min(lr, maxStep / max(gn, 1e-6f))
                px[i] += gx[i] * sc; py[i] += gy[i] * sc; pz[i] += gz[i] * sc
                mx += px[i]; my += py[i]; mz += pz[i]
            }
            val invN = 1f / n
            mx *= invN; my *= invN; mz *= invN
            for (i in 0 until n) { px[i] -= mx; py[i] -= my; pz[i] -= mz }
        }

        val normCoords = normalizeCoords(Array(n) { i -> Vec3(px[i], py[i], pz[i]) })
        val fid = pearsonDistanceFidelity(simMat, normCoords)
        return normCoords to fid
    }

    private fun pearsonDistanceFidelity(simMat: Array<FloatArray>, coords: Array<Vec3>, maxN: Int = 90): Float {
        val n = coords.size
        if (n < 4) return 1f
        val idxs = if (n > maxN) IntArray(maxN) { (it * (n - 1)) / (maxN - 1) } else IntArray(n) { it }
        var sumT = 0.0; var sum3 = 0.0; var cnt = 0
        val tdList = ArrayList<Float>()
        val d3List = ArrayList<Float>()
        for (a in idxs.indices) {
            for (b in (a + 1) until idxs.size) {
                val i = idxs[a]; val j = idxs[b]
                val td = (1f - simMat[i][j]).coerceIn(0f, 2f)
                val d3 = vecDist(coords[i], coords[j])
                tdList.add(td); d3List.add(d3)
                sumT += td; sum3 += d3; cnt++
            }
        }
        if (cnt < 3) return 1f
        val meanT = sumT / cnt; val mean3 = sum3 / cnt
        var num = 0.0; var vt = 0.0; var v3 = 0.0
        for (k in 0 until cnt) {
            val dt = tdList[k] - meanT
            val d3 = d3List[k] - mean3
            num += dt * d3; vt += dt * dt; v3 += d3 * d3
        }
        val denom = sqrt(vt * v3)
        return if (denom < 1e-8) 0f else (num / denom).toFloat().coerceIn(-1f, 1f)
    }

    // ── 1. Face Universe (3D Cosmos) ────────────────────────────────────────

    fun buildFaceUniverse(
        snapshot: UniverseSnapshot,
        minPhotos: Int = 2,
        maxPeople: Int = 110,
        layout: String = "umap"
    ): FaceUniverseData {
        val t0 = System.currentTimeMillis()
        val effLayout = if (layout == "pca") "pca" else "umap"
        val byPid = HashMap<Long, MutableList<CachedEmbeddingEntry>>()
        for (e in snapshot.entries) {
            val pid = e.face.personId ?: continue
            byPid.getOrPut(pid) { ArrayList() }.add(e)
        }
        val totalPeopleAll = byPid.size

        val ranked = byPid.entries.mapNotNull { (pid, list) ->
            val pCount = list.asSequence().map { it.media.mediaStoreId }.toHashSet().size
            if (pCount < minPhotos) null else Triple(pid, list, pCount)
        }.sortedWith(
            compareByDescending<Triple<Long, MutableList<CachedEmbeddingEntry>, Int>> {
                snapshot.personsById[it.first]?.isPinned == true
            }.thenByDescending { it.third }
        )

        val chosen = ranked.take(maxPeople.coerceIn(8, 220))
        if (chosen.isEmpty()) {
            return FaceUniverseData(emptyList(), emptyList(), emptyList(), null, null, effLayout, totalPeopleAll, snapshot.faceCount, System.currentTimeMillis() - t0)
        }

        val pids = chosen.map { it.first }
        val pidSet = pids.toHashSet()
        val n = chosen.size
        val dim = snapshot.embDim
        val centroids = ArrayList<FloatArray>(n)
        val cohesions = FloatArray(n)
        val mediaPeople = HashMap<Long, MutableSet<Long>>()

        for (i in 0 until n) {
            val (pid, list, _) = chosen[i]
            val vecs = list.map { it.vector }
            val c = meanCentroid(vecs, dim)
            centroids.add(c)
            var sSum = 0f
            for (v in vecs) sSum += dot(v, c)
            cohesions[i] = sSum / max(1, vecs.size)
            for (e in list) mediaPeople.getOrPut(e.media.mediaStoreId) { HashSet() }.add(pid)
        }

        val pairCounts = HashMap<Pair<Long, Long>, Int>()
        for (mp in mediaPeople.values) {
            if (mp.size < 2 || mp.size > 24) continue
            val sorted = mp.sorted()
            for (a in sorted.indices) {
                for (b in (a + 1) until sorted.size) {
                    val key = sorted[a] to sorted[b]
                    pairCounts[key] = (pairCounts[key] ?: 0) + 1
                }
            }
        }
        val coByPid = HashMap<Long, MutableList<CoOccurRef>>()
        val coEdges = ArrayList<CoOccurEdge>()
        pairCounts.entries.sortedByDescending { it.value }.forEach { (pair, cnt) ->
            if (cnt >= 2) {
                coByPid.getOrPut(pair.first) { ArrayList() }.add(CoOccurRef(pair.second, cnt))
                coByPid.getOrPut(pair.second) { ArrayList() }.add(CoOccurRef(pair.first, cnt))
                if (coEdges.size < 240) coEdges.add(CoOccurEdge(pair.first, pair.second, cnt))
            }
        }

        val simMat = Array(n) { i ->
            FloatArray(n) { j -> if (i == j) -2f else dot(centroids[i], centroids[j]).coerceIn(-1f, 1f) }
        }
        val pcaBasis = computePcaBasis3d(centroids, dim)
        val coords = if (effLayout == "pca") {
            normalizeCoords(pcaBasis.coords)
        } else {
            layoutFromSimMatrix(simMat, pcaBasis, k = 10, iters = 60).first
        }

        var minYr: Int? = null
        var maxYr: Int? = null
        val nodes = ArrayList<FaceIslandSummary>(n)
        for (i in 0 until n) {
            val (pid, list, pCount) = chosen[i]
            val person = snapshot.personsById[pid]
            val cover = list.firstOrNull { it.face.faceId == person?.coverFaceId }
                ?: list.maxBy { it.face.qualityScore }
            val years = list.mapNotNull { safeYear(it.media.dateTakenMs) }.sorted()
            if (years.isNotEmpty()) {
                minYr = if (minYr == null) years.first() else min(minYr!!, years.first())
                maxYr = if (maxYr == null) years.last() else max(maxYr!!, years.last())
            }
            val topNbrs = (0 until n).filter { it != i }
                .sortedByDescending { simMat[i][it] }
                .take(5)
                .map { UniverseNeighbor(pids[it], simMat[i][it]) }
            val avgQ = list.map { it.face.qualityScore }.average().toFloat()
            val vCnt = list.count { it.media.isVideo }
            nodes.add(
                FaceIslandSummary(
                    personId = pid,
                    name = person?.name ?: "Person #$pid",
                    isNamed = !person?.name.isNullOrBlank(),
                    isPinned = person?.isPinned == true,
                    photoCount = pCount,
                    faceCount = list.size,
                    videoFaceCount = vCnt,
                    coverFaceRef = cropRefOf(cover),
                    pos = coords[i],
                    cohesion = cohesions[i],
                    avgQuality = avgQ,
                    firstYear = years.firstOrNull(),
                    lastYear = years.lastOrNull(),
                    medianYear = if (years.isNotEmpty()) years[years.size / 2] else null,
                    topNeighbors = topNbrs,
                    coPeople = (coByPid[pid] ?: emptyList()).sortedByDescending { it.count }.take(4)
                )
            )
        }

        // Background dust stars (additional small clusters projected onto same PCA basis)
        val stars = ArrayList<Vec3>()
        val extraVecs = byPid.entries.filter { it.key !in pidSet }
            .sortedByDescending { it.value.maxOf { e -> e.face.qualityScore } }
            .take(260)
            .map { it.value.maxBy { e -> e.face.qualityScore }.vector }
        if (extraVecs.isNotEmpty()) {
            val rawStars = extraVecs.map { projectOntoBasis(it, pcaBasis.mean, pcaBasis.evecs) }
            val sr = FloatArray(rawStars.size) { vecNorm(rawStars[it]) }
            val sRef = percentile(sr, 95f).coerceAtLeast(1e-4f)
            for (p in rawStars) {
                var sx = (p.x / sRef) * 1.15f
                var sy = (p.y / sRef) * 1.15f
                var sz = (p.z / sRef) * 1.15f
                val r = sqrt(sx * sx + sy * sy + sz * sz)
                if (r < 0.35f) { sx *= 1.8f; sy *= 1.8f; sz *= 1.8f }
                stars.add(Vec3(sx, sy, sz))
            }
        }

        return FaceUniverseData(
            nodes = nodes,
            stars = stars,
            coEdges = coEdges,
            yearMin = minYr,
            yearMax = maxYr,
            layout = effLayout,
            totalPeopleAll = totalPeopleAll,
            totalFacesAll = snapshot.faceCount,
            computeMs = System.currentTimeMillis() - t0
        )
    }

    // ── 2. Face Island (Inside 1 Person + Foreign Lookalikes) ───────────────

    fun buildFaceIsland(
        snapshot: UniverseSnapshot,
        personId: Long,
        maxFaces: Int = 180,
        neighborFaces: Int = 24
    ): FaceIslandData? {
        val t0 = System.currentTimeMillis()
        val person = snapshot.personsById[personId] ?: return null
        val allList = snapshot.entries.filter { it.face.personId == personId }
            .sortedBy { it.media.dateTakenMs }
        if (allList.isEmpty()) {
            return FaceIslandData(
                personId, person.name ?: "Person #$personId", !person.name.isNullOrBlank(),
                null, 0, 0, 0f, 0.35f, emptyList(), emptyList(), null, null,
                System.currentTimeMillis() - t0
            )
        }
        val dim = snapshot.embDim
        val centroid = meanCentroid(allList.map { it.vector }, dim)
        val allSims = FloatArray(allList.size) { dot(allList[it].vector, centroid).coerceIn(-1f, 1f) }
        val cohesion = allSims.average().toFloat()

        // Stratified sample: keep worst outliers, best quality, and all eras
        val picked = if (allList.size <= maxFaces) {
            allList.indices.toList()
        } else {
            val chosen = LinkedHashSet<Int>()
            val nOut = (maxFaces * 0.30).toInt().coerceAtLeast(10)
            val nBest = (maxFaces * 0.25).toInt().coerceAtLeast(10)
            allList.indices.sortedBy { allSims[it] }.take(nOut).forEach { chosen.add(it) }
            allList.indices.sortedByDescending { allList[it].face.qualityScore }.forEach {
                if (chosen.size >= nOut + nBest) return@forEach
                chosen.add(it)
            }
            val step = max(1f, allList.size.toFloat() / max(1, maxFaces - chosen.size))
            var p = 0f
            while (chosen.size < maxFaces && p.toInt() < allList.size) {
                chosen.add(p.toInt()); p += step
            }
            chosen.sorted()
        }

        val pEntries = picked.map { allList[it] }
        val pSims = FloatArray(picked.size) { allSims[picked[it]] }
        val pca = computePcaBasis3d(pEntries.map { it.vector }, dim, iters = 20)
        val fib = fibonacciSphere(pEntries.size, 1f)
        val pCoords = Array(pEntries.size) { i ->
            val d = pca.coords[i]
            val dn = vecNorm(d)
            val dir = if (dn > 1e-5f) Vec3(d.x / dn, d.y / dn, d.z / dn) else fib[i]
            val r = 0.08f + 0.76f * ((1f - pSims[i]) / 0.58f).coerceIn(0f, 1f)
            Vec3(dir.x * r, dir.y * r, dir.z * r)
        }

        // Foreign closest faces across the ENTIRE snapshot
        val perPerson = HashMap<Long, Int>()
        val foreignCands = snapshot.entries.asSequence()
            .filter { it.face.personId != personId }
            .map { it to dot(it.vector, centroid).coerceIn(-1f, 1f) }
            .filter { it.second >= 0.22f }
            .sortedByDescending { it.second }
            .filter { (entry, _) ->
                val opid = entry.face.personId ?: -1L
                val c = perPerson[opid] ?: 0
                if (opid > 0 && c >= 3) false else { perPerson[opid] = c + 1; true }
            }
            .take(neighborFaces)
            .toList()

        val fFib = fibonacciSphere(foreignCands.size, 1f)
        val foreignNodes = foreignCands.mapIndexed { idx, (entry, sim) ->
            val d = projectOntoBasis(entry.vector, centroid, pca.evecs)
            val dn = vecNorm(d)
            val dir = if (dn > 1e-5f) Vec3(d.x / dn, d.y / dn, d.z / dn) else fFib[idx]
            val r = 0.96f + 0.28f * ((0.75f - sim) / 0.55f).coerceIn(0f, 1f)
            val opid = entry.face.personId
            val opName = opid?.let { snapshot.personsById[it]?.name ?: "Person #$it" } ?: "Unassigned"
            FaceClusterMember(
                faceId = entry.face.faceId,
                mediaStoreId = entry.media.mediaStoreId,
                personId = opid,
                personName = opName,
                cropRef = cropRefOf(entry),
                fileName = entry.media.displayName,
                year = safeYear(entry.media.dateTakenMs),
                isVideo = entry.media.isVideo,
                videoTimestampMs = entry.face.videoTimestampMs,
                qualityScore = entry.face.qualityScore,
                isLocked = entry.face.assignmentSource != FaceEntity.SOURCE_AUTO,
                sim = sim,
                pos = Vec3(dir.x * r, dir.y * r, dir.z * r),
                isForeign = true
            )
        }

        val years = pEntries.mapNotNull { safeYear(it.media.dateTakenMs) }
        val facesOut = pEntries.mapIndexed { i, entry ->
            FaceClusterMember(
                faceId = entry.face.faceId,
                mediaStoreId = entry.media.mediaStoreId,
                personId = personId,
                personName = person.name ?: "Person #$personId",
                cropRef = cropRefOf(entry),
                fileName = entry.media.displayName,
                year = safeYear(entry.media.dateTakenMs),
                isVideo = entry.media.isVideo,
                videoTimestampMs = entry.face.videoTimestampMs,
                qualityScore = entry.face.qualityScore,
                isLocked = entry.face.assignmentSource != FaceEntity.SOURCE_AUTO,
                sim = pSims[i],
                pos = pCoords[i],
                isForeign = false
            )
        }
        val cover = allList.firstOrNull { it.face.faceId == person.coverFaceId }
            ?: allList[allSims.indices.maxBy { allSims[it] }]
        val p5 = percentile(allSims, 5f)
        val outThresh = p5.coerceIn(0.20f, 0.45f)

        return FaceIslandData(
            personId = personId,
            name = person.name ?: "Person #$personId",
            isNamed = !person.name.isNullOrBlank(),
            coverFaceRef = cropRefOf(cover),
            totalFaces = allList.size,
            shownFaces = facesOut.size,
            cohesion = cohesion,
            outlierThresh = outThresh,
            faces = facesOut,
            neighbors = foreignNodes,
            yearMin = years.minOrNull(),
            yearMax = years.maxOrNull(),
            computeMs = System.currentTimeMillis() - t0
        )
    }

    // ── 3. Raw PCA & Raw 3 Axes (100% Untouched Coordinates) ────────────────

    fun buildRawFacesSpace(
        snapshot: UniverseSnapshot,
        mode: String = "raw_pca",
        maxFaces: Int = 360,
        dimX: Int = 0,
        dimY: Int = 1,
        dimZ: Int = 2
    ): RawFacesData {
        val t0 = System.currentTimeMillis()
        val effMode = if (mode == "raw_axes") "raw_axes" else "raw_pca"
        val dim = snapshot.embDim
        val dx = dimX.coerceIn(0, dim - 1)
        val dy = dimY.coerceIn(0, dim - 1)
        val dz = dimZ.coerceIn(0, dim - 1)

        val sorted = snapshot.entries.sortedWith(
            compareBy<CachedEmbeddingEntry> {
                val p = it.face.personId?.let { pid -> snapshot.personsById[pid] }
                if (p?.name != null) 0 else 1
            }.thenByDescending { it.face.qualityScore }
        )
        val perP = HashMap<Long, Int>()
        val cap = max(6, maxFaces / 24)
        val chosen = ArrayList<CachedEmbeddingEntry>(min(maxFaces, sorted.size))
        for (e in sorted) {
            val pid = e.face.personId ?: -1L
            val c = perP[pid] ?: 0
            if (pid > 0 && c >= cap) continue
            perP[pid] = c + 1
            chosen.add(e)
            if (chosen.size >= maxFaces) break
        }
        if (chosen.isEmpty()) {
            return RawFacesData(effMode, intArrayOf(dx, dy, dz), dim, listOf(0, 1, 2), FloatArray(3), 1f, snapshot.faceCount, emptyList(), null, null, System.currentTimeMillis() - t0)
        }

        val vecs = chosen.map { it.vector }
        val colVars = FloatArray(dim)
        var totalVar = 0.0
        for (d in 0 until dim) {
            var m = 0.0
            for (v in vecs) m += v[d]
            m /= vecs.size
            var s = 0.0
            for (v in vecs) { val dv = v[d] - m; s += dv * dv }
            val vVal = (s / vecs.size).toFloat()
            colVars[d] = vVal
            totalVar += vVal
        }
        val topVarDims = (0 until dim).sortedByDescending { colVars[it] }.take(8)

        val rawCoords: Array<Vec3>
        val pct: FloatArray
        if (effMode == "raw_axes") {
            rawCoords = Array(vecs.size) { i -> Vec3(vecs[i][dx], vecs[i][dy], vecs[i][dz]) }
            val tv = max(1e-12, totalVar)
            pct = floatArrayOf(
                (colVars[dx] / tv * 100.0).toFloat(),
                (colVars[dy] / tv * 100.0).toFloat(),
                (colVars[dz] / tv * 100.0).toFloat()
            )
        } else {
            val basis = computePcaBasis3d(vecs, dim, iters = 24)
            rawCoords = basis.coords
            pct = basis.explainedPct
        }

        val maxAbs = rawCoords.maxOfOrNull { max(abs(it.x), max(abs(it.y), abs(it.z))) }?.coerceAtLeast(1e-6f) ?: 1f
        val scaled = Array(rawCoords.size) { i ->
            Vec3(rawCoords[i].x / maxAbs, rawCoords[i].y / maxAbs, rawCoords[i].z / maxAbs)
        }

        // Honest Pearson fidelity sample
        val sampleN = min(vecs.size, 70)
        val step = if (vecs.size > sampleN) (vecs.size - 1).toFloat() / (sampleN - 1) else 1f
        val sIdx = IntArray(sampleN) { (it * step).toInt().coerceIn(0, vecs.lastIndex) }
        val sSim = Array(sampleN) { a -> FloatArray(sampleN) { b -> dot(vecs[sIdx[a]], vecs[sIdx[b]]) } }
        val sCoords = Array(sampleN) { a -> scaled[sIdx[a]] }
        val fidelity = pearsonDistanceFidelity(sSim, sCoords, sampleN)

        val years = chosen.mapNotNull { safeYear(it.media.dateTakenMs) }
        val nodes = chosen.mapIndexed { i, e ->
            val pid = e.face.personId
            val pName = pid?.let { snapshot.personsById[it]?.name ?: "Person #$it" } ?: "Unassigned"
            RawFaceNode(
                faceId = e.face.faceId,
                mediaStoreId = e.media.mediaStoreId,
                personId = pid,
                personName = pName,
                cropRef = cropRefOf(e),
                fileName = e.media.displayName,
                year = safeYear(e.media.dateTakenMs),
                isVideo = e.media.isVideo,
                qualityScore = e.face.qualityScore,
                pos = scaled[i],
                rawX = rawCoords[i].x,
                rawY = rawCoords[i].y,
                rawZ = rawCoords[i].z
            )
        }

        return RawFacesData(
            mode = effMode,
            dims = intArrayOf(dx, dy, dz),
            embDim = dim,
            topVarDims = topVarDims,
            explainedPct = pct,
            distanceFidelity = fidelity,
            totalFacesAll = snapshot.faceCount,
            faces = nodes,
            yearMin = years.minOrNull(),
            yearMax = years.maxOrNull(),
            computeMs = System.currentTimeMillis() - t0
        )
    }

    // ── 4. Exact Face Metric Radar (0% Radial Error) ────────────────────────

    fun buildFaceMetricRadar(
        snapshot: UniverseSnapshot,
        targetFaceId: Long,
        limit: Int = 110,
        includeFar: Boolean = false
    ): FaceRadarData? {
        val t0 = System.currentTimeMillis()
        val tEntry = snapshot.entryByFaceId[targetFaceId] ?: return null
        val tVec = tEntry.vector
        val tPid = tEntry.face.personId
        val tName = tPid?.let { snapshot.personsById[it]?.name ?: "Person #$it" } ?: "Unassigned"

        val scored = snapshot.entries.asSequence()
            .filter { it.face.faceId != targetFaceId }
            .map { it to dot(it.vector, tVec).coerceIn(-1f, 1f) }
            .sortedByDescending { it.second }
            .toList()

        val chosen = if (includeFar && scored.size > limit) {
            val nNear = (limit * 0.72).toInt()
            val nFar = limit - nNear
            val near = scored.take(nNear)
            val rest = scored.drop(nNear)
            val far = if (rest.isEmpty()) emptyList() else (0 until min(nFar, rest.size)).map { i ->
                rest[(i * (rest.size - 1)) / max(1, min(nFar, rest.size) - 1)]
            }
            near + far
        } else {
            scored.take(limit)
        }

        val relVecs = chosen.map { (e, _) ->
            FloatArray(snapshot.embDim) { d -> e.vector[d] - tVec[d] }
        }
        val pca = computePcaBasis3d(relVecs, snapshot.embDim, iters = 18)
        val fib = fibonacciSphere(chosen.size, 1f)

        var sameCnt = 0; var diffCnt = 0
        val out = chosen.mapIndexed { i, (e, sim) ->
            val cosD = (1f - sim).coerceIn(0f, 2f)
            val angle = (acos(sim.toDouble().coerceIn(-1.0, 1.0)) * 180.0 / PI).toFloat()
            val chord = sqrt(max(0f, 2f * (1f - sim)))
            val d = pca.coords[i]
            val dn = vecNorm(d)
            val dir = if (dn > 1e-5f) Vec3(d.x / dn, d.y / dn, d.z / dn) else fib[i]
            // EXACT radius = cosine distance (1 - sim) — zero distortion!
            val pos = Vec3(dir.x * cosD, dir.y * cosD, dir.z * cosD)
            val pid = e.face.personId
            val isSame = tPid != null && pid == tPid
            if (isSame) sameCnt++ else diffCnt++
            FaceRadarNode(
                faceId = e.face.faceId,
                mediaStoreId = e.media.mediaStoreId,
                personId = pid,
                personName = pid?.let { snapshot.personsById[it]?.name ?: "Person #$it" } ?: "Unassigned",
                cropRef = cropRefOf(e),
                fileName = e.media.displayName,
                year = safeYear(e.media.dateTakenMs),
                isVideo = e.media.isVideo,
                qualityScore = e.face.qualityScore,
                sim = sim,
                cosineDist = cosD,
                angleDeg = angle,
                chordDist = chord,
                pos = pos,
                isTarget = false,
                samePerson = isSame
            )
        }

        val targetNode = FaceRadarNode(
            faceId = tEntry.face.faceId,
            mediaStoreId = tEntry.media.mediaStoreId,
            personId = tPid,
            personName = tName,
            cropRef = cropRefOf(tEntry),
            fileName = tEntry.media.displayName,
            year = safeYear(tEntry.media.dateTakenMs),
            isVideo = tEntry.media.isVideo,
            qualityScore = tEntry.face.qualityScore,
            sim = 1f,
            cosineDist = 0f,
            angleDeg = 0f,
            chordDist = 0f,
            pos = Vec3(0f, 0f, 0f),
            isTarget = true,
            samePerson = true
        )

        return FaceRadarData(
            target = targetNode,
            faces = out,
            sameCount = sameCnt,
            diffCount = diffCnt,
            searchedFaces = snapshot.faceCount,
            includeFar = includeFar,
            computeMs = System.currentTimeMillis() - t0
        )
    }

    // ── 5. Photo Universe (Exact Multi-Face Set Distance) ───────────────────

    private class PhotoBundle(
        val media: MediaEntity,
        val entries: MutableList<CachedEmbeddingEntry> = ArrayList(),
        val personIds: MutableSet<Long> = HashSet()
    ) {
        var sigVec: FloatArray = FloatArray(0)
        var avgQuality: Float = 0f
        var aspect: Float = 1f
        var year: Int? = null
    }

    private fun buildPhotoBundles(snapshot: UniverseSnapshot): List<PhotoBundle> {
        val map = HashMap<Long, PhotoBundle>()
        for (e in snapshot.entries) {
            val b = map.getOrPut(e.media.mediaStoreId) { PhotoBundle(e.media) }
            b.entries.add(e)
            e.face.personId?.let { b.personIds.add(it) }
        }
        val dim = snapshot.embDim
        return map.values.onEach { b ->
            val sum = FloatArray(dim)
            var qSum = 0f
            for (e in b.entries) {
                val w = 0.55f + 0.45f * e.face.qualityScore
                for (d in 0 until dim) sum[d] += e.vector[d] * w
                qSum += e.face.qualityScore
            }
            b.sigVec = l2NormalizeInPlace(sum)
            b.avgQuality = qSum / max(1, b.entries.size)
            b.aspect = if (b.media.width > 0 && b.media.height > 0) {
                (b.media.width.toFloat() / b.media.height.toFloat()).coerceIn(0.45f, 2.2f)
            } else 1f
            b.year = safeYear(b.media.dateTakenMs)
        }.toList()
    }

    private fun chamferSim(a: PhotoBundle, b: PhotoBundle): Float {
        val ea = a.entries; val eb = b.entries
        if (ea.isEmpty() || eb.isEmpty()) return 0f
        var sumA = 0f
        val maxB = FloatArray(eb.size) { -2f }
        for (i in ea.indices) {
            var bestA = -2f
            val va = ea[i].vector
            for (j in eb.indices) {
                val s = dot(va, eb[j].vector).coerceIn(-1f, 1f)
                if (s > bestA) bestA = s
                if (s > maxB[j]) maxB[j] = s
            }
            sumA += bestA
        }
        var sumB = 0f
        for (m in maxB) sumB += m
        return 0.5f * (sumA / ea.size + sumB / eb.size)
    }

    private fun toPhotoNode(
        b: PhotoBundle,
        pos: Vec3,
        snapshot: UniverseSnapshot,
        sim: Float = 1f,
        isTarget: Boolean = false,
        sharedCount: Int = 0,
        neighbors: List<PhotoUniverseNeighbor> = emptyList()
    ): PhotoUniverseNode {
        val s = sim.coerceIn(-1f, 1f)
        val faces = b.entries.sortedByDescending { it.face.qualityScore }.take(10).map { e ->
            val pid = e.face.personId
            PhotoFaceMeta(
                faceId = e.face.faceId,
                personId = pid,
                personName = pid?.let { snapshot.personsById[it]?.name ?: "Person #$it" } ?: "Unassigned",
                quality = e.face.qualityScore,
                cropRef = cropRefOf(e)
            )
        }
        return PhotoUniverseNode(
            mediaStoreId = b.media.mediaStoreId,
            contentUri = b.media.contentUri,
            fileName = b.media.displayName,
            albumName = b.media.bucketName.ifBlank { "Library" },
            isVideo = b.media.isVideo,
            aspect = b.aspect,
            year = b.year,
            faceCount = b.entries.size,
            avgQuality = b.avgQuality,
            personIds = b.personIds,
            faces = faces,
            pos = pos,
            sim = s,
            cosineDist = 1f - s,
            angleDeg = (acos(s.toDouble()) * 180.0 / PI).toFloat(),
            chordDist = sqrt(max(0f, 2f * (1f - s))),
            sharedPeopleCount = sharedCount,
            isTarget = isTarget,
            topNeighbors = neighbors
        )
    }

    fun buildPhotoCosmos(
        snapshot: UniverseSnapshot,
        maxPhotos: Int = 110,
        groupFilter: String = "all",
        layout: String = "umap"
    ): PhotoCosmosData {
        val t0 = System.currentTimeMillis()
        val effLayout = if (layout == "pca") "pca" else "umap"
        val allBundles = buildPhotoBundles(snapshot)
        val albums = allBundles.groupingBy { it.media.bucketName.ifBlank { "Library" } }
            .eachCount().entries.sortedByDescending { it.value }.map { it.key }.take(40)
        val allYears = allBundles.mapNotNull { it.year }

        val filtered = allBundles.filter { b ->
            when (groupFilter) {
                "solo" -> b.entries.size == 1
                "duo" -> b.entries.size == 2
                "group" -> b.entries.size >= 3
                "video" -> b.media.isVideo
                else -> true
            }
        }
        if (filtered.isEmpty()) {
            return PhotoCosmosData(emptyList(), emptyList(), albums, allYears.minOrNull(), allYears.maxOrNull(), allBundles.size, 0, snapshot.faceCount, effLayout, 1f, System.currentTimeMillis() - t0)
        }

        // Stratified sample across (album, year) buckets
        val sampled = if (filtered.size <= maxPhotos) filtered else {
            val buckets = filtered.groupBy { (it.media.bucketName to it.year) }
                .values.map { list -> list.sortedByDescending { it.avgQuality } }
                .sortedByDescending { it.size }
            val out = ArrayList<PhotoBundle>(maxPhotos)
            var r = 0
            while (out.size < maxPhotos) {
                var added = false
                for (b in buckets) {
                    if (r < b.size) {
                        out.add(b[r]); added = true
                        if (out.size >= maxPhotos) break
                    }
                }
                if (!added) break
                r++
            }
            out
        }

        val n = sampled.size
        val simMat = Array(n) { FloatArray(n) }
        for (i in 0 until n) {
            simMat[i][i] = 1f
            for (j in (i + 1) until n) {
                val s = chamferSim(sampled[i], sampled[j])
                simMat[i][j] = s; simMat[j][i] = s
            }
        }

        val sigVecs = sampled.map { it.sigVec }
        val pcaBasis = computePcaBasis3d(sigVecs, snapshot.embDim, iters = 22)
        val (coords, fidelity) = if (effLayout == "pca") {
            val nc = normalizeCoords(pcaBasis.coords)
            nc to pearsonDistanceFidelity(simMat, nc)
        } else {
            layoutFromSimMatrix(simMat, pcaBasis, k = 10, iters = 55, distStretch = 1.25f)
        }

        val nodes = sampled.mapIndexed { i, b ->
            val nbrs = (0 until n).filter { it != i }
                .sortedByDescending { simMat[i][it] }
                .take(5)
                .map { j ->
                    val s = simMat[i][j].coerceIn(-1f, 1f)
                    PhotoUniverseNeighbor(
                        mediaStoreId = sampled[j].media.mediaStoreId,
                        sim = s,
                        cosineDist = 1f - s,
                        angleDeg = (acos(s.toDouble()) * 180.0 / PI).toFloat(),
                        chordDist = sqrt(max(0f, 2f * (1f - s))),
                        sharedPeopleCount = b.personIds.intersect(sampled[j].personIds).size
                    )
                }
            toPhotoNode(b, coords[i], snapshot, neighbors = nbrs)
        }

        val sampledSet = sampled.map { it.media.mediaStoreId }.toHashSet()
        val extra = filtered.filter { it.media.mediaStoreId !in sampledSet }.take(240)
        val stars = if (extra.isEmpty()) emptyList() else {
            val raw = extra.map { projectOntoBasis(it.sigVec, pcaBasis.mean, pcaBasis.evecs) }
            val ref = percentile(FloatArray(raw.size) { vecNorm(raw[it]) }, 95f).coerceAtLeast(1e-4f)
            raw.map { Vec3((it.x / ref) * 1.15f, (it.y / ref) * 1.15f, (it.z / ref) * 1.15f) }
        }

        return PhotoCosmosData(
            nodes = nodes,
            stars = stars,
            albums = albums,
            yearMin = allYears.minOrNull(),
            yearMax = allYears.maxOrNull(),
            totalIndexedPhotos = allBundles.size,
            matchingPhotos = filtered.size,
            totalFaces = snapshot.faceCount,
            layout = effLayout,
            distanceFidelity = fidelity,
            computeMs = System.currentTimeMillis() - t0
        )
    }

    fun buildPhotoMetricRadar(
        snapshot: UniverseSnapshot,
        targetMediaId: Long,
        limit: Int = 80
    ): PhotoRadarData? {
        val t0 = System.currentTimeMillis()
        val bundles = buildPhotoBundles(snapshot)
        val target = bundles.firstOrNull { it.media.mediaStoreId == targetMediaId } ?: return null

        val cands = bundles.asSequence()
            .filter { it.media.mediaStoreId != targetMediaId }
            .map { it to dot(it.sigVec, target.sigVec) }
            .sortedByDescending { it.second }
            .take(max(limit * 4, 160))
            .map { (b, _) -> b to chamferSim(target, b) }
            .sortedByDescending { it.second }
            .take(limit)
            .toList()

        val relVecs = cands.map { (b, _) -> FloatArray(snapshot.embDim) { d -> b.sigVec[d] - target.sigVec[d] } }
        val pca = computePcaBasis3d(relVecs, snapshot.embDim, iters = 18)
        val fib = fibonacciSphere(cands.size, 1f)

        val nodes = cands.mapIndexed { i, (b, sim) ->
            val cosD = (1f - sim).coerceIn(0f, 1.5f)
            val d = pca.coords[i]
            val dn = vecNorm(d)
            val dir = if (dn > 1e-5f) Vec3(d.x / dn, d.y / dn, d.z / dn) else fib[i]
            val pos = Vec3(dir.x * cosD, dir.y * cosD, dir.z * cosD) // EXACT radius = cosineDist!
            toPhotoNode(b, pos, snapshot, sim = sim, sharedCount = target.personIds.intersect(b.personIds).size)
        }

        val targetNode = toPhotoNode(
            target, Vec3(0f, 0f, 0f), snapshot, sim = 1f, isTarget = true,
            sharedCount = target.personIds.size,
            neighbors = nodes.take(6).map { PhotoUniverseNeighbor(it.mediaStoreId, it.sim, it.cosineDist, it.angleDeg, it.chordDist, it.sharedPeopleCount) }
        )

        return PhotoRadarData(
            target = targetNode,
            nodes = nodes,
            searchedPhotos = bundles.size,
            totalFaces = snapshot.faceCount,
            computeMs = System.currentTimeMillis() - t0
        )
    }

    fun compareTwoPhotos(
        snapshot: UniverseSnapshot,
        mediaA: Long,
        mediaB: Long
    ): PhotoCompareResult? {
        val bundles = buildPhotoBundles(snapshot)
        val pa = bundles.firstOrNull { it.media.mediaStoreId == mediaA } ?: return null
        val pb = bundles.firstOrNull { it.media.mediaStoreId == mediaB } ?: return null
        val sim = chamferSim(pa, pb)
        val matches = pa.entries.map { ea ->
            val best = pb.entries.maxBy { eb -> dot(ea.vector, eb.vector) }
            val s = dot(ea.vector, best.vector).coerceIn(-1f, 1f)
            val pA = ea.face.personId?.let { snapshot.personsById[it]?.name ?: "Person #$it" } ?: "Unassigned"
            val pB = best.face.personId?.let { snapshot.personsById[it]?.name ?: "Person #$it" } ?: "Unassigned"
            FacePairMatch(cropRefOf(ea), cropRefOf(best), pA, pB, s, (acos(s.toDouble()) * 180.0 / PI).toFloat())
        }.sortedByDescending { it.sim }.take(8)

        return PhotoCompareResult(
            mediaA = mediaA,
            mediaB = mediaB,
            fileA = pa.media.displayName,
            fileB = pb.media.displayName,
            faceCountA = pa.entries.size,
            faceCountB = pb.entries.size,
            sim = sim,
            cosineDist = 1f - sim,
            angleDeg = (acos(sim.toDouble().coerceIn(-1.0, 1.0)) * 180.0 / PI).toFloat(),
            chordDist = sqrt(max(0f, 2f * (1f - sim))),
            sharedPeopleCount = pa.personIds.intersect(pb.personIds).size,
            matchedPairs = matches
        )
    }
}
