package com.djgallery.app.ai

import com.djgallery.app.data.local.EmbeddingCodec
import com.djgallery.app.data.local.FaceDao
import com.djgallery.app.data.local.FaceEntity
import com.djgallery.app.data.local.MediaDao
import com.djgallery.app.data.local.NegativeConstraintEntity
import com.djgallery.app.data.local.PersonDao
import com.djgallery.app.data.local.PersonEntity
import com.djgallery.app.data.prefs.StrictnessLevel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Per-model calibrated thresholds (w600k_mbf v3 vs AdaFace IR-101 v2 have different cosine spreads).
 */
data class ModelClusterThresholds(
    val assignThreshold: Float,
    val mergeThreshold: Float,
    val snnMinSim: Float,
    val samePhotoAllowSim: Float,
    val marginMin: Float,
    val eventBurstBonus: Float
) {
    companion object {
        fun forModel(modelVersion: Int, strictness: StrictnessLevel): ModelClusterThresholds {
            return if (modelVersion == 3) { // Fast (w600k_mbf, RGB) — calibrated on 584-photo labeled eval
                when (strictness) {
                    StrictnessLevel.STRICT -> ModelClusterThresholds(0.42f, 0.48f, 0.28f, 0.60f, 0.03f, 0.03f)
                    StrictnessLevel.BALANCED -> ModelClusterThresholds(0.36f, 0.42f, 0.28f, 0.60f, 0.03f, 0.03f)
                    StrictnessLevel.LOOSE -> ModelClusterThresholds(0.30f, 0.36f, 0.28f, 0.60f, 0.03f, 0.03f)
                }
            } else { // Extreme (AdaFace IR-101, BGR, v2) — calibrated on 390 real solo faces
                when (strictness) {
                    StrictnessLevel.STRICT -> ModelClusterThresholds(0.38f, 0.44f, 0.26f, 0.60f, 0.03f, 0.03f)
                    StrictnessLevel.BALANCED -> ModelClusterThresholds(0.32f, 0.38f, 0.26f, 0.60f, 0.03f, 0.03f)
                    StrictnessLevel.LOOSE -> ModelClusterThresholds(0.28f, 0.34f, 0.26f, 0.60f, 0.03f, 0.03f)
                }
            }
        }
    }
}

/**
 * SOTA offline multi-anchor + SNN graph clustering core:
 * - Up to 12 diverse representative anchors per person (6 reserved for user-confirmed/manual tags,
 *   plus photo-preferring farthest-point pose/lighting/age coverage across quality-gated detections).
 * - Quality-weighted L2-normalized spherical mean prototype (vMF centroid).
 * - Smart Same-Photo Constraint: prevents siblings/friends in the same photo from merging while
 *   still allowing edited collages / mirror selfies (very high cosine similarity).
 * - Top-K Shared Nearest Neighbors (SNN Jaccard) re-ranking + Chinese Whispers community detection.
 * - Margin/ambiguity gate (top1 - top2) + ±2 min event-burst soft temporal prior.
 * - Average-linkage cluster merging to eliminate single-anchor snowballing.
 */
object MultiAnchorClusteringCore {
    const val MAX_ANCHORS_PER_PERSON = 12
    const val MAX_LOCKED_ANCHORS = 6
    private const val DIVERSITY_MAX_SIM = 0.88f
    private const val MIN_ANCHOR_QUALITY = 0.28f
    const val SIMILAR_WRONG_FACE_THRESHOLD = 0.44f
    const val CORE_PHOTO_MIN_QUALITY = 0.42f
    const val CORE_VIDEO_MIN_QUALITY = 0.50f
    const val CORE_MIN_DET_SCORE = 0.58f
    const val CORE_MAX_BBOX_AR = 1.20f
    const val WEAK_ATTACH_THRESHOLD_BONUS = 0.08f
    const val EVENT_BURST_WINDOW_MS = 120_000L
    const val SNN_TOP_K = 20
    const val SNN_COS_WEIGHT = 0.72f
    const val SNN_JACCARD_WEIGHT = 0.28f

    data class ClusterAnchor(
        val embedding: FloatArray,
        val isLocked: Boolean,
        val qualityScore: Float
    )

    data class ClusterFace(
        val faceId: Long,
        val embedding: FloatArray,
        val qualityScore: Float,
        val personId: Long?,
        val isLockedAssignment: Boolean,
        val isIgnored: Boolean,
        val mediaStoreId: Long = 0L,
        val isVideo: Boolean = false,
        val dateTakenMs: Long = 0L,
        val detScore: Float = 1f,
        val bboxAspectRatio: Float = 0.75f
    )

    fun isCoreEligible(cf: ClusterFace): Boolean {
        return cf.detScore >= CORE_MIN_DET_SCORE && cf.bboxAspectRatio <= CORE_MAX_BBOX_AR
    }

    data class ClusterPerson(
        val personId: Long,
        val isNamed: Boolean,
        val anchors: List<ClusterAnchor>,
        val centroid: FloatArray? = null,
        val photoMediaEmbs: Map<Long, List<FloatArray>> = emptyMap(),
        val mediaTimes: List<Long> = emptyList()
    )

    data class SimilarFaceCandidate(
        val faceId: Long,
        val mediaStoreId: Long,
        val similarity: Float,
        val leftNorm: Float,
        val topNorm: Float,
        val rightNorm: Float,
        val bottomNorm: Float
    )

    fun computeWeightedCentroid(faces: List<ClusterFace>): FloatArray? {
        val active = faces.filter { !it.isIgnored }
        if (active.isEmpty()) return null
        val dim = active.first().embedding.size
        val acc = FloatArray(dim)
        for (f in active) {
            var w = max(0.15f, f.qualityScore)
            if (f.isLockedAssignment) w *= 1.5f
            val e = f.embedding
            for (i in 0 until min(dim, e.size)) {
                acc[i] += e[i] * w
            }
        }
        return EdgeFaceEmbedder.l2Normalize(acc)
    }

    fun selectDiverseAnchors(faces: List<ClusterFace>): List<ClusterAnchor> {
        val active = faces.filter { !it.isIgnored }
        if (active.isEmpty()) return emptyList()

        val selected = ArrayList<ClusterAnchor>(MAX_ANCHORS_PER_PERSON)
        val usedIds = HashSet<Long>()

        // Tier 1: Always preserve diverse user-confirmed / manually tagged anchors first
        val lockedPool = active
            .filter { it.isLockedAssignment }
            .sortedByDescending { it.qualityScore }

        for (c in lockedPool) {
            if (selected.size >= MAX_LOCKED_ANCHORS) break
            val tooClose = selected.any {
                EdgeFaceEmbedder.cosineSimilarity(it.embedding, c.embedding) > 0.94f
            }
            if (!tooClose) {
                selected.add(ClusterAnchor(c.embedding, isLocked = true, qualityScore = c.qualityScore))
                usedIds.add(c.faceId)
            }
        }

        // Tier 2: Farthest-point diversity sampling (preferring still photos over video frames)
        val remainingPool = active
            .filter { it.faceId !in usedIds && (it.isLockedAssignment || it.qualityScore >= MIN_ANCHOR_QUALITY) }
            .sortedWith(compareByDescending<ClusterFace> { if (it.isVideo) 0 else 1 }.thenByDescending { it.qualityScore })
            .toMutableList()

        if (selected.isEmpty() && remainingPool.isNotEmpty()) {
            val best = remainingPool.removeAt(0)
            selected.add(ClusterAnchor(best.embedding, best.isLockedAssignment, best.qualityScore))
            usedIds.add(best.faceId)
        }

        while (selected.size < MAX_ANCHORS_PER_PERSON && remainingPool.isNotEmpty()) {
            var bestIdx = -1
            var bestScore = Float.NEGATIVE_INFINITY
            for (i in remainingPool.indices) {
                val cand = remainingPool[i]
                var maxSimToSelected = -1f
                for (a in selected) {
                    val sim = EdgeFaceEmbedder.cosineSimilarity(a.embedding, cand.embedding)
                    if (sim > maxSimToSelected) maxSimToSelected = sim
                }
                if (maxSimToSelected > DIVERSITY_MAX_SIM && !cand.isLockedAssignment) continue
                val photoBonus = if (!cand.isVideo) 0.05f else 0f
                val diversityGain = (1f - maxSimToSelected) * 0.72f + cand.qualityScore * 0.28f + photoBonus
                if (diversityGain > bestScore) {
                    bestScore = diversityGain
                    bestIdx = i
                }
            }
            if (bestIdx < 0) break
            val chosen = remainingPool.removeAt(bestIdx)
            selected.add(ClusterAnchor(chosen.embedding, chosen.isLockedAssignment, chosen.qualityScore))
            usedIds.add(chosen.faceId)
        }

        if (selected.isEmpty()) {
            return active.sortedByDescending { it.qualityScore }
                .take(3)
                .map { ClusterAnchor(it.embedding, it.isLockedAssignment, it.qualityScore) }
        }
        return selected
    }

    fun buildClusterPerson(personId: Long, isNamed: Boolean, faces: List<ClusterFace>): ClusterPerson {
        val photoMap = HashMap<Long, MutableList<FloatArray>>()
        val times = ArrayList<Long>()
        for (f in faces) {
            if (f.isIgnored) continue
            if (f.dateTakenMs > 0L) times.add(f.dateTakenMs)
            if (!f.isVideo && f.mediaStoreId > 0L) {
                photoMap.getOrPut(f.mediaStoreId) { mutableListOf() }.add(f.embedding)
            }
        }
        return ClusterPerson(
            personId = personId,
            isNamed = isNamed,
            anchors = selectDiverseAnchors(faces),
            centroid = computeWeightedCentroid(faces),
            photoMediaEmbs = photoMap,
            mediaTimes = times.takeLast(40)
        )
    }

    fun samePhotoViolated(
        embedding: FloatArray,
        mediaStoreId: Long,
        isVideo: Boolean,
        person: ClusterPerson,
        samePhotoAllowSim: Float
    ): Boolean {
        if (isVideo || mediaStoreId <= 0L) return false
        val others = person.photoMediaEmbs[mediaStoreId] ?: return false
        return others.any { EdgeFaceEmbedder.cosineSimilarity(embedding, it) < samePhotoAllowSim }
    }

    fun clustersViolateSamePhoto(
        facesA: List<ClusterFace>,
        facesB: List<ClusterFace>,
        samePhotoAllowSim: Float
    ): Boolean {
        val photosA = HashMap<Long, MutableList<FloatArray>>()
        for (f in facesA) {
            if (!f.isVideo && f.mediaStoreId > 0L) {
                photosA.getOrPut(f.mediaStoreId) { mutableListOf() }.add(f.embedding)
            }
        }
        if (photosA.isEmpty()) return false
        for (fb in facesB) {
            if (fb.isVideo || fb.mediaStoreId <= 0L) continue
            val embsA = photosA[fb.mediaStoreId] ?: continue
            if (embsA.any { EdgeFaceEmbedder.cosineSimilarity(it, fb.embedding) < samePhotoAllowSim }) {
                return true
            }
        }
        return false
    }

    fun findBestMatchingPerson(
        embedding: FloatArray,
        persons: List<ClusterPerson>,
        blockedPersonIds: Set<Long>,
        threshold: Float,
        candMediaStoreId: Long = 0L,
        candIsVideo: Boolean = false,
        candDateTakenMs: Long = 0L,
        samePhotoAllowSim: Float = 0.72f,
        marginMin: Float = 0f,
        eventBurstBonus: Float = 0f
    ): Long? {
        var bestPersonId: Long? = null
        var bestScore = -1f
        var secondScore = -1f
        var bestUsedLocked = false

        for (person in persons) {
            if (person.personId in blockedPersonIds) continue
            if (person.anchors.isEmpty()) continue
            if (samePhotoViolated(embedding, candMediaStoreId, candIsVideo, person, samePhotoAllowSim)) continue

            var s1 = -1f
            var s2 = -1f
            var s3 = -1f
            var bestLockedSim = -1f

            for (anchor in person.anchors) {
                val sim = EdgeFaceEmbedder.cosineSimilarity(embedding, anchor.embedding)
                if (anchor.isLocked && sim > bestLockedSim) {
                    bestLockedSim = sim
                }
                when {
                    sim > s1 -> {
                        s3 = s2
                        s2 = s1
                        s1 = sim
                    }
                    sim > s2 -> {
                        s3 = s2
                        s2 = sim
                    }
                    sim > s3 -> s3 = sim
                }
            }

            val c2 = s2.coerceAtLeast(0f)
            val c3 = s3.coerceAtLeast(0f)
            val consensus = when {
                person.anchors.size >= 3 -> s1 * 0.70f + c2 * 0.20f + c3 * 0.10f
                person.anchors.size == 2 -> s1 * 0.80f + c2 * 0.20f
                else -> s1
            }

            val usedLocked = bestLockedSim >= threshold
            var effectiveScore = if (usedLocked) maxOf(consensus, bestLockedSim) else consensus
            if (eventBurstBonus > 0f && candDateTakenMs > 0L && person.mediaTimes.isNotEmpty()) {
                if (person.mediaTimes.any { abs(candDateTakenMs - it) <= EVENT_BURST_WINDOW_MS }) {
                    effectiveScore += eventBurstBonus
                }
            }

            if (effectiveScore > bestScore) {
                secondScore = bestScore
                bestScore = effectiveScore
                bestPersonId = person.personId
                bestUsedLocked = usedLocked
            } else if (effectiveScore > secondScore) {
                secondScore = effectiveScore
            }
        }

        if (bestPersonId == null || bestScore < threshold) return null
        if (marginMin > 0f && !bestUsedLocked && bestScore < threshold + 0.08f) {
            if (secondScore >= threshold - 0.04f && (bestScore - secondScore) < marginMin) {
                return null
            }
        }
        return bestPersonId
    }

    /**
     * Order-independent SNN (Shared Nearest Neighbors Jaccard) + Chinese Whispers graph clustering.
     */
    fun runSnnChineseWhispers(
        faces: List<ClusterFace>,
        seedLabels: LongArray,
        pinnedMask: BooleanArray,
        blockedByFace: Map<Long, Set<Long>>,
        snnMinSim: Float,
        mergeEdgeThresh: Float,
        samePhotoAllowSim: Float,
        eventBurstBonus: Float,
        topK: Int = SNN_TOP_K,
        iterations: Int = 10
    ): LongArray {
        val n = faces.size
        if (n <= 1) return seedLabels.copyOf()

        val k = min(topK, n - 1)
        val dim = faces[0].embedding.size
        // Pack all embeddings into one contiguous FloatArray for cache-friendly dot products at 12k+ scale
        val flat = FloatArray(n * dim)
        for (i in 0 until n) {
            System.arraycopy(faces[i].embedding, 0, flat, i * dim, min(dim, faces[i].embedding.size))
        }
        val nbrIndices = Array(n) { IntArray(0) }
        val nbrSets = Array<HashSet<Int>>(n) { HashSet() }
        val nbrSims = Array(n) { FloatArray(0) }

        for (i in 0 until n) {
            val baseI = i * dim
            // Collect candidates above snnMinSim (bounded to topK)
            val cands = ArrayList<Pair<Int, Float>>(32)
            for (j in 0 until n) {
                if (i == j) continue
                val baseJ = j * dim
                var dot = 0f
                var d = 0
                while (d < dim) {
                    dot += flat[baseI + d] * flat[baseJ + d]
                    d++
                }
                if (dot >= snnMinSim) {
                    cands.add(j to dot)
                }
            }
            cands.sortByDescending { it.second }
            val m = min(k, cands.size)
            val idxArr = IntArray(m)
            val simArr = FloatArray(m)
            val setI = HashSet<Int>(m * 2)
            for (t in 0 until m) {
                idxArr[t] = cands[t].first
                simArr[t] = cands[t].second
                setI.add(cands[t].first)
            }
            nbrIndices[i] = idxArr
            nbrSims[i] = simArr
            nbrSets[i] = setI
        }

        val adj = Array(n) { ArrayList<Pair<Int, Float>>() }
        for (i in 0 until n) {
            val fi = faces[i]
            val setI = nbrSets[i]
            val idxs = nbrIndices[i]
            val sims = nbrSims[i]
            for (t in idxs.indices) {
                val j = idxs[t]
                val cs = sims[t]
                val fj = faces[j]
                if (!fi.isVideo && !fj.isVideo && fi.mediaStoreId > 0L && fi.mediaStoreId == fj.mediaStoreId) {
                    if (cs < samePhotoAllowSim) continue
                }
                if (pinnedMask[j] && seedLabels[j] in blockedByFace[fi.faceId].orEmpty()) continue
                if (pinnedMask[i] && seedLabels[i] in blockedByFace[fj.faceId].orEmpty()) continue

                val setJ = nbrSets[j]
                var inter = 0
                for (x in setI) if (x in setJ) inter++
                val union = setI.size + setJ.size - inter
                val jaccard = if (union > 0) inter.toFloat() / union.toFloat() else 0f
                val burst = if (fi.mediaStoreId != fj.mediaStoreId && fi.dateTakenMs > 0L && fj.dateTakenMs > 0L &&
                    abs(fi.dateTakenMs - fj.dateTakenMs) <= EVENT_BURST_WINDOW_MS
                ) eventBurstBonus else 0f
                val affinity = SNN_COS_WEIGHT * cs + SNN_JACCARD_WEIGHT * jaccard + burst
                if (cs >= mergeEdgeThresh || affinity >= mergeEdgeThresh - 0.04f) {
                    adj[i].add(j to affinity)
                }
            }
        }

        // Index ALL still-photo faces by mediaStoreId so same-photo conflict catches low-sim (< snnMinSim) pairs
        val stillPhotoMembers = HashMap<Long, MutableList<Int>>()
        for (i in 0 until n) {
            val f = faces[i]
            if (!f.isVideo && f.mediaStoreId > 0L) {
                stillPhotoMembers.getOrPut(f.mediaStoreId) { mutableListOf() }.add(i)
            }
        }

        val labels = seedLabels.copyOf()
        val order = (0 until n).sortedByDescending { faces[it].qualityScore }
        for (iter in 0 until iterations) {
            var changed = 0
            for (i in order) {
                if (pinnedMask[i] || adj[i].isEmpty()) continue
                val fi = faces[i]
                val blockedI = blockedByFace[fi.faceId].orEmpty()
                val weights = HashMap<Long, Float>()
                for ((j, w) in adj[i]) {
                    val lb = labels[j]
                    if (lb in blockedI) continue
                    weights[lb] = (weights[lb] ?: 0f) + w
                }
                if (weights.isEmpty()) continue
                val samePeers = if (!fi.isVideo && fi.mediaStoreId > 0L) stillPhotoMembers[fi.mediaStoreId].orEmpty() else emptyList()
                for ((bestLb, _) in weights.entries.sortedByDescending { it.value }) {
                    if (bestLb == labels[i]) break
                    var conflict = false
                    for (j in samePeers) {
                        if (j == i || labels[j] != bestLb) continue
                        if (EdgeFaceEmbedder.cosineSimilarity(fi.embedding, faces[j].embedding) < samePhotoAllowSim) {
                            conflict = true
                            break
                        }
                    }
                    if (!conflict) {
                        labels[i] = bestLb
                        changed++
                        break
                    }
                }
            }
            if (changed == 0) break
        }
        return labels
    }

    fun findSimilarFaces(
        rejectedEmbeddings: List<FloatArray>,
        remainingFaces: List<ClusterFace>,
        threshold: Float = SIMILAR_WRONG_FACE_THRESHOLD
    ): List<Pair<ClusterFace, Float>> {
        if (rejectedEmbeddings.isEmpty() || remainingFaces.isEmpty()) return emptyList()
        return remainingFaces.mapNotNull { cand ->
            if (cand.isLockedAssignment || cand.isIgnored) {
                null
            } else {
                var maxSim = -1f
                for (rej in rejectedEmbeddings) {
                    val sim = EdgeFaceEmbedder.cosineSimilarity(rej, cand.embedding)
                    if (sim > maxSim) maxSim = sim
                }
                if (maxSim >= threshold) cand to maxSim else null
            }
        }.sortedByDescending { it.second }.take(12)
    }
}

data class MergeResult(
    val mergedCount: Int,
    val autoPulledCount: Int
)

data class FacePreviousState(
    val faceId: Long,
    val previousPersonId: Long?,
    val previousSource: Int
)

data class RejectionUndoSnapshot(
    val rejectedPersonId: Long,
    val previousStates: List<FacePreviousState>
)

data class RejectionResult(
    val undoSnapshot: RejectionUndoSnapshot,
    val similarWrongFaces: List<MultiAnchorClusteringCore.SimilarFaceCandidate>
)

data class SamePhotoDuplicateItem(
    val mediaStoreId: Long,
    val contentUri: String,
    val displayName: String,
    val personId: Long,
    val personName: String,
    val faceIds: List<Long>,
    val minSimilarity: Float,
    val likelyCollage: Boolean
)

data class MergeUndoSnapshot(
    val persons: List<PersonEntity>,
    val faceAssignments: List<Triple<Long, Long, Int>>,
    val blockedPairs: List<Pair<Long, Long>>
)

data class DuplicateClusterPair(
    val personA: Long,
    val nameA: String,
    val photoCountA: Int,
    val coverUriA: String?,
    val coverCropA: FloatArray?,
    val personB: Long,
    val nameB: String,
    val photoCountB: Int,
    val coverUriB: String?,
    val coverCropB: FloatArray?,
    val similarity: Float,
    val clashCount: Int,
    val collageLikely: Boolean,
    val worstClashSim: Float?
)

data class SmartPairSuggestion(
    val personA: Long,
    val nameA: String,
    val countA: Int,
    val coverUriA: String?,
    val personB: Long,
    val nameB: String,
    val countB: Int,
    val coverUriB: String?,
    val similarity: Float
)

class FaceClusteringManager(
    private val faceDao: FaceDao,
    private val personDao: PersonDao,
    private val mediaDao: MediaDao? = null
) {
    private val mutex = Mutex()

    private class IncrementalClusterCache(
        val modelVersion: Int,
        val mediaMeta: MutableMap<Long, MediaClusterMeta>,
        val personNamedMap: MutableMap<Long, Boolean>,
        val blockedByFace: MutableMap<Long, Set<Long>>,
        val facesByPerson: MutableMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>,
        val clusterPersons: MutableList<MultiAnchorClusteringCore.ClusterPerson>,
        val cpIndex: MutableMap<Long, Int>
    )

    private var incCache: IncrementalClusterCache? = null
    @Volatile
    private var lastMergeSnapshot: MergeUndoSnapshot? = null

    fun hasMergeUndo(): Boolean = lastMergeSnapshot != null

    fun clearIncrementalCache() {
        incCache = null
    }

    private data class MediaClusterMeta(
        val isVideo: Boolean,
        val dateTakenMs: Long,
        val width: Int,
        val height: Int
    )

    private suspend fun loadMediaMeta(): Map<Long, MediaClusterMeta> {
        val dao = mediaDao ?: return emptyMap()
        return dao.getAllSnapshot().associate {
            it.mediaStoreId to MediaClusterMeta(it.isVideo, it.dateTakenMs, it.width, it.height)
        }
    }

    private fun toClusterFace(
        f: FaceEntity,
        modelVersion: Int,
        mediaMeta: Map<Long, MediaClusterMeta>
    ): MultiAnchorClusteringCore.ClusterFace? {
        if (f.modelVersion != modelVersion) return null
        val emb = f.embedding?.let { EmbeddingCodec.decode(it) } ?: return null
        val meta = mediaMeta[f.mediaStoreId]
        val bboxAr = if (meta != null && meta.width > 0 && meta.height > 0) {
            val bw = max(1e-6f, (f.rightNorm - f.leftNorm) * meta.width.toFloat())
            val bh = max(1e-6f, (f.bottomNorm - f.topNorm) * meta.height.toFloat())
            bw / bh
        } else {
            0.75f
        }
        return MultiAnchorClusteringCore.ClusterFace(
            faceId = f.faceId,
            embedding = emb,
            qualityScore = f.qualityScore,
            personId = f.personId,
            isLockedAssignment = f.assignmentSource != FaceEntity.SOURCE_AUTO,
            isIgnored = f.isIgnored,
            mediaStoreId = f.mediaStoreId,
            isVideo = meta?.isVideo ?: (f.videoTimestampMs != null),
            dateTakenMs = meta?.dateTakenMs ?: 0L,
            detScore = f.detScore,
            bboxAspectRatio = bboxAr
        )
    }

    suspend fun assignNewFacesIncremental(
        newFaceIds: List<Long>,
        strictness: StrictnessLevel,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ) = mutex.withLock {
        withContext(Dispatchers.Default) {
            if (newFaceIds.isEmpty()) return@withContext
            val cfg = ModelClusterThresholds.forModel(modelVersion, strictness)
            val cache = incCache?.takeIf { it.modelVersion == modelVersion } ?: run {
                val meta = loadMediaMeta().toMutableMap()
                val allFaces = faceDao.getAllActiveFaces()
                val constraints = faceDao.getAllNegativeConstraints()
                    .groupBy({ it.faceId }, { it.blockedPersonId })
                    .mapValues { it.value.toSet() }
                    .toMutableMap()
                val allPersons = personDao.getAllPersons()
                val named = allPersons.associate { it.personId to (it.name != null) }.toMutableMap()
                val byPerson = HashMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>()
                for (f in allFaces) {
                    val cf = toClusterFace(f, modelVersion, meta) ?: continue
                    val pid = cf.personId ?: continue
                    byPerson.getOrPut(pid) { mutableListOf() }.add(cf)
                }
                val cps = allPersons.map { p ->
                    MultiAnchorClusteringCore.buildClusterPerson(
                        p.personId,
                        named[p.personId] == true,
                        byPerson[p.personId].orEmpty()
                    )
                }.toMutableList()
                val idxMap = HashMap<Long, Int>(cps.size * 2)
                cps.forEachIndexed { idx, cp -> idxMap[cp.personId] = idx }
                IncrementalClusterCache(modelVersion, meta, named, constraints, byPerson, cps, idxMap)
                    .also { incCache = it }
            }

            // Load ONLY the newly inserted faces (avoids reloading 12k+ rows every batch!)
            val fetchedNew = newFaceIds.chunked(SQL_CHUNK_SIZE).flatMap { faceDao.getFacesByIds(it) }
            val decoded = HashMap<Long, MultiAnchorClusteringCore.ClusterFace>(fetchedNew.size)
            for (f in fetchedNew) {
                if (f.mediaStoreId !in cache.mediaMeta) {
                    mediaDao?.getById(f.mediaStoreId)?.let { m ->
                        cache.mediaMeta[m.mediaStoreId] = MediaClusterMeta(m.isVideo, m.dateTakenMs, m.width, m.height)
                    }
                }
                val cf = toClusterFace(f, modelVersion, cache.mediaMeta) ?: continue
                decoded[cf.faceId] = cf
                val nc = faceDao.getNegativeConstraintsForFace(cf.faceId)
                if (nc.isNotEmpty()) {
                    cache.blockedByFace[cf.faceId] = nc.map { it.blockedPersonId }.toSet()
                }
            }

            for (faceId in newFaceIds) {
                val cf = decoded[faceId] ?: continue
                if (cf.isIgnored) continue

                val blocked = cache.blockedByFace[faceId].orEmpty()
                val matchedPersonId = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = cf.embedding,
                    persons = cache.clusterPersons,
                    blockedPersonIds = blocked,
                    threshold = cfg.assignThreshold,
                    candMediaStoreId = cf.mediaStoreId,
                    candIsVideo = cf.isVideo,
                    candDateTakenMs = cf.dateTakenMs,
                    samePhotoAllowSim = cfg.samePhotoAllowSim,
                    marginMin = cfg.marginMin,
                    eventBurstBonus = cfg.eventBurstBonus
                )

                val targetPersonId = matchedPersonId ?: run {
                    val newPid = personDao.insertPerson(PersonEntity())
                    cache.personNamedMap[newPid] = false
                    val newList = mutableListOf(cf.copy(personId = newPid))
                    cache.facesByPerson[newPid] = newList
                    cache.cpIndex[newPid] = cache.clusterPersons.size
                    cache.clusterPersons.add(MultiAnchorClusteringCore.buildClusterPerson(newPid, false, newList))
                    newPid
                }

                faceDao.updateFaceAssignment(faceId, targetPersonId, FaceEntity.SOURCE_AUTO)
                if (matchedPersonId != null) {
                    val list = cache.facesByPerson.getOrPut(matchedPersonId) { mutableListOf() }
                    list.add(cf.copy(personId = matchedPersonId))
                    val idx = cache.cpIndex[matchedPersonId]
                    if (idx != null) {
                        cache.clusterPersons[idx] = MultiAnchorClusteringCore.buildClusterPerson(
                            matchedPersonId,
                            cache.personNamedMap[matchedPersonId] == true,
                            list
                        )
                    }
                }
            }
        }
    }

    suspend fun renamePerson(personId: Long, newName: String?) = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            val trimmed = newName?.trim()?.takeIf { it.isNotEmpty() }
            personDao.renamePerson(personId, trimmed)
        }
    }

    suspend fun setPersonHidden(personId: Long, hidden: Boolean) = mutex.withLock {
        withContext(Dispatchers.Default) { personDao.setHidden(personId, hidden) }
    }

    suspend fun setPersonPinned(personId: Long, pinned: Boolean) = mutex.withLock {
        withContext(Dispatchers.Default) { personDao.setPinned(personId, pinned) }
    }

    suspend fun confirmFaces(faceIds: List<Long>) = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            for (fid in faceIds) {
                val f = faceDao.getFaceById(fid) ?: continue
                faceDao.updateFaceAssignment(fid, f.personId, FaceEntity.SOURCE_USER_CONFIRMED)
            }
        }
    }

    suspend fun mergePersons(
        sourceIds: List<Long>,
        targetId: Long,
        strictness: StrictnessLevel,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ): MergeResult = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            val cfg = ModelClusterThresholds.forModel(modelVersion, strictness)
            val toMerge = sourceIds.filter { it != targetId }.distinct()
            if (toMerge.isEmpty()) return@withContext MergeResult(0, 0)

            lastMergeSnapshot = captureMergeSnapshot(toMerge + targetId, toMerge.map { it to targetId }, modelVersion)

            toMerge.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
                faceDao.reassignAllPersonFaces(chunk, targetId)
                faceDao.moveNegativeConstraints(chunk, targetId)
                faceDao.deleteNegativeConstraintsForPersons(chunk)
                personDao.deletePersons(chunk)
            }
            faceDao.deleteSelfNegativeConstraints(targetId)

            val mediaMeta = loadMediaMeta()
            val allFaces = faceDao.getAllActiveFaces()
            val allPersons = personDao.getAllPersons()
            val personById = allPersons.associateBy { it.personId }
            val constraints = faceDao.getAllNegativeConstraints()
                .groupBy({ it.faceId }, { it.blockedPersonId })
                .mapValues { it.value.toSet() }

            val facesByPerson = allFaces.filter { it.personId != null && it.modelVersion == modelVersion }
                .groupBy { it.personId!! }
            val targetClusterFaces = facesByPerson[targetId].orEmpty().mapNotNull { toClusterFace(it, modelVersion, mediaMeta) }
            val targetClusterPerson = MultiAnchorClusteringCore.buildClusterPerson(
                targetId,
                personById[targetId]?.name != null,
                targetClusterFaces
            )

            val autoPulledIds = ArrayList<Long>()
            val extraPersonsSnap = ArrayList<PersonEntity>()
            val extraFacesSnap = ArrayList<Triple<Long, Long, Int>>()
            for ((pid, pFaces) in facesByPerson) {
                if (pid == targetId) continue
                val person = personById[pid] ?: continue
                if (person.name != null || pFaces.size != 1) continue
                val onlyFace = pFaces.first()
                if (onlyFace.modelVersion != modelVersion || onlyFace.assignmentSource != FaceEntity.SOURCE_AUTO || onlyFace.isIgnored) continue
                if (targetId in constraints[onlyFace.faceId].orEmpty()) continue

                val cf = toClusterFace(onlyFace, modelVersion, mediaMeta) ?: continue
                val matched = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = cf.embedding,
                    persons = listOf(targetClusterPerson),
                    blockedPersonIds = constraints[onlyFace.faceId].orEmpty(),
                    threshold = cfg.assignThreshold,
                    candMediaStoreId = cf.mediaStoreId,
                    candIsVideo = cf.isVideo,
                    candDateTakenMs = cf.dateTakenMs,
                    samePhotoAllowSim = cfg.samePhotoAllowSim,
                    eventBurstBonus = cfg.eventBurstBonus
                )
                if (matched == targetId) {
                    autoPulledIds.add(onlyFace.faceId)
                    extraPersonsSnap.add(person)
                    extraFacesSnap.add(Triple(onlyFace.faceId, pid, onlyFace.assignmentSource))
                }
            }
            if (extraPersonsSnap.isNotEmpty()) {
                lastMergeSnapshot?.let { snap ->
                    lastMergeSnapshot = snap.copy(
                        persons = snap.persons + extraPersonsSnap,
                        faceAssignments = snap.faceAssignments + extraFacesSnap
                    )
                }
            }

            if (autoPulledIds.isNotEmpty()) {
                autoPulledIds.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
                    faceDao.updateFacesAssignment(chunk, targetId, FaceEntity.SOURCE_AUTO)
                }
            }
            personDao.deleteEmptyUnnamedPersons()
            MergeResult(mergedCount = toMerge.size, autoPulledCount = autoPulledIds.size)
        }
    }

    suspend fun rejectFacesFromPerson(
        faceIds: List<Long>,
        rejectedPersonId: Long,
        strictness: StrictnessLevel,
        suggestSimilar: Boolean = true,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ): RejectionResult = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            val cfg = ModelClusterThresholds.forModel(modelVersion, strictness)
            val mediaMeta = loadMediaMeta()
            val previousStates = ArrayList<FacePreviousState>(faceIds.size)
            val rejectedEmbeddings = ArrayList<FloatArray>(faceIds.size)

            for (faceId in faceIds) {
                val existing = faceDao.getFaceById(faceId) ?: continue
                if (existing.modelVersion != modelVersion || existing.isIgnored) continue
                previousStates.add(
                    FacePreviousState(existing.faceId, existing.personId, existing.assignmentSource)
                )
                existing.embedding?.let { rejectedEmbeddings.add(EmbeddingCodec.decode(it)) }
                faceDao.insertNegativeConstraint(
                    NegativeConstraintEntity(faceId = faceId, blockedPersonId = rejectedPersonId)
                )
                faceDao.updateFaceAssignment(faceId, null, FaceEntity.SOURCE_AUTO)
            }

            val remainingPersons = buildClusterPersons(modelVersion, mediaMeta).toMutableList()
            val remainingFacesByPid = HashMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>()
            val remainingIdxByPid = HashMap<Long, Int>()
            remainingPersons.forEachIndexed { idx, cp -> remainingIdxByPid[cp.personId] = idx }
            val constraints = faceDao.getAllNegativeConstraints()
                .groupBy({ it.faceId }, { it.blockedPersonId })
                .mapValues { it.value.toSet() }

            for (prev in previousStates) {
                val faceId = prev.faceId
                val face = faceDao.getFaceById(faceId) ?: continue
                val cf = toClusterFace(face, modelVersion, mediaMeta) ?: continue
                val blocked = constraints[faceId].orEmpty()
                val match = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = cf.embedding,
                    persons = remainingPersons,
                    blockedPersonIds = blocked,
                    threshold = cfg.assignThreshold,
                    candMediaStoreId = cf.mediaStoreId,
                    candIsVideo = cf.isVideo,
                    candDateTakenMs = cf.dateTakenMs,
                    samePhotoAllowSim = cfg.samePhotoAllowSim,
                    marginMin = cfg.marginMin
                )
                val nextPersonId = match ?: run {
                    val newPid = personDao.insertPerson(PersonEntity())
                    val list = mutableListOf(cf.copy(personId = newPid))
                    remainingFacesByPid[newPid] = list
                    remainingIdxByPid[newPid] = remainingPersons.size
                    remainingPersons.add(MultiAnchorClusteringCore.buildClusterPerson(newPid, false, list))
                    newPid
                }
                if (match != null) {
                    val list = remainingFacesByPid.getOrPut(match) { mutableListOf() }
                    list.add(cf.copy(personId = match))
                    val idx = remainingIdxByPid[match]
                    if (idx != null) {
                        remainingPersons[idx] = MultiAnchorClusteringCore.buildClusterPerson(
                            match,
                            remainingPersons[idx].isNamed,
                            list
                        )
                    }
                }
                faceDao.updateFaceAssignment(faceId, nextPersonId, FaceEntity.SOURCE_AUTO)
            }

            val similarCandidates = if (suggestSimilar && rejectedEmbeddings.isNotEmpty()) {
                val stillInPerson = faceDao.getFacesByPerson(rejectedPersonId)
                val byId = stillInPerson.associateBy { it.faceId }
                val clusterFaces = stillInPerson.mapNotNull { toClusterFace(it, modelVersion, mediaMeta) }
                MultiAnchorClusteringCore.findSimilarFaces(rejectedEmbeddings, clusterFaces)
                    .mapNotNull { (cf, sim) ->
                        val entity = byId[cf.faceId] ?: return@mapNotNull null
                        MultiAnchorClusteringCore.SimilarFaceCandidate(
                            entity.faceId, entity.mediaStoreId, sim,
                            entity.leftNorm, entity.topNorm, entity.rightNorm, entity.bottomNorm
                        )
                    }
            } else {
                emptyList()
            }

            personDao.deleteEmptyUnnamedPersons()
            RejectionResult(
                undoSnapshot = RejectionUndoSnapshot(rejectedPersonId, previousStates),
                similarWrongFaces = similarCandidates
            )
        }
    }

    suspend fun undoRejection(snapshot: RejectionUndoSnapshot) = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            for (prev in snapshot.previousStates) {
                faceDao.deleteNegativeConstraint(prev.faceId, snapshot.rejectedPersonId)
                faceDao.updateFaceAssignment(prev.faceId, prev.previousPersonId, prev.previousSource)
            }
            personDao.deleteEmptyUnnamedPersons()
        }
    }

    suspend fun splitFacesToNewPerson(
        faceIds: List<Long>,
        oldPersonId: Long?,
        newName: String?
    ): Long = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            val trimmed = newName?.trim()?.takeIf { it.isNotEmpty() }
            val newPersonId = personDao.insertPerson(
                PersonEntity(name = trimmed, coverFaceId = faceIds.firstOrNull())
            )
            if (oldPersonId != null) {
                for (faceId in faceIds) {
                    faceDao.insertNegativeConstraint(
                        NegativeConstraintEntity(faceId = faceId, blockedPersonId = oldPersonId)
                    )
                }
            }
            faceIds.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
                faceDao.updateFacesAssignment(chunk, newPersonId, FaceEntity.SOURCE_USER_CONFIRMED)
            }
            personDao.deleteEmptyUnnamedPersons()
            newPersonId
        }
    }

    suspend fun reassignFaceToPerson(
        faceId: Long,
        previousPersonId: Long?,
        targetPersonId: Long
    ) = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            if (previousPersonId != null && previousPersonId != targetPersonId) {
                faceDao.insertNegativeConstraint(
                    NegativeConstraintEntity(faceId = faceId, blockedPersonId = previousPersonId)
                )
            }
            faceDao.updateFaceAssignment(faceId, targetPersonId, FaceEntity.SOURCE_USER_CONFIRMED)
            personDao.deleteEmptyUnnamedPersons()
        }
    }

    suspend fun ignoreFace(faceId: Long) = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            faceDao.setFaceIgnored(faceId, true)
            personDao.deleteEmptyUnnamedPersons()
        }
    }

    suspend fun rejectClusterPair(
        personA: Long,
        personB: Long,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ) = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            rejectClusterPairUnlocked(personA, personB, modelVersion)
        }
    }

    private suspend fun rejectClusterPairUnlocked(
        personA: Long,
        personB: Long,
        modelVersion: Int
    ) {
        val facesA = faceDao.getFacesByPerson(personA).filter { it.modelVersion == modelVersion }
        val facesB = faceDao.getFacesByPerson(personB).filter { it.modelVersion == modelVersion }
        for (fa in facesA) {
            faceDao.insertNegativeConstraint(NegativeConstraintEntity(faceId = fa.faceId, blockedPersonId = personB))
        }
        for (fb in facesB) {
            faceDao.insertNegativeConstraint(NegativeConstraintEntity(faceId = fb.faceId, blockedPersonId = personA))
        }
    }

    suspend fun reclusterAll(
        strictness: StrictnessLevel,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ) = mutex.withLock {
        incCache = null
        withContext(Dispatchers.Default) {
            val cfg = ModelClusterThresholds.forModel(modelVersion, strictness)
            val mediaMeta = loadMediaMeta()
            val allFaces = faceDao.getAllActiveFaces()
            val allPersons = personDao.getAllPersons()
            val constraints = faceDao.getAllNegativeConstraints()
                .groupBy({ it.faceId }, { it.blockedPersonId })
                .mapValues { it.value.toSet() }

            val personMap = allPersons.associateBy { it.personId }.toMutableMap()
            val decoded = allFaces.mapNotNull { toClusterFace(it, modelVersion, mediaMeta) }

            val seededByPerson = HashMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>()
            val stage1PhotoAuto = ArrayList<MultiAnchorClusteringCore.ClusterFace>()
            val stage1bVideoAuto = ArrayList<MultiAnchorClusteringCore.ClusterFace>()
            val stage2LowQAuto = ArrayList<MultiAnchorClusteringCore.ClusterFace>()
            val coreIds = HashSet<Long>()

            for (cf in decoded) {
                val pid = cf.personId
                val isNamed = pid != null && personMap[pid]?.name != null
                val coreOk = MultiAnchorClusteringCore.isCoreEligible(cf)
                when {
                    (cf.isLockedAssignment || isNamed) && pid != null -> {
                        seededByPerson.getOrPut(pid) { mutableListOf() }.add(cf)
                        coreIds.add(cf.faceId)
                    }
                    !cf.isVideo && cf.qualityScore >= MultiAnchorClusteringCore.CORE_PHOTO_MIN_QUALITY && coreOk -> {
                        stage1PhotoAuto.add(cf.copy(personId = null))
                        coreIds.add(cf.faceId)
                    }
                    cf.isVideo && cf.qualityScore >= MultiAnchorClusteringCore.CORE_VIDEO_MIN_QUALITY && coreOk -> {
                        stage1bVideoAuto.add(cf.copy(personId = null))
                        coreIds.add(cf.faceId)
                    }
                    else ->
                        stage2LowQAuto.add(cf.copy(personId = null))
                }
            }

            suspend fun runGraphStage(pool: List<MultiAnchorClusteringCore.ClusterFace>) {
                if (pool.isEmpty()) return
                val graphFaces = ArrayList<MultiAnchorClusteringCore.ClusterFace>()
                val seedLabelsList = ArrayList<Long>()
                val pinnedList = ArrayList<Boolean>()
                for ((pid, list) in seededByPerson) {
                    val reps = list.sortedWith(
                        compareByDescending<MultiAnchorClusteringCore.ClusterFace> { it.isLockedAssignment }
                            .thenByDescending { it.qualityScore }
                    ).take(6)
                    for (rf in reps) {
                        graphFaces.add(rf)
                        seedLabelsList.add(pid)
                        pinnedList.add(true)
                    }
                }
                var nextTmp = -1L
                for (cf in pool) {
                    graphFaces.add(cf)
                    seedLabelsList.add(nextTmp--)
                    pinnedList.add(false)
                }

                val out = MultiAnchorClusteringCore.runSnnChineseWhispers(
                    faces = graphFaces,
                    seedLabels = seedLabelsList.toLongArray(),
                    pinnedMask = pinnedList.toBooleanArray(),
                    blockedByFace = constraints,
                    snnMinSim = cfg.snnMinSim,
                    mergeEdgeThresh = cfg.assignThreshold,
                    samePhotoAllowSim = cfg.samePhotoAllowSim,
                    eventBurstBonus = cfg.eventBurstBonus
                )
                val tmpToReal = HashMap<Long, Long>()
                val offset = graphFaces.size - pool.size
                for (i in pool.indices) {
                    val cf = pool[i]
                    val lb = out[offset + i]
                    val realPid = if (lb >= 0L) {
                        lb
                    } else {
                        tmpToReal.getOrPut(lb) {
                            val newPid = personDao.insertPerson(PersonEntity())
                            personMap[newPid] = PersonEntity(personId = newPid)
                            newPid
                        }
                    }
                    seededByPerson.getOrPut(realPid) { mutableListOf() }.add(cf.copy(personId = realPid))
                }
            }

            // Stage 1: Clean photo cores
            runGraphStage(stage1PhotoAuto)

            // Stage 1b: Attach good video faces to Stage-1 cores; cluster remaining standalone video cores
            var clusterPersons = seededByPerson.map { (pid, list) ->
                MultiAnchorClusteringCore.buildClusterPerson(pid, personMap[pid]?.name != null, list)
            }.toMutableList()
            val unmatchedVideoCores = ArrayList<MultiAnchorClusteringCore.ClusterFace>()
            for (cf in stage1bVideoAuto.sortedByDescending { it.qualityScore }) {
                val match = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = cf.embedding,
                    persons = clusterPersons,
                    blockedPersonIds = constraints[cf.faceId].orEmpty(),
                    threshold = cfg.assignThreshold,
                    candMediaStoreId = cf.mediaStoreId,
                    candIsVideo = true,
                    candDateTakenMs = cf.dateTakenMs,
                    samePhotoAllowSim = cfg.samePhotoAllowSim,
                    marginMin = cfg.marginMin,
                    eventBurstBonus = cfg.eventBurstBonus
                )
                if (match != null) {
                    seededByPerson.getOrPut(match) { mutableListOf() }.add(cf.copy(personId = match))
                } else {
                    unmatchedVideoCores.add(cf)
                }
            }
            if (unmatchedVideoCores.isNotEmpty()) {
                runGraphStage(unmatchedVideoCores)
            }

            // Stage 2: Attach weak/low-q/tilted/clipped faces ONLY against frozen core clusters
            // using a stricter threshold so broken crops never swarm around a single outlier face
            clusterPersons = seededByPerson.map { (pid, list) ->
                MultiAnchorClusteringCore.buildClusterPerson(pid, personMap[pid]?.name != null, list)
            }.toMutableList()
            val weakThreshold = cfg.assignThreshold + MultiAnchorClusteringCore.WEAK_ATTACH_THRESHOLD_BONUS
            for (cf in stage2LowQAuto.sortedByDescending { it.qualityScore }) {
                val matchedId = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = cf.embedding,
                    persons = clusterPersons,
                    blockedPersonIds = constraints[cf.faceId].orEmpty(),
                    threshold = weakThreshold,
                    candMediaStoreId = cf.mediaStoreId,
                    candIsVideo = cf.isVideo,
                    candDateTakenMs = cf.dateTakenMs,
                    samePhotoAllowSim = cfg.samePhotoAllowSim,
                    marginMin = cfg.marginMin,
                    eventBurstBonus = cfg.eventBurstBonus
                )
                val targetId = matchedId ?: run {
                    val newPid = personDao.insertPerson(PersonEntity())
                    personMap[newPid] = PersonEntity(personId = newPid)
                    newPid
                }
                seededByPerson.getOrPut(targetId) { mutableListOf() }.add(cf.copy(personId = targetId))
            }

            // Persist all auto assignments
            for ((targetId, list) in seededByPerson) {
                val autoIds = list.filter { !it.isLockedAssignment }.map { it.faceId }
                autoIds.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
                    faceDao.updateFacesAssignment(chunk, targetId, FaceEntity.SOURCE_AUTO)
                }
            }

            // Final spherical average-linkage cluster merge pass over core-backed clusters only
            val finalPersons = seededByPerson.mapNotNull { (pid, list) ->
                val coreMembers = list.filter { it.faceId in coreIds || it.isLockedAssignment }
                if (coreMembers.isEmpty()) null
                else MultiAnchorClusteringCore.buildClusterPerson(pid, personMap[pid]?.name != null, coreMembers)
            }.toMutableList()
            mergeCloseUnnamedClusters(finalPersons, seededByPerson, constraints, cfg.mergeThreshold, cfg.samePhotoAllowSim, coreIds)
            pruneClusterOutliers(
                seededByPerson = seededByPerson,
                coreIds = coreIds,
                constraints = constraints,
                minSimThresh = max(0.28f, cfg.assignThreshold + 0.04f),
                reassignThresh = max(0.34f, cfg.mergeThreshold + 0.04f)
            )
            personDao.deleteEmptyUnnamedPersons()
            refreshSmartCovers(modelVersion)
        }
    }

    suspend fun getSamePhotoDuplicates(modelVersion: Int): List<SamePhotoDuplicateItem> =
        withContext(Dispatchers.Default) {
            val dao = mediaDao ?: return@withContext emptyList()
            val mediaById = dao.getAllSnapshot().filter { !it.isVideo }.associateBy { it.mediaStoreId }
            val personsById = personDao.getAllPersons().associateBy { it.personId }
            val cfg = ModelClusterThresholds.forModel(modelVersion, StrictnessLevel.BALANCED)

            val grouped = faceDao.getAllActiveFaces()
                .filter { it.modelVersion == modelVersion && it.personId != null && it.mediaStoreId in mediaById }
                .groupBy { it.mediaStoreId to it.personId!! }
                .filter { it.value.size >= 2 }

            grouped.mapNotNull { (key, faces) ->
                val (mid, pid) = key
                val media = mediaById[mid] ?: return@mapNotNull null
                val embs = faces.mapNotNull { it.embedding?.let { b -> EmbeddingCodec.decode(b) } }
                if (embs.size < 2) return@mapNotNull null
                var minSim = 1f
                for (i in embs.indices) {
                    for (j in (i + 1) until embs.size) {
                        val s = EdgeFaceEmbedder.cosineSimilarity(embs[i], embs[j])
                        if (s < minSim) minSim = s
                    }
                }
                SamePhotoDuplicateItem(
                    mediaStoreId = mid,
                    contentUri = media.contentUri,
                    displayName = media.displayName,
                    personId = pid,
                    personName = personsById[pid]?.name ?: "Person #$pid",
                    faceIds = faces.map { it.faceId },
                    minSimilarity = minSim,
                    likelyCollage = minSim >= cfg.samePhotoAllowSim
                )
            }.sortedBy { it.minSimilarity }
        }

    suspend fun getSmartPairSuggestions(
        strictness: StrictnessLevel,
        modelVersion: Int,
        limit: Int = 15
    ): List<SmartPairSuggestion> = withContext(Dispatchers.Default) {
        val cfg = ModelClusterThresholds.forModel(modelVersion, strictness)
        val mediaMeta = loadMediaMeta()
        val mediaUriMap = mediaDao?.getAllSnapshot()?.associate { it.mediaStoreId to it.contentUri }.orEmpty()
        val personsById = personDao.getAllPersons().associateBy { it.personId }
        val constraints = faceDao.getAllNegativeConstraints()
            .groupBy({ it.faceId }, { it.blockedPersonId })
            .mapValues { it.value.toSet() }

        val byPerson = faceDao.getAllActiveFaces()
            .mapNotNull { toClusterFace(it, modelVersion, mediaMeta) }
            .filter { it.personId != null }
            .groupBy { it.personId!! }

        val pids = byPerson.keys.sortedByDescending { byPerson[it]?.size ?: 0 }.take(600)
        if (pids.size < 2) return@withContext emptyList()

        val centroids = HashMap<Long, FloatArray>()
        val covers = HashMap<Long, String?>()
        for (pid in pids) {
            val list = byPerson[pid].orEmpty()
            val coreList = list.filter { it.isLockedAssignment || MultiAnchorClusteringCore.isCoreEligible(it) }
            val src = if (coreList.isNotEmpty()) coreList else list
            MultiAnchorClusteringCore.computeWeightedCentroid(src)?.let { centroids[pid] = it }
            val best = src.maxByOrNull { it.qualityScore }
            covers[pid] = best?.let { mediaUriMap[it.mediaStoreId] }
        }

        val lowT = max(0.30f, cfg.assignThreshold - 0.10f)
        val highT = min(0.85f, cfg.mergeThreshold + 0.06f)
        val scored = ArrayList<Pair<Float, SmartPairSuggestion>>()

        for (i in pids.indices) {
            val pa = pids[i]
            val ca = centroids[pa] ?: continue
            val fa = byPerson[pa].orEmpty()
            for (j in (i + 1) until pids.size) {
                val pb = pids[j]
                val cb = centroids[pb] ?: continue
                val sim = EdgeFaceEmbedder.cosineSimilarity(ca, cb)
                if (sim < lowT || sim > highT) continue
                val fb = byPerson[pb].orEmpty()
                if (fa.any { pb in constraints[it.faceId].orEmpty() } || fb.any { pa in constraints[it.faceId].orEmpty() }) continue
                if (MultiAnchorClusteringCore.clustersViolateSamePhoto(fa, fb, cfg.samePhotoAllowSim)) continue
                val impact = sim * (1f + ln(max(1, fa.size * fb.size).toDouble()).toFloat())
                scored.add(
                    impact to SmartPairSuggestion(
                        personA = pa,
                        nameA = personsById[pa]?.name ?: "Person #$pa",
                        countA = fa.size,
                        coverUriA = covers[pa],
                        personB = pb,
                        nameB = personsById[pb]?.name ?: "Person #$pb",
                        countB = fb.size,
                        coverUriB = covers[pb],
                        similarity = sim
                    )
                )
            }
        }
        scored.sortedByDescending { it.first }.take(limit).map { it.second }
    }

    private suspend fun mergeCloseUnnamedClusters(
        clusterPersons: MutableList<MultiAnchorClusteringCore.ClusterPerson>,
        facesByPerson: MutableMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>,
        constraints: Map<Long, Set<Long>>,
        mergeThreshold: Float,
        samePhotoAllowSim: Float,
        coreIds: Set<Long>
    ) {
        val activeMap = clusterPersons.associateBy { it.personId }.toMutableMap()
        val ids = activeMap.keys.toList()

        for (i in ids.indices) {
            val idA = ids[i]
            val pA = activeMap[idA] ?: continue
            if (pA.anchors.isEmpty()) continue

            for (j in (i + 1) until ids.size) {
                val idB = ids[j]
                val pB = activeMap[idB] ?: continue
                val currentA = activeMap[idA] ?: break
                if (currentA.isNamed && pB.isNamed) continue
                if (pB.anchors.isEmpty()) continue

                val facesA = facesByPerson[idA].orEmpty()
                val facesB = facesByPerson[idB].orEmpty()
                val conflict = facesA.any { idB in constraints[it.faceId].orEmpty() } ||
                    facesB.any { idA in constraints[it.faceId].orEmpty() }
                if (conflict) continue
                val centSim = if (currentA.centroid != null && pB.centroid != null) {
                    EdgeFaceEmbedder.cosineSimilarity(currentA.centroid, pB.centroid)
                } else -1f

                // Average-linkage over diverse anchors eliminates single-outlier snowballing
                val pairSims = ArrayList<Float>(currentA.anchors.size * pB.anchors.size)
                for (a in currentA.anchors) {
                    for (b in pB.anchors) {
                        pairSims.add(EdgeFaceEmbedder.cosineSimilarity(a.embedding, b.embedding))
                    }
                }
                pairSims.sortDescending()
                val topCount = min(3, pairSims.size)
                val avgTop = if (topCount > 0) pairSims.take(topCount).sum() / topCount else -1f
                if (avgTop < mergeThreshold) continue

                // Smart Same-Photo Merge Rule: allow ultra-high-confidence splits (>= 0.80 centroid & >= 0.50 top-anchor avg)
                // caused by B612 / PicsArt / COLLAGE multi-panel photos or stray outliers.
                if (MultiAnchorClusteringCore.clustersViolateSamePhoto(facesA, facesB, samePhotoAllowSim)) {
                    if (!(centSim >= 0.80f && avgTop >= 0.50f)) continue
                }

                val target = if (pB.isNamed && !currentA.isNamed) idB else idA
                val source = if (target == idA) idB else idA
                faceDao.reassignAllPersonFaces(listOf(source), target)
                faceDao.moveNegativeConstraints(listOf(source), target)
                faceDao.deleteNegativeConstraintsForPersons(listOf(source))
                faceDao.deleteSelfNegativeConstraints(target)
                personDao.deletePersons(listOf(source))

                val combined = (facesByPerson[target].orEmpty() + facesByPerson[source].orEmpty()).toMutableList()
                facesByPerson[target] = combined
                facesByPerson.remove(source)
                activeMap.remove(source)
                val coreCombined = combined.filter { it.faceId in coreIds || it.isLockedAssignment }
                activeMap[target] = MultiAnchorClusteringCore.buildClusterPerson(
                    target,
                    activeMap[target]?.isNamed == true,
                    coreCombined
                )
                if (target == idB) break
            }
        }
    }

    /**
     * Safely evict auto-assigned faces that drifted far from their cluster core centroid
     * (< minSimThresh) on clusters with >= 4 faces. Tries reassigning to a strongly matching
     * cluster (>= reassignThresh), otherwise isolates into a clean 1-photo cluster.
     */
    private suspend fun pruneClusterOutliers(
        seededByPerson: MutableMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>,
        coreIds: Set<Long>,
        constraints: Map<Long, Set<Long>>,
        minSimThresh: Float = 0.42f,
        reassignThresh: Float = 0.48f
    ): Int {
        val centroids = HashMap<Long, FloatArray>()
        for ((pid, list) in seededByPerson) {
            if (list.size < 2) continue
            val cores = list.filter { it.faceId in coreIds || it.isLockedAssignment }
            val ref = if (cores.size >= 3) cores else list
            val dim = ref.first().embedding.size
            val sum = FloatArray(dim)
            for (f in ref) {
                for (d in 0 until dim) sum[d] += f.embedding[d]
            }
            var normSq = 0f
            for (d in 0 until dim) normSq += sum[d] * sum[d]
            val norm = sqrt(normSq)
            if (norm > 1e-8f) {
                for (d in 0 until dim) sum[d] /= norm
                centroids[pid] = sum
            }
        }
        if (centroids.isEmpty()) return 0

        val candPids = seededByPerson.entries.filter { it.value.size >= 3 && it.key in centroids }.map { it.key }
        val evicted = ArrayList<Pair<Long, MultiAnchorClusteringCore.ClusterFace>>()
        for (pid in seededByPerson.keys.toList()) {
            val list = seededByPerson[pid] ?: continue
            if (list.size < 4) continue
            val cent = centroids[pid] ?: continue
            val keep = mutableListOf<MultiAnchorClusteringCore.ClusterFace>()
            val removed = mutableListOf<MultiAnchorClusteringCore.ClusterFace>()
            for (cf in list) {
                if (cf.isLockedAssignment || EdgeFaceEmbedder.cosineSimilarity(cf.embedding, cent) >= minSimThresh) {
                    keep.add(cf)
                } else {
                    removed.add(cf)
                }
            }
            if (keep.isNotEmpty() && removed.isNotEmpty()) {
                seededByPerson[pid] = keep
                for (cf in removed) evicted.add(pid to cf)
            }
        }
        if (evicted.isEmpty()) return 0

        for ((oldPid, cf) in evicted) {
            val blocked = constraints[cf.faceId].orEmpty()
            var bestPid: Long? = null
            var bestSim = reassignThresh
            for (cpid in candPids) {
                if (cpid == oldPid || cpid in blocked) continue
                val cent = centroids[cpid] ?: continue
                val s = EdgeFaceEmbedder.cosineSimilarity(cf.embedding, cent)
                if (s >= bestSim) {
                    bestSim = s
                    bestPid = cpid
                }
            }
            val targetId = bestPid ?: personDao.insertPerson(PersonEntity())
            seededByPerson.getOrPut(targetId) { mutableListOf() }.add(cf.copy(personId = targetId))
            faceDao.updateFacesAssignment(listOf(cf.faceId), targetId, FaceEntity.SOURCE_AUTO)
        }
        return evicted.size
    }

    /**
     * Pick a representative preview avatar per cluster using:
     *   score = 0.65 * cosine_sim_to_centroid + 0.35 * qualityScore
     * Prevents a sharp wrong outlier from becoming a person's preview photo.
     */
    suspend fun refreshSmartCovers(modelVersion: Int): Int = withContext(Dispatchers.Default) {
        val personsById = personDao.getAllPersons().associateBy { it.personId }
        val byPerson = faceDao.getAllActiveFaces()
            .filter { it.modelVersion == modelVersion && it.personId != null && !it.isIgnored && it.embedding != null }
            .groupBy { it.personId!! }
        var updated = 0
        for ((pid, faces) in byPerson) {
            val embs = faces.mapNotNull { f ->
                f.embedding?.let { b ->
                    val v = EmbeddingCodec.decode(b)
                    var ns = 0f
                    for (x in v) ns += x * x
                    val n = sqrt(ns)
                    if (n > 1e-8f) Triple(f, v.let { arr -> FloatArray(arr.size) { arr[it] / n } }, f.qualityScore) else null
                }
            }
            if (embs.isEmpty()) continue
            val dim = embs.first().second.size
            val sum = FloatArray(dim)
            for ((_, v, _) in embs) {
                for (d in 0 until dim) sum[d] += v[d]
            }
            var cns = 0f
            for (d in 0 until dim) cns += sum[d] * sum[d]
            val cn = sqrt(cns)
            if (cn > 1e-8f) {
                for (d in 0 until dim) sum[d] /= cn
            }
            val sims = embs.map { EdgeFaceEmbedder.cosineSimilarity(it.second, sum) }

            val p = personsById[pid]
            val curCover = p?.coverFaceId
            if (p?.name != null && curCover != null) {
                val curIdx = embs.indexOfFirst { it.first.faceId == curCover }
                if (curIdx >= 0 && sims[curIdx] >= 0.50f) continue
            }

            val validIdxs = embs.indices.filter { sims[it] >= 0.55f }
            val pool = if (validIdxs.isNotEmpty()) validIdxs else embs.indices.toList()
            val bestIdx = pool.maxByOrNull { 0.65f * sims[it] + 0.35f * embs[it].third } ?: continue
            val bestFid = embs[bestIdx].first.faceId
            if (curCover != bestFid) {
                personDao.setCoverFace(pid, bestFid)
                updated++
            }
        }
        updated
    }

    private suspend fun captureMergeSnapshot(
        personIds: List<Long>,
        pairs: List<Pair<Long, Long>>,
        modelVersion: Int
    ): MergeUndoSnapshot {
        val pidSet = personIds.toSet()
        val persons = personDao.getAllPersons().filter { it.personId in pidSet }
        val faceAssignments = faceDao.getAllActiveFaces()
            .filter { it.personId != null && it.personId in pidSet }
            .map { Triple(it.faceId, it.personId!!, it.assignmentSource) }
        return MergeUndoSnapshot(persons = persons, faceAssignments = faceAssignments, blockedPairs = pairs)
    }

    suspend fun undoLastMerge(modelVersion: Int): Pair<Int, Int>? = mutex.withLock {
        val snap = lastMergeSnapshot ?: return@withLock null
        lastMergeSnapshot = null
        incCache = null
        withContext(Dispatchers.Default) {
            for (p in snap.persons) {
                personDao.insertPerson(p)
            }
            for ((fid, pid, src) in snap.faceAssignments) {
                faceDao.updateFaceAssignment(fid, pid, src)
            }
            for ((a, b) in snap.blockedPairs) {
                if (a != b) {
                    rejectClusterPairUnlocked(a, b, modelVersion)
                }
            }
            snap.persons.size to snap.faceAssignments.size
        }
    }

    /**
     * Web Vector Lab parity: returns duplicate cluster pairs sorted by 512-D cosine similarity
     * with exact still-photo clash count & collage detection.
     */
    suspend fun getDuplicateClusterPairs(
        strictness: StrictnessLevel,
        modelVersion: Int,
        minPhotos: Int = 5,
        minSim: Float = 0.55f,
        limit: Int = 80
    ): List<DuplicateClusterPair> = withContext(Dispatchers.Default) {
        val cfg = ModelClusterThresholds.forModel(modelVersion, strictness)
        val mediaById = mediaDao?.getAllSnapshot()?.associateBy { it.mediaStoreId }.orEmpty()
        val personsById = personDao.getAllPersons().associateBy { it.personId }
        val allFaces = faceDao.getAllActiveFaces()
            .filter { it.modelVersion == modelVersion && it.personId != null && it.embedding != null && !it.isIgnored }
        val byPerson = allFaces.groupBy { it.personId!! }
            .filter { (_, list) -> list.map { it.mediaStoreId }.distinct().size >= minPhotos }
        if (byPerson.size < 2) return@withContext emptyList()

        val collageWords = listOf("collage", "b612", "picsart", "grid", "mirror", "split", "picjoin", "photoframe")
        val constraints = faceDao.getAllNegativeConstraints()
            .groupBy({ it.faceId }, { it.blockedPersonId })
            .mapValues { it.value.toSet() }

        val pids = byPerson.entries
            .sortedByDescending { it.value.map { f -> f.mediaStoreId }.distinct().size }
            .take(250)
            .map { it.key }

        val centroids = HashMap<Long, FloatArray>()
        val coverInfo = HashMap<Long, Pair<String?, FloatArray?>>()
        val stillByPersonMedia = HashMap<Long, Map<Long, List<Pair<String, FloatArray>>>>()
        val photoCounts = HashMap<Long, Int>()

        for (pid in pids) {
            val faces = byPerson[pid].orEmpty()
            photoCounts[pid] = faces.map { it.mediaStoreId }.distinct().size
            val vecs = faces.mapNotNull { f ->
                f.embedding?.let { b ->
                    val v = EdgeFaceEmbedder.l2Normalize(EmbeddingCodec.decode(b))
                    f to v
                }
            }
            if (vecs.isEmpty()) continue
            val dim = vecs.first().second.size
            val sum = FloatArray(dim)
            for ((_, v) in vecs) {
                for (d in 0 until dim) sum[d] += v[d]
            }
            centroids[pid] = EdgeFaceEmbedder.l2Normalize(sum)

            val savedCoverId = personsById[pid]?.coverFaceId
            val coverFace = faces.firstOrNull { it.faceId == savedCoverId }
                ?: faces.maxByOrNull { it.qualityScore }
            val coverUri = coverFace?.let { mediaById[it.mediaStoreId]?.contentUri }
            val coverCrop = coverFace?.let { floatArrayOf(it.leftNorm, it.topNorm, it.rightNorm, it.bottomNorm) }
            coverInfo[pid] = coverUri to coverCrop

            val mMap = HashMap<Long, MutableList<Pair<String, FloatArray>>>()
            for ((f, v) in vecs) {
                val m = mediaById[f.mediaStoreId]
                if (m != null && !m.isVideo) {
                    mMap.getOrPut(f.mediaStoreId) { mutableListOf() }.add(m.displayName to v)
                }
            }
            stillByPersonMedia[pid] = mMap
        }

        val rawPairs = ArrayList<Triple<Float, Long, Long>>()
        for (i in pids.indices) {
            val pa = pids[i]
            val ca = centroids[pa] ?: continue
            val fa = byPerson[pa].orEmpty()
            for (j in (i + 1) until pids.size) {
                val pb = pids[j]
                val cb = centroids[pb] ?: continue
                val sim = EdgeFaceEmbedder.cosineSimilarity(ca, cb)
                if (sim < minSim) continue
                val fb = byPerson[pb].orEmpty()
                if (fa.any { pb in constraints[it.faceId].orEmpty() } || fb.any { pa in constraints[it.faceId].orEmpty() }) {
                    continue
                }
                rawPairs.add(Triple(sim, pa, pb))
            }
        }
        rawPairs.sortByDescending { it.first }

        rawPairs.take(limit).map { (sim, idA0, idB0) ->
            val pA0 = personsById[idA0]
            val pB0 = personsById[idB0]
            val cA0 = photoCounts[idA0] ?: 0
            val cB0 = photoCounts[idB0] ?: 0
            val swap = (pB0?.name != null && pA0?.name == null) ||
                ((pA0?.name != null) == (pB0?.name != null) && cB0 > cA0)
            val pa = if (swap) idB0 else idA0
            val pb = if (swap) idA0 else idB0

            val mapA = stillByPersonMedia[pa].orEmpty()
            val mapB = stillByPersonMedia[pb].orEmpty()
            val shared = mapA.keys.intersect(mapB.keys)
            var clashCount = 0
            var collageHits = 0
            var worst: Float? = null
            for (mid in shared) {
                for ((fnA, va) in mapA[mid].orEmpty()) {
                    for ((_, vb) in mapB[mid].orEmpty()) {
                        val ps = EdgeFaceEmbedder.cosineSimilarity(va, vb)
                        if (ps < cfg.samePhotoAllowSim) {
                            clashCount++
                            if (worst == null || ps < worst) worst = ps
                            val low = fnA.lowercase()
                            if (collageWords.any { low.contains(it) }) collageHits++
                        }
                    }
                }
            }
            DuplicateClusterPair(
                personA = pa,
                nameA = personsById[pa]?.name ?: "Person #$pa",
                photoCountA = photoCounts[pa] ?: 0,
                coverUriA = coverInfo[pa]?.first,
                coverCropA = coverInfo[pa]?.second,
                personB = pb,
                nameB = personsById[pb]?.name ?: "Person #$pb",
                photoCountB = photoCounts[pb] ?: 0,
                coverUriB = coverInfo[pb]?.first,
                coverCropB = coverInfo[pb]?.second,
                similarity = sim,
                clashCount = clashCount,
                collageLikely = collageHits > 0,
                worstClashSim = worst
            )
        }
    }

    /**
     * Atomic bulk merge (with transitive Union-Find + single undo snapshot) or bulk reject.
     */
    suspend fun bulkPairAction(
        merge: Boolean,
        pairs: List<Pair<Long, Long>>,
        strictness: StrictnessLevel,
        modelVersion: Int
    ): Int = mutex.withLock {
        if (pairs.isEmpty()) return@withLock 0
        incCache = null
        withContext(Dispatchers.Default) {
            if (!merge) {
                for ((a, b) in pairs) {
                    rejectClusterPairUnlocked(a, b, modelVersion)
                }
                return@withContext pairs.size
            }
            val involved = pairs.flatMap { listOf(it.first, it.second) }.distinct()
            val involvedSet = involved.toSet()
            val personById = personDao.getAllPersons().associateBy { it.personId }
            val faceCountByPid = faceDao.getAllActiveFaces()
                .filter { it.personId != null && it.personId in involvedSet }
                .groupingBy { it.personId!! }
                .eachCount()
            lastMergeSnapshot = captureMergeSnapshot(involved, pairs, modelVersion)

            val parent = involved.associateWith { it }.toMutableMap()
            fun find(x: Long): Long {
                var r = x
                while (parent[r] != r) r = parent[r] ?: r
                var c = x
                while (parent[c] != r) {
                    val nxt = parent[c] ?: r
                    parent[c] = r
                    c = nxt
                }
                return r
            }
            for ((a, b) in pairs) {
                val ra = find(a)
                val rb = find(b)
                if (ra != rb) {
                    val namedA = if (personById[ra]?.name != null) 1 else 0
                    val namedB = if (personById[rb]?.name != null) 1 else 0
                    val cntA = faceCountByPid[ra] ?: 0
                    val cntB = faceCountByPid[rb] ?: 0
                    if (namedB > namedA || (namedB == namedA && cntB > cntA)) {
                        parent[ra] = rb
                    } else {
                        parent[rb] = ra
                    }
                }
            }
            val groups = involved.groupBy { find(it) }
            var mergedCount = 0
            for ((rootId, members) in groups) {
                val sources = members.filter { it != rootId }
                if (sources.isEmpty()) continue
                sources.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
                    faceDao.reassignAllPersonFaces(chunk, rootId)
                    faceDao.moveNegativeConstraints(chunk, rootId)
                    faceDao.deleteNegativeConstraintsForPersons(chunk)
                    personDao.deletePersons(chunk)
                }
                faceDao.deleteSelfNegativeConstraints(rootId)
                mergedCount += sources.size
            }
            personDao.deleteEmptyUnnamedPersons()
            refreshSmartCovers(modelVersion)
            mergedCount
        }
    }

    private suspend fun buildClusterPersons(
        modelVersion: Int,
        mediaMeta: Map<Long, MediaClusterMeta>
    ): List<MultiAnchorClusteringCore.ClusterPerson> {
        val allPersons = personDao.getAllPersons()
        val allFaces = faceDao.getAllActiveFaces()
        val byPerson = allFaces.filter { it.personId != null && it.modelVersion == modelVersion }
            .groupBy { it.personId!! }
        return allPersons.mapNotNull { p ->
            val clusterFaces = byPerson[p.personId].orEmpty().mapNotNull { toClusterFace(it, modelVersion, mediaMeta) }
            if (clusterFaces.isEmpty() && p.name == null) null
            else MultiAnchorClusteringCore.buildClusterPerson(p.personId, p.name != null, clusterFaces)
        }
    }

    private companion object {
        const val SQL_CHUNK_SIZE = 450
    }
}
