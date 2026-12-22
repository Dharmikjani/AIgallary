package com.djgallery.app.ai

import com.djgallery.app.data.local.EmbeddingCodec
import com.djgallery.app.data.local.FaceDao
import com.djgallery.app.data.local.FaceEntity
import com.djgallery.app.data.local.NegativeConstraintEntity
import com.djgallery.app.data.local.PersonDao
import com.djgallery.app.data.local.PersonEntity
import com.djgallery.app.data.prefs.StrictnessLevel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Industry-grade multi-anchor clustering engine:
 * - Up to 12 diverse representative anchors per person (6 reserved for user-confirmed/manual tags,
 *   plus farthest-point pose/lighting/age coverage across quality-gated auto detections).
 * - User-locked anchor priority & top-3 consensus scoring to suppress single noisy outliers.
 * - Instant borderline auto-pull on Merge People.
 * - Reversible Undo snapshots + similar wrong-face neighbor discovery on "Not This Person".
 */
object MultiAnchorClusteringCore {
    const val MAX_ANCHORS_PER_PERSON = 12
    const val MAX_LOCKED_ANCHORS = 6
    private const val DIVERSITY_MAX_SIM = 0.88f
    private const val MIN_ANCHOR_QUALITY = 0.28f
    const val SIMILAR_WRONG_FACE_THRESHOLD = 0.44f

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
        val isLockedAssignment: Boolean, // USER_CONFIRMED or MANUAL_TAG
        val isIgnored: Boolean
    )

    data class ClusterPerson(
        val personId: Long,
        val isNamed: Boolean,
        val anchors: List<ClusterAnchor>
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

    /**
     * Selects up to [MAX_ANCHORS_PER_PERSON] diverse, high-quality representative anchors.
     * Prioritizes user-locked faces (confirmed/manual tags), then uses farthest-point sampling
     * among quality-gated auto faces so front, side, specs, beard, and age looks are covered
     * without duplicating near-identical burst shots.
     */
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

        // Tier 2: Farthest-point diversity sampling across quality-gated faces
        val qualityPool = active
            .filter { it.faceId !in usedIds && (it.isLockedAssignment || it.qualityScore >= MIN_ANCHOR_QUALITY) }
            .sortedByDescending { it.qualityScore }

        val remainingPool = qualityPool.toMutableList()
        if (selected.isEmpty() && remainingPool.isNotEmpty()) {
            val best = remainingPool.removeAt(0)
            selected.add(ClusterAnchor(best.embedding, best.isLockedAssignment, best.qualityScore))
            usedIds.add(best.faceId)
        }

        while (selected.size < MAX_ANCHORS_PER_PERSON && remainingPool.isNotEmpty()) {
            // Pick candidate with lowest max similarity to already selected anchors (weighted slightly by quality)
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
                val diversityGain = (1f - maxSimToSelected) * 0.72f + cand.qualityScore * 0.28f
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

        // Fallback if all faces were below MIN_ANCHOR_QUALITY
        if (selected.isEmpty()) {
            return active.sortedByDescending { it.qualityScore }
                .take(3)
                .map { ClusterAnchor(it.embedding, it.isLockedAssignment, it.qualityScore) }
        }
        return selected
    }

    /**
     * Scores [embedding] against every eligible [ClusterPerson].
     * - If the strongest match is a user-locked anchor, trusts it directly (with slight boost).
     * - Otherwise blends top-3 anchor consensus (0.70 / 0.20 / 0.10) to resist single noisy outliers.
     */
    fun findBestMatchingPerson(
        embedding: FloatArray,
        persons: List<ClusterPerson>,
        blockedPersonIds: Set<Long>,
        threshold: Float
    ): Long? {
        var bestPersonId: Long? = null
        var bestScore = threshold

        for (person in persons) {
            if (person.personId in blockedPersonIds) continue
            if (person.anchors.isEmpty()) continue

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
                    sim > s3 -> {
                        s3 = sim
                    }
                }
            }

            val c2 = s2.coerceAtLeast(0f)
            val c3 = s3.coerceAtLeast(0f)
            val consensus = when {
                person.anchors.size >= 3 -> s1 * 0.70f + c2 * 0.20f + c3 * 0.10f
                person.anchors.size == 2 -> s1 * 0.80f + c2 * 0.20f
                else -> s1
            }

            val effectiveScore = if (bestLockedSim >= threshold) {
                maxOf(consensus, bestLockedSim)
            } else {
                consensus
            }

            if (effectiveScore >= bestScore) {
                bestScore = effectiveScore
                bestPersonId = person.personId
            }
        }
        return bestPersonId
    }

    /**
     * Given rejected face embeddings, ranks remaining auto-assigned faces in the same cluster
     * that look suspiciously similar so the user can remove them in one tap.
     */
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

class FaceClusteringManager(
    private val faceDao: FaceDao,
    private val personDao: PersonDao
) {
    private val mutex = Mutex()

    suspend fun assignNewFacesIncremental(
        newFaceIds: List<Long>,
        strictness: StrictnessLevel,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ) = mutex.withLock {
        withContext(Dispatchers.Default) {
            if (newFaceIds.isEmpty()) return@withContext

            val allFaces = faceDao.getAllActiveFaces()
            val decoded = HashMap<Long, MultiAnchorClusteringCore.ClusterFace>(allFaces.size)
            for (f in allFaces) {
                if (f.modelVersion != modelVersion) continue
                val emb = f.embedding?.let { EmbeddingCodec.decode(it) } ?: continue
                decoded[f.faceId] = MultiAnchorClusteringCore.ClusterFace(
                    faceId = f.faceId,
                    embedding = emb,
                    qualityScore = f.qualityScore,
                    personId = f.personId,
                    isLockedAssignment = f.assignmentSource != FaceEntity.SOURCE_AUTO,
                    isIgnored = f.isIgnored
                )
            }

            val constraints = faceDao.getAllNegativeConstraints()
            val blockedByFace = constraints.groupBy({ it.faceId }, { it.blockedPersonId })
                .mapValues { it.value.toSet() }

            val allPersons = personDao.getAllPersons()
            val personNamedMap = allPersons.associate { it.personId to (it.name != null) }
            val facesByPerson = decoded.values.filter { it.personId != null }.groupBy { it.personId!! }

            val clusterPersons = allPersons.map { p ->
                val anchors = MultiAnchorClusteringCore.selectDiverseAnchors(facesByPerson[p.personId].orEmpty())
                MultiAnchorClusteringCore.ClusterPerson(
                    personId = p.personId,
                    isNamed = personNamedMap[p.personId] == true,
                    anchors = anchors
                )
            }.toMutableList()

            val updatedPersonAnchors = HashMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>()
            facesByPerson.forEach { (pid, list) -> updatedPersonAnchors[pid] = list.toMutableList() }

            for (faceId in newFaceIds) {
                val cf = decoded[faceId] ?: continue
                if (cf.isIgnored) continue

                val blocked = blockedByFace[faceId].orEmpty()
                val matchedPersonId = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = cf.embedding,
                    persons = clusterPersons,
                    blockedPersonIds = blocked,
                    threshold = strictness.assignThreshold
                )

                val targetPersonId = matchedPersonId ?: run {
                    val newPid = personDao.insertPerson(PersonEntity())
                    val newList = mutableListOf(cf.copy(personId = newPid))
                    updatedPersonAnchors[newPid] = newList
                    clusterPersons.add(
                        MultiAnchorClusteringCore.ClusterPerson(
                            personId = newPid,
                            isNamed = false,
                            anchors = MultiAnchorClusteringCore.selectDiverseAnchors(newList)
                        )
                    )
                    newPid
                }

                faceDao.updateFaceAssignment(faceId, targetPersonId, FaceEntity.SOURCE_AUTO)
                if (matchedPersonId != null) {
                    val list = updatedPersonAnchors.getOrPut(matchedPersonId) { mutableListOf() }
                    list.add(cf.copy(personId = matchedPersonId))
                    val idx = clusterPersons.indexOfFirst { it.personId == matchedPersonId }
                    if (idx >= 0) {
                        clusterPersons[idx] = clusterPersons[idx].copy(
                            anchors = MultiAnchorClusteringCore.selectDiverseAnchors(list)
                        )
                    }
                }
            }
        }
    }

    suspend fun renamePerson(personId: Long, newName: String?) = mutex.withLock {
        withContext(Dispatchers.Default) {
            val trimmed = newName?.trim()?.takeIf { it.isNotEmpty() }
            personDao.renamePerson(personId, trimmed)
        }
    }

    suspend fun setPersonHidden(personId: Long, hidden: Boolean) = mutex.withLock {
        withContext(Dispatchers.Default) {
            personDao.setHidden(personId, hidden)
        }
    }

    suspend fun setPersonPinned(personId: Long, pinned: Boolean) = mutex.withLock {
        withContext(Dispatchers.Default) {
            personDao.setPinned(personId, pinned)
        }
    }

    /**
     * Merges [sourceIds] into [targetId], safely resolving negative constraint collisions,
     * refreshes target's 12 diverse anchors, and immediately auto-pulls any matching
     * unnamed 1-photo auto clusters into [targetId].
     */
    suspend fun mergePersons(
        sourceIds: List<Long>,
        targetId: Long,
        strictness: StrictnessLevel,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ): MergeResult = mutex.withLock {
        withContext(Dispatchers.Default) {
            val toMerge = sourceIds.filter { it != targetId }.distinct()
            if (toMerge.isEmpty()) return@withContext MergeResult(0, 0)

            toMerge.chunked(SQL_CHUNK_SIZE).forEach { chunk ->
                faceDao.reassignAllPersonFaces(chunk, targetId)
                faceDao.moveNegativeConstraints(chunk, targetId)
                faceDao.deleteNegativeConstraintsForPersons(chunk)
                personDao.deletePersons(chunk)
            }
            faceDao.deleteSelfNegativeConstraints(targetId)

            // Immediately build refreshed 12 anchors for target and auto-pull matching 1-photo unnamed faces
            val allFaces = faceDao.getAllActiveFaces()
            val allPersons = personDao.getAllPersons()
            val personById = allPersons.associateBy { it.personId }
            val constraints = faceDao.getAllNegativeConstraints()
                .groupBy({ it.faceId }, { it.blockedPersonId })
                .mapValues { it.value.toSet() }

            val facesByPerson = allFaces.filter { it.personId != null && it.modelVersion == modelVersion }
                .groupBy { it.personId!! }
            val targetClusterFaces = facesByPerson[targetId].orEmpty().mapNotNull { toClusterFace(it, modelVersion) }
            val targetClusterPerson = MultiAnchorClusteringCore.ClusterPerson(
                personId = targetId,
                isNamed = personById[targetId]?.name != null,
                anchors = MultiAnchorClusteringCore.selectDiverseAnchors(targetClusterFaces)
            )

            val autoPulledIds = ArrayList<Long>()
            for ((pid, pFaces) in facesByPerson) {
                if (pid == targetId) continue
                val person = personById[pid] ?: continue
                // Only auto-pull single-photo unnamed auto-assigned clusters (never override named/manual groups!)
                if (person.name != null || pFaces.size != 1) continue
                val onlyFace = pFaces.first()
                if (onlyFace.modelVersion != modelVersion) continue
                if (onlyFace.assignmentSource != FaceEntity.SOURCE_AUTO || onlyFace.isIgnored) continue
                if (targetId in constraints[onlyFace.faceId].orEmpty()) continue

                val emb = onlyFace.embedding?.let { EmbeddingCodec.decode(it) } ?: continue
                val matched = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = emb,
                    persons = listOf(targetClusterPerson),
                    blockedPersonIds = constraints[onlyFace.faceId].orEmpty(),
                    threshold = strictness.assignThreshold
                )
                if (matched == targetId) {
                    autoPulledIds.add(onlyFace.faceId)
                }
            }

            if (autoPulledIds.isNotEmpty()) {
                autoPulledIds.chunked(500).forEach { chunk ->
                    faceDao.updateFacesAssignment(chunk, targetId, FaceEntity.SOURCE_AUTO)
                }
            }
            personDao.deleteEmptyUnnamedPersons()
            MergeResult(mergedCount = toMerge.size, autoPulledCount = autoPulledIds.size)
        }
    }

    /**
     * Blocks [faceIds] from [rejectedPersonId], re-assigns them to the next best eligible cluster,
     * returns a reversible [RejectionUndoSnapshot] plus any visually similar remaining faces inside
     * [rejectedPersonId] so the user can remove them together.
     */
    suspend fun rejectFacesFromPerson(
        faceIds: List<Long>,
        rejectedPersonId: Long,
        strictness: StrictnessLevel,
        suggestSimilar: Boolean = true,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ): RejectionResult = mutex.withLock {
        withContext(Dispatchers.Default) {
            val previousStates = ArrayList<FacePreviousState>(faceIds.size)
            val rejectedEmbeddings = ArrayList<FloatArray>(faceIds.size)

            for (faceId in faceIds) {
                val existing = faceDao.getFaceById(faceId) ?: continue
                previousStates.add(
                    FacePreviousState(
                        faceId = existing.faceId,
                        previousPersonId = existing.personId,
                        previousSource = existing.assignmentSource
                    )
                )
                if (existing.modelVersion == modelVersion) {
                    existing.embedding?.let { rejectedEmbeddings.add(EmbeddingCodec.decode(it)) }
                }
                faceDao.insertNegativeConstraint(
                    NegativeConstraintEntity(faceId = faceId, blockedPersonId = rejectedPersonId)
                )
                faceDao.updateFaceAssignment(faceId, null, FaceEntity.SOURCE_AUTO)
            }

            val remainingPersons = buildClusterPersons(modelVersion)
            val constraints = faceDao.getAllNegativeConstraints()
                .groupBy({ it.faceId }, { it.blockedPersonId })
                .mapValues { it.value.toSet() }

            for (faceId in faceIds) {
                val face = faceDao.getFaceById(faceId) ?: continue
                if (face.modelVersion != modelVersion) continue
                val emb = face.embedding?.let { EmbeddingCodec.decode(it) } ?: continue
                val blocked = constraints[faceId].orEmpty()
                val match = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = emb,
                    persons = remainingPersons,
                    blockedPersonIds = blocked,
                    threshold = strictness.assignThreshold
                )
                val nextPersonId = match ?: personDao.insertPerson(PersonEntity())
                faceDao.updateFaceAssignment(faceId, nextPersonId, FaceEntity.SOURCE_AUTO)
            }

            // Look for similar wrong faces still sitting inside rejectedPersonId
            val similarCandidates = if (suggestSimilar && rejectedEmbeddings.isNotEmpty()) {
                val stillInPerson = faceDao.getFacesByPerson(rejectedPersonId)
                val byId = stillInPerson.associateBy { it.faceId }
                val clusterFaces = stillInPerson.mapNotNull { toClusterFace(it, modelVersion) }
                MultiAnchorClusteringCore.findSimilarFaces(
                    rejectedEmbeddings = rejectedEmbeddings,
                    remainingFaces = clusterFaces
                ).mapNotNull { (cf, sim) ->
                    val entity = byId[cf.faceId] ?: return@mapNotNull null
                    MultiAnchorClusteringCore.SimilarFaceCandidate(
                        faceId = entity.faceId,
                        mediaStoreId = entity.mediaStoreId,
                        similarity = sim,
                        leftNorm = entity.leftNorm,
                        topNorm = entity.topNorm,
                        rightNorm = entity.rightNorm,
                        bottomNorm = entity.bottomNorm
                    )
                }
            } else {
                emptyList()
            }

            personDao.deleteEmptyUnnamedPersons()
            RejectionResult(
                undoSnapshot = RejectionUndoSnapshot(
                    rejectedPersonId = rejectedPersonId,
                    previousStates = previousStates
                ),
                similarWrongFaces = similarCandidates
            )
        }
    }

    suspend fun undoRejection(snapshot: RejectionUndoSnapshot) = mutex.withLock {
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
        withContext(Dispatchers.Default) {
            faceDao.setFaceIgnored(faceId, true)
            personDao.deleteEmptyUnnamedPersons()
        }
    }

    suspend fun reclusterAll(
        strictness: StrictnessLevel,
        modelVersion: Int = FaceEngine.MODEL_VERSION
    ) = mutex.withLock {
        withContext(Dispatchers.Default) {
            val allFaces = faceDao.getAllActiveFaces()
            val allPersons = personDao.getAllPersons()
            val constraints = faceDao.getAllNegativeConstraints()
                .groupBy({ it.faceId }, { it.blockedPersonId })
                .mapValues { it.value.toSet() }

            val personMap = allPersons.associateBy { it.personId }.toMutableMap()
            val decoded = allFaces.mapNotNull { toClusterFace(it, modelVersion) }

            val seededByPerson = HashMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>()
            val toAssign = ArrayList<MultiAnchorClusteringCore.ClusterFace>()

            for (cf in decoded) {
                val pid = cf.personId
                val isNamedPerson = pid != null && personMap[pid]?.name != null
                if (cf.isLockedAssignment || isNamedPerson) {
                    if (pid != null) {
                        seededByPerson.getOrPut(pid) { mutableListOf() }.add(cf)
                    }
                } else {
                    toAssign.add(cf.copy(personId = null))
                }
            }

            val clusterPersons = seededByPerson.map { (pid, list) ->
                MultiAnchorClusteringCore.ClusterPerson(
                    personId = pid,
                    isNamed = personMap[pid]?.name != null,
                    anchors = MultiAnchorClusteringCore.selectDiverseAnchors(list)
                )
            }.toMutableList()

            val sortedToAssign = toAssign.sortedByDescending { it.qualityScore }
            val pendingUpdatesByPerson = HashMap<Long, MutableList<Long>>()

            for (cf in sortedToAssign) {
                val blocked = constraints[cf.faceId].orEmpty()
                val matchedId = MultiAnchorClusteringCore.findBestMatchingPerson(
                    embedding = cf.embedding,
                    persons = clusterPersons,
                    blockedPersonIds = blocked,
                    threshold = strictness.assignThreshold
                )
                val targetId = matchedId ?: run {
                    val newPid = personDao.insertPerson(PersonEntity())
                    personMap[newPid] = PersonEntity(personId = newPid)
                    newPid
                }

                pendingUpdatesByPerson.getOrPut(targetId) { mutableListOf() }.add(cf.faceId)
                val list = seededByPerson.getOrPut(targetId) { mutableListOf() }
                list.add(cf.copy(personId = targetId))
                val idx = clusterPersons.indexOfFirst { it.personId == targetId }
                val anchors = MultiAnchorClusteringCore.selectDiverseAnchors(list)
                if (idx >= 0) {
                    clusterPersons[idx] = clusterPersons[idx].copy(anchors = anchors)
                } else {
                    clusterPersons.add(
                        MultiAnchorClusteringCore.ClusterPerson(
                            personId = targetId,
                            isNamed = personMap[targetId]?.name != null,
                            anchors = anchors
                        )
                    )
                }
            }

            for ((targetId, faceIds) in pendingUpdatesByPerson) {
                faceIds.chunked(500).forEach { chunk ->
                    faceDao.updateFacesAssignment(chunk, targetId, FaceEntity.SOURCE_AUTO)
                }
            }

            mergeCloseUnnamedClusters(clusterPersons, seededByPerson, constraints, strictness.mergeThreshold)
            personDao.deleteEmptyUnnamedPersons()
        }
    }

    private suspend fun mergeCloseUnnamedClusters(
        clusterPersons: MutableList<MultiAnchorClusteringCore.ClusterPerson>,
        facesByPerson: MutableMap<Long, MutableList<MultiAnchorClusteringCore.ClusterFace>>,
        constraints: Map<Long, Set<Long>>,
        mergeThreshold: Float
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

                var bestPairSim = -1f
                for (a in currentA.anchors.take(6)) {
                    for (b in pB.anchors.take(6)) {
                        val sim = EdgeFaceEmbedder.cosineSimilarity(a.embedding, b.embedding)
                        if (sim > bestPairSim) bestPairSim = sim
                    }
                }
                if (bestPairSim >= mergeThreshold) {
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
                    activeMap[target] = MultiAnchorClusteringCore.ClusterPerson(
                        personId = target,
                        isNamed = (activeMap[target]?.isNamed == true),
                        anchors = MultiAnchorClusteringCore.selectDiverseAnchors(combined)
                    )
                    if (target == idB) break
                }
            }
        }
    }

    private suspend fun buildClusterPersons(modelVersion: Int): List<MultiAnchorClusteringCore.ClusterPerson> {
        val allPersons = personDao.getAllPersons()
        val allFaces = faceDao.getAllActiveFaces()
        val byPerson = allFaces.filter { it.personId != null && it.modelVersion == modelVersion }
            .groupBy { it.personId!! }
        return allPersons.mapNotNull { p ->
            val clusterFaces = byPerson[p.personId].orEmpty().mapNotNull { toClusterFace(it, modelVersion) }
            if (clusterFaces.isEmpty() && p.name == null) {
                null
            } else {
                MultiAnchorClusteringCore.ClusterPerson(
                    personId = p.personId,
                    isNamed = p.name != null,
                    anchors = MultiAnchorClusteringCore.selectDiverseAnchors(clusterFaces)
                )
            }
        }
    }

    private fun toClusterFace(f: FaceEntity, modelVersion: Int): MultiAnchorClusteringCore.ClusterFace? {
        if (f.modelVersion != modelVersion) return null
        val emb = f.embedding?.let { EmbeddingCodec.decode(it) } ?: return null
        return MultiAnchorClusteringCore.ClusterFace(
            faceId = f.faceId,
            embedding = emb,
            qualityScore = f.qualityScore,
            personId = f.personId,
            isLockedAssignment = f.assignmentSource != FaceEntity.SOURCE_AUTO,
            isIgnored = f.isIgnored
        )
    }

    private companion object {
        const val SQL_CHUNK_SIZE = 450
    }
}
