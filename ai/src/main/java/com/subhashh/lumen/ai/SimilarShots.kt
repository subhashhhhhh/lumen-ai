package com.subhashh.lumen.ai

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/**
 * Takes of the same shot: photos from one folder, taken moments apart, that look alike. A gallery
 * can show each group as one stack.
 *
 * Told from what Smart Search already keeps, so nothing is read again. Its vectors say what a photo
 * is of, not how its pixels are arranged, so no single cutoff works. On the owner's camera roll two
 * tries at one TV screen, a second apart, were 0.80 alike (a menu had come up in between), and two
 * different pages of an exam 0.92. Hence:
 * - the closer together they were taken, the less alike they need to look ([needed]);
 * - two photos full of text ([TextStore]) whose words differ are different pages, however alike
 *   ([differentPages]).
 */
@LumenAiEngine
object SimilarShots {
    /** Photos further apart than this never go together. */
    const val MaxGapMs = 60_000L

    /** Every photo in a group is at least this alike to its first, so a group can't wander off. */
    private const val WithFirst = 0.78f
    private const val MinWords = 12
    private const val SharedWords = 0.5f
    /** Photos whose vectors are in memory at once. */
    private const val Batch = 400

    /**
     * The groups of two or more among [folders] (each one folder's photos, in any order), oldest
     * photo first in each. Null when there's no Smart Search index to tell from.
     */
    suspend fun find(context: Context, folders: Collection<List<MediaRef>>): List<List<Long>>? = withContext(Dispatchers.IO) {
        val model = ModelDownloads.installed(context) ?: return@withContext null
        val vectors = EmbeddingStore.of(context, model)
        val texts = if (OcrModel.installed(context)) TextStore.of(context) else null
        val out = ArrayList<List<Long>>()
        val waiting = ArrayList<List<MediaRef>>()
        fun settle() {
            val ids = waiting.flatMap { run -> run.map { it.id } }
            val known = vectors.photoVectors(ids)
            for (run in waiting) {
                val words = HashMap<Int, Set<String>>()
                fun wordsOf(i: Int) = words.getOrPut(i) { texts?.text(run[i].id)?.let(::words).orEmpty() }
                groups(
                    LongArray(run.size) { run[it].takenAt },
                    alike = { a, b ->
                        val x = known[run[a].id]
                        val y = known[run[b].id]
                        if (x == null || y == null) -1f else dot(x, y)
                    },
                    different = { a, b -> differentPages(wordsOf(a), wordsOf(b)) },
                ).forEach { range -> out += range.map { run[it].id } }
            }
            waiting.clear()
        }
        var held = 0
        for (folder in folders) for (run in runs(folder)) {
            ensureActive()
            waiting += run
            held += run.size
            if (held >= Batch) {
                settle()
                held = 0
            }
        }
        if (waiting.isNotEmpty()) settle()
        out
    }

    /** Photos with no more than [MaxGapMs] between one and the next: the only ones worth comparing. */
    private fun runs(photos: List<MediaRef>): List<List<MediaRef>> {
        val sorted = photos.filterNot { it.isVideo }.sortedWith(compareBy<MediaRef> { it.takenAt }.thenBy { it.id })
        val out = ArrayList<List<MediaRef>>()
        var start = 0
        for (i in 1..sorted.size) {
            if (i < sorted.size && sorted[i].takenAt - sorted[i - 1].takenAt <= MaxGapMs) continue
            if (i - start > 1) out += sorted.subList(start, i)
            start = i
        }
        return out
    }

    /**
     * Splits photos taken at [times] (in order) into groups of two or more: each photo goes with the
     * one before it, or starts over. [alike] is the likeness of two, [different] rules two out.
     */
    internal fun groups(times: LongArray, alike: (Int, Int) -> Float, different: (Int, Int) -> Boolean): List<IntRange> {
        val out = ArrayList<IntRange>()
        var first = 0
        for (i in 1..times.size) {
            val goesOn = i < times.size && times[i] - times[i - 1] <= MaxGapMs &&
                alike(i - 1, i) >= needed(times[i] - times[i - 1]) &&
                (first == i - 1 || alike(first, i) >= WithFirst) &&
                !different(i - 1, i)
            if (goesOn) continue
            if (i - first > 1) out += first until i
            first = i
        }
        return out
    }

    /** How alike two photos taken [gapMs] apart have to be. */
    internal fun needed(gapMs: Long): Float = when {
        gapMs <= 2_000 -> 0.78f
        gapMs <= 10_000 -> 0.90f
        else -> 0.93f
    }

    internal fun words(text: String): Set<String> =
        text.lowercase().split(NotWord).filterTo(HashSet()) { it.length >= 3 }

    /** Both full of words, and less than half of the shorter one's in the other. */
    internal fun differentPages(a: Set<String>, b: Set<String>): Boolean {
        if (a.size < MinWords || b.size < MinWords) return false
        return a.count { it in b } < SharedWords * minOf(a.size, b.size)
    }

    private val NotWord = Regex("[^\\p{L}\\p{N}]+")
}
