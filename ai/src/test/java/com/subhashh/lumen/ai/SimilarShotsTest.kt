package com.subhashh.lumen.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Which photos go together as takes of one shot. Plain JVM; the numbers are from the owner's camera roll. */
@OptIn(LumenAiEngine::class)
class SimilarShotsTest {
    private fun groups(times: List<Long>, alike: Float, different: Boolean = false) =
        SimilarShots.groups(times.toLongArray(), { _, _ -> alike }, { _, _ -> different })

    @Test
    fun aSecondTryRightAwayNeedsLessLikeness() {
        // The TV screen, a menu over it in the second: 0.795 alike, a second apart.
        assertEquals(listOf(0..1), groups(listOf(0, 1_000), 0.795f))
        assertTrue(groups(listOf(0, 8_000), 0.795f).isEmpty())
        assertTrue(groups(listOf(0, 30_000), 0.92f).isEmpty())
        assertEquals(listOf(0..1), groups(listOf(0, 30_000), 0.96f))
    }

    @Test
    fun farApartNeverGoTogether() {
        assertTrue(groups(listOf(0, 60_001), 1f).isEmpty())
    }

    @Test
    fun anotherSceneStartsAnotherGroup() {
        val scene = intArrayOf(0, 0, 1, 1, 1, 2)
        val got = SimilarShots.groups(LongArray(6) { it * 1_000L }, { a, b -> if (scene[a] == scene[b]) 0.95f else 0.5f }, { _, _ -> false })
        assertEquals(listOf(0..1, 2..4), got)
    }

    @Test
    fun aGroupStaysLikeItsFirstPhoto() {
        // Each like the one before, but panning away from where it began.
        val got = SimilarShots.groups(LongArray(6) { it * 1_000L }, { a, b -> 1f - 0.1f * (b - a) }, { _, _ -> false })
        assertEquals(listOf(0..2, 3..5), got)
    }

    @Test
    fun differentPagesStayApartAndTheSamePageDoesnt() {
        val page = (1..40).map { "word$it" }.toSet()
        val next = (30..70).map { "word$it" }.toSet()
        val again = (1..34).map { "word$it" }.toSet() + setOf("w0rd35", "wordd36")
        assertTrue(SimilarShots.differentPages(page, next))
        assertFalse(SimilarShots.differentPages(page, again))
        // A few words (a sign, a menu on a TV) say nothing.
        assertFalse(SimilarShots.differentPages(setOf("nyc", "larpers"), setOf("nyc", "larpers", "hawkeye", "hide", "seek")))
        assertTrue(groups(listOf(0, 5_000), 0.92f, different = true).isEmpty())
    }

    @Test
    fun onePhotoOrNoneMakesNoGroup() {
        assertTrue(groups(emptyList(), 1f).isEmpty())
        assertTrue(groups(listOf(0), 1f).isEmpty())
    }
}
