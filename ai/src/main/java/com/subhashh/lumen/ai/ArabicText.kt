package com.subhashh.lumen.ai

/**
 * Visual-to-logical order for a line the Arabic recognizer read left to right.
 *
 * The recognizer returns the glyphs in the order they sit in the picture. Copy and search need
 * logical order. Reverse the line, then put each Latin/digit run back in its own left-to-right
 * order: `SAR 297.88`, dates and English words stay intact inside an Arabic sentence.
 *
 * This is a small heuristic for Arabic-dominant lines, not a full Unicode bidi implementation:
 * Arabic diacritics, parentheses and LTR-dominant lines with a little Arabic can still be
 * imperfect. It covers the text found in screenshots, receipts and chat images.
 */
internal object ArabicText {

    /** Indices of [text] in logical order; the identity when [text] has no Arabic. */
    fun logicalOrder(text: String): IntArray {
        val n = text.length
        if (text.none { it in '\u0600'..'\u06FF' }) return IntArray(n) { it }

        // Visual order to logical: start by reversing every character.
        val order = IntArray(n) { n - 1 - it }

        // A number or Latin word reads left-to-right either way; reverse it back as a run.
        var i = 0
        while (i < n) {
            if (!isLeftToRight(text[order[i]])) {
                i++
                continue
            }
            var j = i
            var word = false
            while (j < n && isLeftToRight(text[order[j]])) {
                if (text[order[j]].isLetterOrDigit()) word = true
                j++
            }
            if (word) reverse(order, i, j)
            i = j
        }
        return order
    }

    private fun reverse(order: IntArray, from: Int, to: Int) {
        var a = from
        var b = to - 1
        while (a < b) {
            val t = order[a]
            order[a] = order[b]
            order[b] = t
            a++
            b--
        }
    }

    /** Characters that keep their own left-to-right order inside an Arabic line. */
    private fun isLeftToRight(c: Char) =
        c in 'A'..'Z' || c in 'a'..'z' || c.isDigit() || c in ".:/-+%,"
}
