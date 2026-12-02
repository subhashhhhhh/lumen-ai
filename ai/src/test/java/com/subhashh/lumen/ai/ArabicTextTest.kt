package com.subhashh.lumen.ai

import org.junit.Assert.assertEquals
import org.junit.Test

class ArabicTextTest {
    private fun logical(text: String) = ArabicText.logicalOrder(text).joinToString("") { text[it].toString() }

    @Test
    fun pureArabicLineIsReversed() {
        assertEquals("البيان", logical("نايبلا"))
        assertEquals("ذهب السعودية", logical("ةيدوعسلا بهذ"))
    }

    @Test
    fun digitsKeepTheirOrderInsideArabic() {
        assertEquals("رمز التحقق للدخول هو 146", logical("146 وه لوخدلل ققحتلا زمر"))
        assertEquals("التاريخ 2026-11-20", logical("2026-11-20 خيراتلا"))
    }

    @Test
    fun latinAndAmountsKeepTheirOrder() {
        assertEquals(
            "شراءPOS- ب297.88 SAR منSHAWA..",
            logical("SHAWA..نم SAR 297.88ب POS-ءارش"),
        )
    }

    @Test
    fun arabicIndicDigitsAreUnchanged() {
        assertEquals("٤٩٢٦", logical("٤٩٢٦"))
    }

    @Test
    fun textWithoutArabicIsUnchanged() {
        assertEquals("Gold.Sa 2026-11-20", logical("Gold.Sa 2026-11-20"))
    }
}
