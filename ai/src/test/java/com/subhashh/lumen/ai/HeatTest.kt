package com.subhashh.lumen.ai

import android.os.PowerManager
import org.junit.Assert.assertEquals
import org.junit.Test

/** How warm the phone may be for a pass: a few photos go through, long passes wait. */
class HeatTest {
    @Test
    fun aFewPhotosOnlyStopOnAHotPhone() {
        assertEquals(PowerManager.THERMAL_STATUS_SEVERE, Heat.limit(photos = 1, videos = 0))
        assertEquals(PowerManager.THERMAL_STATUS_SEVERE, Heat.limit(photos = Heat.FewPhotos, videos = 0))
    }

    @Test
    fun longPassesAndVideosStopOnAWarmOne() {
        assertEquals(PowerManager.THERMAL_STATUS_MODERATE, Heat.limit(photos = Heat.FewPhotos + 1, videos = 0))
        assertEquals(PowerManager.THERMAL_STATUS_MODERATE, Heat.limit(photos = 0, videos = 1))
        assertEquals(PowerManager.THERMAL_STATUS_MODERATE, Heat.limit(photos = 3, videos = 1))
    }
}
