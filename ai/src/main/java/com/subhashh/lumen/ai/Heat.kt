package com.subhashh.lumen.ai

import android.content.Context
import android.os.PowerManager

/**
 * Whether the phone is too warm to go on with a pass over [photos] photos and [videos] videos.
 * Asked before a model is loaded (loading one is work too) and again before every item.
 */
internal class Heat(private val context: Context, photos: Int, videos: Int) {
    private val power = context.getSystemService(PowerManager::class.java)
    private val limit = limit(photos, videos)

    fun tooHot(): Boolean {
        val hot = power.currentThermalStatus >= limit
        if (hot) SmartIndex.waitToCool(context, limit) else SmartIndex.cooled()
        return hot
    }

    companion object {
        /** So few photos are done in seconds: a warm phone needn't hold them back. */
        const val FewPhotos = 20

        /** The thermal status a pass stops at. A long one leaves a warm phone alone; none runs on a hot one. */
        fun limit(photos: Int, videos: Int): Int =
            if (videos == 0 && photos <= FewPhotos) PowerManager.THERMAL_STATUS_SEVERE else PowerManager.THERMAL_STATUS_MODERATE
    }
}
