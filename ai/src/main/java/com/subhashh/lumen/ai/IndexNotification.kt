package com.subhashh.lumen.ai

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import androidx.work.ForegroundInfo

/**
 * A quiet progress notification while Smart Search works through a backlog: faces first, then
 * vectors, then text. Gone when the pass finishes; one that stops early (unplugged, too warm, Android's
 * 10-minute job limit) clears itself a few minutes after its last update unless the next run
 * picks it up. A backlog run also uses it as its foreground service's notification ([foreground]).
 * Its Pause button pauses indexing for an hour ([SmartIndex.pause]).
 */
object IndexNotification {
    private const val Id = 4202
    private const val Channel = "indexing"
    private const val ClearAfterMs = 3 * 60_000L
    private const val EveryMs = 1_000L
    private var lastShown = 0L

    enum class Pass(val title: String) {
        Vectors("Indexing photos and videos"),
        Text("Reading text in photos and videos"),
        Faces("Finding faces in photos and videos");

        internal val titleRes: Int
            get() = when (this) {
                Vectors -> R.string.ai_index_vectors
                Text -> R.string.ai_index_text
                Faces -> R.string.ai_index_faces
            }
    }

    /**
     * For a backlog run as a foreground service: Android keeps it running past the 10-minute job limit
     * (and lists Lumen under Active apps). Media processing on Android 15+, data sync before. The
     * passes update the same notification.
     */
    fun foreground(context: Context): ForegroundInfo {
        val type = if (Build.VERSION.SDK_INT >= 35) ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING else ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        return ForegroundInfo(Id, build(context, context.getString(R.string.ai_smart_features), context.getString(R.string.ai_index_ready), null), type)
    }

    fun update(context: Context, pass: Pass, done: Int, total: Int) {
        val manager = context.getSystemService(NotificationManager::class.java)
        if (done >= total) {
            manager.cancel(Id)
            return
        }
        // Once a second at most: a photo without text takes ~0.5 s.
        val now = SystemClock.elapsedRealtime()
        if (now - lastShown < EveryMs) return
        lastShown = now
        manager.notify(Id, build(context, context.getString(pass.titleRes), context.getString(R.string.ai_index_progress, done, total), done to total))
    }

    private fun build(context: Context, title: String, text: String, progress: Pair<Int, Int>?): Notification {
        val manager = context.getSystemService(NotificationManager::class.java)
        val channelName = context.getString(R.string.ai_index_channel)
        val channelDescription = context.getString(R.string.ai_index_channel_desc)
        val channel = manager.getNotificationChannel(Channel)
        if (channel == null || channel.name != channelName || channel.description != channelDescription) {
            manager.createNotificationChannel(
                (channel ?: NotificationChannel(Channel, channelName, NotificationManager.IMPORTANCE_LOW)).apply {
                    name = channelName
                    description = channelDescription
                },
            )
        }
        val open = LumenAi.host.notifications.contentIntent(context)
        return NotificationCompat.Builder(context, Channel)
            .setSmallIcon(LumenAi.host.notifications.smallIcon)
            .setContentTitle(title)
            .setContentText(text)
            .apply { if (progress != null) setProgress(progress.second, progress.first, false) }
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setTimeoutAfter(ClearAfterMs)
            .setContentIntent(open)
            // Where people are when the phone feels slow: pause right there.
            .addAction(0, context.getString(R.string.ai_index_pause), PendingIntent.getBroadcast(context, 0, Intent(context, PauseReceiver::class.java), PendingIntent.FLAG_IMMUTABLE))
            .build()
    }

    class PauseReceiver : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) =
            SmartIndex.pause(context, System.currentTimeMillis() + 60 * 60_000L)
    }

    fun cancel(context: Context) = context.getSystemService(NotificationManager::class.java).cancel(Id)
}
