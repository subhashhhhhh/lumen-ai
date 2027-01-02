package com.subhashh.lumen.ai

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import androidx.core.app.NotificationCompat

/** The model download's progress notification, with a Cancel button. */
object DownloadNotification {
    const val Id = 4201
    private const val Channel = "downloads"

    fun build(context: Context, pack: ModelPack, done: Long, total: Long): Notification {
        val manager = context.getSystemService(NotificationManager::class.java)
        val channelName = context.getString(R.string.ai_download_channel)
        val channelDescription = context.getString(R.string.ai_download_channel_desc)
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
        val cancel = PendingIntent.getBroadcast(
            context, 0, Intent(context, CancelReceiver::class.java), PendingIntent.FLAG_IMMUTABLE,
        )
        val percent = if (total > 0) (done * 100 / total).toInt() else 0
        val packLabel = context.getString(when (pack) {
            ModelPack.Search -> R.string.ai_pack_search
            ModelPack.Text -> R.string.ai_pack_text
            ModelPack.Faces -> R.string.ai_pack_faces
            ModelPack.Subtitles -> R.string.ai_pack_subtitles
            ModelPack.Cutout -> R.string.ai_pack_cutout
        })
        return NotificationCompat.Builder(context, Channel)
            .setSmallIcon(LumenAi.host.notifications.smallIcon)
            .setContentTitle(context.getString(R.string.ai_download_title, packLabel))
            .setContentText(context.getString(R.string.ai_download_progress, done / 1_000_000, total / 1_000_000))
            .setProgress(100, percent, total == 0L)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setContentIntent(open)
            .addAction(0, context.getString(R.string.ai_download_cancel), cancel)
            .build()
    }

    fun megabytes(bytes: Long) = "%,d MB".format(bytes / 1_000_000)

    class CancelReceiver : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) = ModelDownloads.cancel(context)
    }
}
