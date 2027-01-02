package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.MediaMetadataRetriever
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import app.scanote.Ui.say
import java.io.File

/**
 * 수업 녹음(1066). 문서 폴더의 rec/<시작한 때 ms>.m4a 로 둔다. 어디에도 보내지 않는다.
 * 획마다 쓴 때(Stroke.at)가 있어서, 들을 때 그 순간까지 쓴 필기만 진하게 보이고 필기를 누르면 그때의 소리로 간다.
 */
class RecService : Service() {
    override fun onBind(i: Intent?): IBinder? = null
    override fun onStartCommand(i: Intent?, flags: Int, id: Int): Int {
        val path = i?.getStringExtra("file")
        if (path == null || rec != null) { if (rec == null) stopSelf(); return START_NOT_STICKY }
        val nm = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= 26) nm.createNotificationChannel(NotificationChannel("rec", "녹음", NotificationManager.IMPORTANCE_LOW))
        val b = if (Build.VERSION.SDK_INT >= 26) Notification.Builder(this, "rec") else @Suppress("DEPRECATION") Notification.Builder(this)
        val open = PendingIntent.getActivity(this, 1, Intent(this, DocActivity::class.java).putExtra(DocActivity.EXTRA_DOC, i.getStringExtra("doc")).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val n = b.setSmallIcon(R.drawable.ic_stat_scanote).setContentTitle("녹음하고 있어요").setContentText("다른 앱을 써도 이어져요. 멈추려면 문서를 열어 주세요").setOngoing(true).setContentIntent(open).build()
        try {
            if (Build.VERSION.SDK_INT >= 30) startForeground(77, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE) else startForeground(77, n)
            rec = (if (Build.VERSION.SDK_INT >= 31) MediaRecorder(this) else @Suppress("DEPRECATION") MediaRecorder()).apply {
                setAudioSource(MediaRecorder.AudioSource.MIC); setOutputFormat(MediaRecorder.OutputFormat.MPEG_4); setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
                setAudioChannels(1); setAudioSamplingRate(44100); setAudioEncodingBitRate(64000)
                setOutputFile(path); prepare(); start()
            }
            file = File(path); docId = i.getStringExtra("doc"); began = System.currentTimeMillis(); failed = false
        } catch (e: Throwable) {
            android.util.Log.e(Pipeline.TAG, "record", e)
            rec?.release(); rec = null; File(path).delete(); failed = true; stopSelf()
        }
        changed?.invoke()
        return START_NOT_STICKY
    }
    override fun onDestroy() { super.onDestroy(); finish(); changed?.invoke() }

    companion object {
        private var rec: MediaRecorder? = null
        var file: File? = null; private set
        var docId: String? = null; private set
        var began = 0L; private set
        var failed = false
        var changed: (() -> Unit)? = null
        val on get() = rec != null
        private fun finish() {
            val r = rec ?: return
            rec = null
            try { r.stop() } catch (_: Throwable) { file?.delete() }      // 너무 짧아 담긴 소리가 없다
            r.release()
            file?.takeIf { it.exists() }?.let { it.renameTo(File(it.parentFile, "$began.m4a")) }      // 이름 = 실제로 시작한 때
            file = null
        }
        fun stop(c: Context) { finish(); c.stopService(Intent(c, RecService::class.java)) }
    }
}

/** 문서 화면의 녹음 막대: 녹음하는 중이거나 듣는 중에만 보인다 */
class RecBar(private val a: Activity, private val doc: Doc, private val v: PageView) {
    val view: LinearLayout = Ui.row(a).apply { Ui.floating(this); setPadding(Ui.dpi(a, 8), Ui.dpi(a, 4), Ui.dpi(a, 8), Ui.dpi(a, 4)); visibility = View.GONE }
    private val main = Handler(Looper.getMainLooper())
    private val time = Ui.text(a, "0:00", 14f, bold = true).apply { setPadding(Ui.dpi(a, 6), 0, Ui.dpi(a, 6), 0); fontFeatureSettings = "tnum" }
    private var play: MediaPlayer? = null
    private var from = 0L
    private var seek: android.widget.SeekBar? = null
    private var toggle: android.widget.ImageButton? = null
    private val dir get() = File(doc.dir, "rec")
    private val here get() = RecService.on && RecService.docId == doc.id
    /** 듣는 중인가 */
    val playing get() = play != null

    private fun list() = dir.listFiles { f -> f.name.endsWith(".m4a") && f.name.removeSuffix(".m4a").toLongOrNull() != null }?.sortedByDescending { it.name } ?: emptyList()
    private fun clock(ms: Int) = (ms / 1000).let { s -> if (s >= 3600) "%d:%02d:%02d".format(s / 3600, s / 60 % 60, s % 60) else "%d:%02d".format(s / 60, s % 60) }
    private fun len(f: File) = try { MediaMetadataRetriever().let { m -> m.setDataSource(f.path); m.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)!!.toInt().also { m.release() } } } catch (_: Throwable) { 0 }
    private fun name(f: File) = java.text.SimpleDateFormat("M월 d일 H:mm", java.util.Locale.KOREAN).format(f.name.removeSuffix(".m4a").toLong())

    private val tick = object : Runnable { override fun run() {
        if (here) { time.text = clock((System.currentTimeMillis() - RecService.began).toInt()); main.postDelayed(this, 300) }
        else play?.let { p -> val t = p.currentPosition; time.text = clock(t); seek?.progress = t; v.heardTo = from + t; main.postDelayed(this, 100) }
    } }

    fun attach() { RecService.changed = { a.runOnUiThread { if (RecService.failed) { RecService.failed = false; Ui.toast(a, "녹음을 시작하지 못했어요. 다른 앱이 마이크를 쓰고 있는지 확인해 주세요") }; show() } }; show() }
    fun detach() { RecService.changed = null; main.removeCallbacks(tick); close() }

    private fun show() {
        main.removeCallbacks(tick)
        (time.parent as? LinearLayout)?.removeView(time)
        view.removeAllViews()
        when {
            here -> {
                view.addView(View(a).apply { background = Ui.round(Ui.DANGER, Ui.dp(a, 5f)) }, LinearLayout.LayoutParams(Ui.dpi(a, 10), Ui.dpi(a, 10)).apply { marginStart = Ui.dpi(a, 6); marginEnd = Ui.dpi(a, 4) })
                view.addView(time); view.addView(Ui.button(a, "녹음 멈추기", 1) { RecService.stop(a); show(); Ui.toast(a, "녹음을 저장했어요. 마이크 단추에서 들을 수 있어요") })
            }
            play != null -> {
                val p = play!!
                toggle = Ui.icon(a, if (p.isPlaying) R.drawable.ic_pause else R.drawable.ic_play_arrow, "재생·멈춤", 40) { if (p.isPlaying) p.pause() else p.start(); toggle?.setImageResource(if (p.isPlaying) R.drawable.ic_pause else R.drawable.ic_play_arrow) }
                view.addView(toggle); view.addView(time)
                seek = android.widget.SeekBar(a).apply {
                    max = p.duration; contentDescription = "들을 곳"
                    progressTintList = android.content.res.ColorStateList.valueOf(Ui.ACCENT); thumbTintList = progressTintList
                    setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                        override fun onProgressChanged(s: android.widget.SeekBar?, t: Int, user: Boolean) { if (user) p.seekTo(t) }
                        override fun onStartTrackingTouch(s: android.widget.SeekBar?) {}
                        override fun onStopTrackingTouch(s: android.widget.SeekBar?) {}
                    })
                }
                view.addView(seek, LinearLayout.LayoutParams(Ui.dpi(a, 150), -2))
                view.addView(Ui.icon(a, R.drawable.ic_close, "그만 듣기", 40) { close(); show() })
            }
        }
        view.visibility = if (here || play != null) View.VISIBLE else View.GONE
        if (view.visibility == View.VISIBLE) tick.run()
    }

    fun close() { play?.release(); play = null; seek = null; v.heardTo = 0L }

    private fun listen(f: File) {
        close(); v.clearSelection()
        try {
            play = MediaPlayer().apply { setDataSource(f.path); prepare(); setOnCompletionListener { toggle?.setImageResource(R.drawable.ic_play_arrow) }; start() }
            from = f.name.removeSuffix(".m4a").toLong(); v.heardFrom = from; v.heardEnd = from + play!!.duration
        } catch (e: Throwable) { close(); Ui.toast(a, "이 녹음은 열 수 없어요") }
        show()
    }

    /** 듣는 중에 필기를 눌렀다: 그것을 쓰던 때로 */
    fun jump(s: Stroke): Boolean {
        val p = play ?: return false
        if (s.at < from || s.at > from + p.duration) return false
        p.seekTo((s.at - from - 2000).toInt().coerceAtLeast(0)); if (!p.isPlaying) { p.start(); toggle?.setImageResource(R.drawable.ic_pause) }
        return true
    }

    fun start() {
        if (RecService.on) { Ui.toast(a, if (here) "이미 녹음하고 있어요" else "다른 문서에서 녹음하고 있어요"); return }
        if (a.checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) != android.content.pm.PackageManager.PERMISSION_GRANTED) { a.requestPermissions(arrayOf(android.Manifest.permission.RECORD_AUDIO), DocActivity.REQ_MIC); return }
        close(); dir.mkdirs()
        androidx.core.content.ContextCompat.startForegroundService(a, Intent(a, RecService::class.java).putExtra("doc", doc.id).putExtra("file", File(dir, "now.part").path))
    }

    /** 마이크 단추: 녹음이 없으면 바로 시작, 있으면 목록 */
    fun menu(anchor: View) {
        val l = list()
        if (here || l.isEmpty()) { start(); return }
        val box = Ui.col(a); val w = Ui.dpi(a, 304)
        var pw: android.widget.PopupWindow? = null
        box.addView(Ui.primary(a, R.drawable.ic_mic, "새로 녹음하기") { pw?.dismiss(); start() }, LinearLayout.LayoutParams(w, Ui.dpi(a, 46)))
        for (f in l) box.addView(Ui.press(Ui.row(a)).apply {
            setPadding(Ui.dpi(a, 8), Ui.dpi(a, 4), 0, Ui.dpi(a, 4))
            addView(Ui.col(a).apply { addView(Ui.text(a, name(f), 15f)); addView(Ui.text(a, clock(len(f)), 13f, Ui.DIM)) }, LinearLayout.LayoutParams(0, -2, 1f))
            addView(Ui.icon(a, R.drawable.ic_share, "보내기", 42) { pw?.dismiss(); Saver.shareFile(a, f, "${doc.title}_${name(f)}.m4a", "audio/mp4") })
            addView(Ui.icon(a, R.drawable.ic_delete, "지우기", 42) { AlertDialog.Builder(a).say("${name(f)} 녹음을 지울까요? 되돌릴 수 없어요.").setPositiveButton("지우기") { _, _ -> f.delete(); pw?.dismiss() }.setNegativeButton("취소", null).show() })
            contentDescription = "${name(f)} 녹음 듣기"
            setOnClickListener { pw?.dismiss(); listen(f) }
        }, LinearLayout.LayoutParams(w, -2).apply { topMargin = Ui.dpi(a, 6) })
        pw = Ui.popup(anchor, box)
    }
}
