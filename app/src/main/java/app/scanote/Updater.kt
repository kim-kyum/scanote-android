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
import android.net.ConnectivityManager
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.provider.Settings as SysSettings
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.Executors
import app.scanote.Ui.say

/**
 * 앱 안 업데이트(1048, 일정 앱과 같은 PC 서버): 서버에 더 새 버전이 있으면 문서함 위에 알리고, 누르면 받아서
 * 안드로이드 설치 화면으로 넘긴다. APK 안에 서버 토큰이 있어 토큰이 있어야 받을 수 있는 서버에서만 준다.
 * 파일이 240MB쯤이라 끊기면 받은 데부터 이어 받고, 다 받으면 SHA-256으로 온전한지 본다.
 * 받는 일은 [UpdateService]가 지킨다(1066, 사용자: "업데이트도 백그라운드로"): 앱을 나가거나 화면을 꺼도 이어 받고, 다 받으면 알림을 눌러 설치한다.
 * 안드로이드가 설치는 사람이 눌러야 하게 막아 두었고, 변환하는 중에 갈아 끼우면 변환이 끊기므로 저절로 설치하지는 않는다.
 * 서버 주소 없이 만든 앱(GitHub 빌드)은 [Outbox.available]이 거짓이라 아무것도 하지 않는다.
 */
object Updater {
    data class Info(val code: Int, val name: String, val size: Long, val sha: String)

    private val base = BuildConfig.SERVER_URL.trimEnd('/')
    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())

    /** 더 새 버전(없으면 null) */
    var info: Info? = null; private set
    /** 받는 중이면 0~100, 아니면 -1 */
    @Volatile var percent = -1; private set
    /** 받은 몫 0~1. 바를 부드럽게 채우려고 퍼센트보다 잘게 센다 */
    @Volatile var frac = 0f; private set
    /** 끊겨서 기다리는 중이면 그 까닭 */
    @Volatile private var waiting: String? = null
    /** 모바일 데이터로 받아도 된다고 한 적이 있는가(이번 받기 동안) */
    @Volatile private var metered = false
    /** 문서함이 앞에 있으면 그 화면 */
    var front: Activity? = null
    /** 알림을 눌러 들어왔다: 확인이 끝나는 대로 [start] */
    var go = false
    const val EXTRA_GO = "update_go"
    private var file: File? = null
    private var failed = false
    private var checkedAt = 0L
    private var waitPermission = false

    /** 상태가 바뀌면 부른다(문서함이 떠 있는 동안만) */
    var onChange: (() -> Unit)? = null

    val available get() = Outbox.available
    val label get() = when {
        percent >= 0 -> "$percent%"
        file != null -> "설치"
        failed -> "이어 받기"
        else -> "업데이트"
    }

    /** 문서함 띠에 적을 글 */
    val line: String get() {
        val i = info ?: return ""
        val all = i.size / 1_000_000
        return if (percent < 0) "새 버전 ${i.code} (${all}MB)" else waiting ?: "새 버전 ${i.code} 받는 중 (${(frac * all).toInt()}/${all}MB)"
    }

    /** 깔린 버전. BuildConfig.VERSION_CODE는 상수라 코틀린이 쓰는 곳마다 값을 박아 넣어, 번호만 바꿔 지으면 옛 번호가 남는다
     *  (1061을 깔아도 1060이라며 계속 업데이트하라고 했다). 그래서 폰에 깔린 것을 직접 읽는다 */
    @Suppress("DEPRECATION")
    fun installed(ctx: Context): Int = ctx.packageManager.getPackageInfo(ctx.packageName, 0).versionCode

    private fun dir(ctx: Context) = File(ctx.cacheDir, "updates").apply { mkdirs() }

    private fun open(path: String) = (URL(base + path).openConnection() as HttpURLConnection).apply {
        connectTimeout = 10000; readTimeout = 60000
        setRequestProperty("Authorization", "Bearer ${BuildConfig.SERVER_TOKEN}")
        setRequestProperty("Accept-Encoding", "identity")
    }

    /** 새 버전이 있는지 묻는다. 저절로 볼 때는 30분에 한 번만. done: true 있음, false 최신, null 서버에 못 닿음 */
    fun check(ctx: Context, force: Boolean = false, done: (Boolean?) -> Unit = {}) {
        val now = System.currentTimeMillis()
        if (!available || !force && now - checkedAt < 30 * 60_000L) return
        if (percent >= 0) return done(true)   // 이미 받는 중
        checkedAt = now
        val app = ctx.applicationContext
        worker.execute {
            val r: Pair<Boolean?, Info?> = try {
                val c = open("/scanote/app")
                try {
                    if (c.responseCode != 200) null to null
                    else {
                        val o = JSONObject(c.inputStream.bufferedReader().use { it.readText() })
                        val i = Info(o.getInt("versionCode"), o.getString("versionName"), o.getLong("size"), o.getString("sha256"))
                        if (i.code > installed(app)) true to i else false to null
                    }
                } finally { c.disconnect() }
            } catch (e: Exception) {
                Log.i(Pipeline.TAG, "업데이트 확인 못 함: $e")
                null to null
            }
            // 이미 깔린 버전이나 옛 버전의 받은 파일은 지운다
            if (r.first != null) dir(app).listFiles()?.forEach { if (r.second == null || !it.name.startsWith("scanote-${r.second!!.code}.")) it.delete() }
            main.post {
                if (r.first == null) checkedAt = 0L   // 못 닿았으면 다음에 열 때 다시
                else {
                    if (info?.code != r.second?.code) { file = null; failed = false }
                    info = r.second
                    // 다 받아 두고 앱을 껐다 켠 경우: 검사까지 끝나야 .apk 이름이 되므로 그대로 쓴다
                    r.second?.let { i -> if (file == null) file = File(dir(app), "scanote-${i.code}.apk").takeIf { it.length() == i.size } }
                }
                onChange?.invoke(); done(r.first)
            }
        }
    }

    /** 단추를 눌렀을 때: 받아 둔 것이 있으면 설치, 없으면 받고 나서 설치 */
    fun start(a: Activity) {
        val i = info ?: return
        if (percent >= 0) return
        val ready = file
        if (ready != null && ready.exists()) return install(a, ready)
        file = null
        val go = { ok: Boolean -> metered = ok; download(a, i) }
        val cm = a.getSystemService(ConnectivityManager::class.java)
        val left = i.size - File(dir(a), "scanote-${i.code}.part").length()
        if (cm.isActiveNetworkMetered && left > 5_000_000)
            AlertDialog.Builder(a).setTitle("모바일 데이터로 받을까요?").say("${left / 1_000_000}MB를 받아야 해요. 와이파이에서 받으면 데이터가 들지 않아요.")
                .setPositiveButton("받기") { _, _ -> go(true) }.setNegativeButton("나중에", null).show()
        else go(cm.isActiveNetworkMetered)
    }

    private fun download(a: Activity, i: Info) {
        val app = a.applicationContext
        val had0 = File(dir(app), "scanote-${i.code}.part").length()
        frac = (had0.toFloat() / i.size).coerceIn(0f, 1f); percent = (frac * 100).toInt(); failed = false; waiting = null
        UpdateService.on(app)
        onChange?.invoke()
        worker.execute {
            var err: String? = null
            val f = File(dir(app), "scanote-${i.code}.apk")
            try {
                val part = File(dir(app), "scanote-${i.code}.part")
                if (dir(app).usableSpace < i.size - part.length() + 50_000_000) throw IOException("저장 공간이 모자라요")
                var tries = 0
                while (part.length() < i.size) {
                    val had = part.length()
                    try {
                        // 와이파이로 받기 시작했는데 밖에 나가 모바일 데이터로 바뀌었으면, 말없이 데이터를 쓰지 않고 기다린다
                        if (!metered && app.getSystemService(ConnectivityManager::class.java).isActiveNetworkMetered) throw NoWifi()
                        fetch(app, i, part)
                    } catch (e: IOException) {
                        Log.i(Pipeline.TAG, "업데이트 받다 끊김 ${part.length()}/${i.size}: $e")
                        tries = if (part.length() > had) 0 else tries + 1   // 조금이라도 더 받았으면 계속 이어 간다
                        if (tries >= 10) throw e
                        main.post { waiting = if (e is NoWifi) "와이파이를 기다려요" else if (tries >= 2) "인터넷을 기다려요" else null; told(app) }
                        Thread.sleep(minOf(30, 2 shl tries) * 1000L)      // 와이파이가 바뀌는 사이는 몇 초, 길게는 모두 4분쯤 기다린다
                    }
                }
                if (sha(part) != i.sha) { part.delete(); throw IOException("받은 파일이 온전하지 않아 지웠어요") }
                if (!part.renameTo(f)) throw IOException("받은 파일을 옮기지 못했어요")
            } catch (e: Exception) {
                Log.w(Pipeline.TAG, "업데이트 받기 실패", e)
                err = e.message ?: e.toString()
            }
            main.post {
                percent = -1; waiting = null
                val now = front?.takeIf { !it.isDestroyed && !it.isFinishing }
                if (err != null) failed = true else file = f
                UpdateService.off(app)
                onChange?.invoke()
                // 문서함을 보고 있을 때만 바로 설치 화면. 다른 일을 하는 중이면 알림만 남긴다
                if (now == null) UpdateService.done(app, i.code, err == null)
                else if (err == null) install(now, f)
                else Ui.toast(app, "새 버전을 받지 못했어요. 잠시 뒤 다시 해 보세요")
            }
        }
    }

    private class NoWifi : IOException("와이파이가 아님")

    /** 띠와 알림을 고친다(화면 스레드에서) */
    private fun told(ctx: Context) { onChange?.invoke(); UpdateService.say(ctx) }

    private fun fetch(app: Context, i: Info, part: File) {
        val cm = app.getSystemService(ConnectivityManager::class.java)
        val from = part.length()
        val c = open("/scanote/app/${i.code}.apk")
        try {
            if (from > 0) c.setRequestProperty("Range", "bytes=$from-")
            val code = c.responseCode
            if (code == 200 && from > 0) part.delete()   // 이어 받기를 모르는 서버: 처음부터
            else if (code != 200 && code != 206) throw IOException("서버 오류 $code")
            var got = part.length()
            c.inputStream.use { inp ->
                FileOutputStream(part, true).use { out ->
                    val buf = ByteArray(128 * 1024)
                    while (true) {
                        val n = inp.read(buf); if (n < 0) break
                        out.write(buf, 0, n); got += n
                        val f = (got.toFloat() / i.size).coerceIn(0f, 1f)
                        if (f - frac >= 0.003f || f < frac || f == 1f || waiting != null) {
                            frac = f
                            main.post { if (percent >= 0) { percent = (f * 100).toInt(); waiting = null; told(app) } }
                            if (!metered && cm.isActiveNetworkMetered) throw NoWifi()
                        }
                    }
                }
            }
            if (got < i.size) throw IOException("중간에 끊김")
        } finally { c.disconnect() }
    }

    private fun sha(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { s -> val b = ByteArray(128 * 1024); while (true) { val n = s.read(b); if (n < 0) break; md.update(b, 0, n) } }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun canInstall(a: Activity) = Build.VERSION.SDK_INT < 26 || a.packageManager.canRequestPackageInstalls()

    private fun install(a: Activity, f: File) {
        UpdateService.clear(a)
        if (!canInstall(a)) {
            AlertDialog.Builder(a).setTitle("설치 허용 한 번만")
                .say("다음 화면에서 '이 출처 허용'을 켜고 돌아오면 바로 설치돼요.")
                .setPositiveButton("허용하러 가기") { _, _ ->
                    waitPermission = true
                    try {
                        a.startActivity(Intent(SysSettings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:${a.packageName}")))
                    } catch (e: Exception) { waitPermission = false; Ui.toast(a, "설정 화면을 열지 못했어요") }
                }.setNegativeButton("나중에", null).show()
            return
        }
        try {
            a.startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(Ui.uriFor(a, f), "application/vnd.android.package-archive")
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK))
        } catch (e: Exception) {
            Ui.toast(a, "설치 화면을 열지 못했어요")
        }
    }

    /** 설치 허용을 켜고 돌아왔으면 이어서 설치 */
    fun resume(a: Activity) {
        val f = file
        if (waitPermission) { waitPermission = false; if (f != null && f.exists() && canInstall(a)) return install(a, f) }
        if (go) {                                     // 알림을 눌러 들어왔다. 앱이 꺼졌다 켜졌으면 무엇을 받아 두었는지부터 확인한다
            go = false
            UpdateService.clear(a)
            if (info != null && file?.exists() == true) return start(a)
            return check(a, force = true) { r -> if (r == true && front === a) start(a) }
        }
        check(a)
    }
}

/** 새 버전을 받는 동안 켜 두는 포그라운드 서비스: 앱을 나가거나 화면을 꺼도 프로세스가 얼지 않게 하고, 알림에 얼마나 받았는지 보여 준다 */
class UpdateService : Service() {
    private var wake: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        try {
            if (Build.VERSION.SDK_INT >= 29) startForeground(ID, going(this), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
            else startForeground(ID, going(this))
        } catch (_: Throwable) {
            stopSelf(); return START_NOT_STICKY
        }
        running = true
        if (wake == null) wake = (getSystemService(POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "scanote:update").apply { setReferenceCounted(false); acquire(60 * 60 * 1000L) }
        if (Updater.percent < 0) stopSelf()          // 켜지는 사이에 벌써 끝났다
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        running = false
        try { wake?.release() } catch (_: Throwable) {}
        wake = null
        super.onDestroy()
    }

    companion object {
        private const val ID = 7302
        private const val DONE = 7303
        private const val CH = "update"
        private const val CH_DONE = "update_done"
        @Volatile private var running = false
        private var shown = ""

        private fun nm(c: Context) = c.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager

        private fun base(c: Context, ch: String, name: String, level: Int, install: Boolean): Notification.Builder {
            if (Build.VERSION.SDK_INT >= 26 && nm(c).getNotificationChannel(ch) == null) nm(c).createNotificationChannel(NotificationChannel(ch, name, level))
            val to = Intent(c, LibraryActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            if (install) to.putExtra(Updater.EXTRA_GO, true)
            val tap = PendingIntent.getActivity(c, if (install) DONE else ID, to, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
            val b = if (Build.VERSION.SDK_INT >= 26) Notification.Builder(c, ch) else @Suppress("DEPRECATION") Notification.Builder(c)
            return b.setSmallIcon(R.drawable.ic_stat_scanote).setContentIntent(tap).setOnlyAlertOnce(true)
        }

        private fun going(c: Context) = base(c, CH, "앱 업데이트 받기", NotificationManager.IMPORTANCE_LOW, false)
            .setContentTitle(Updater.line).setContentText("${Updater.percent.coerceAtLeast(0)}%")
            .setProgress(1000, (Updater.frac * 1000).toInt(), false).setOngoing(true).build()

        /** 받기 시작: 단추를 누른 때라 앱이 앞에 있다(뒤에서는 서비스를 새로 켤 수 없다) */
        fun on(c: Context) {
            clear(c)
            try { androidx.core.content.ContextCompat.startForegroundService(c, Intent(c, UpdateService::class.java)) } catch (_: Throwable) {}
        }

        /** 알림은 1%마다만 고친다. 더 잦으면 안드로이드가 버린다 */
        fun say(c: Context) {
            val now = "${Updater.percent} ${if (Updater.line.contains("기다려요")) Updater.line else ""}"
            if (!running || Updater.percent < 0 || now == shown) return
            shown = now
            nm(c).notify(ID, going(c))
        }

        fun off(c: Context) { shown = ""; if (running) c.stopService(Intent(c, UpdateService::class.java)) }

        fun done(c: Context, code: Int, ok: Boolean) {
            val b = base(c, CH_DONE, "앱 업데이트 알림", NotificationManager.IMPORTANCE_DEFAULT, true).setAutoCancel(true)
                .setContentTitle(if (ok) "새 버전을 다 받았어요 ($code)" else "새 버전을 다 받지 못했어요")
                .setContentText(if (ok) "눌러서 설치해요" else "눌러서 이어 받아요")
            try { nm(c).notify(DONE, b.build()) } catch (_: Throwable) {}
        }

        fun clear(c: Context) = nm(c).cancel(DONE)
    }
}
