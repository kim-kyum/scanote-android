package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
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
        val go = { download(a, i) }
        val cm = a.getSystemService(ConnectivityManager::class.java)
        val left = i.size - File(dir(a), "scanote-${i.code}.part").length()
        if (cm.isActiveNetworkMetered && left > 5_000_000)
            AlertDialog.Builder(a).setTitle("모바일 데이터로 받을까요?").say("${left / 1_000_000}MB를 받아야 해요. 와이파이에서 받으면 데이터가 들지 않아요.")
                .setPositiveButton("받기") { _, _ -> go() }.setNegativeButton("나중에", null).show()
        else go()
    }

    private fun download(a: Activity, i: Info) {
        val app = a.applicationContext
        val act = java.lang.ref.WeakReference(a)
        percent = 0; failed = false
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
                        fetch(i, part)
                    } catch (e: IOException) {
                        Log.i(Pipeline.TAG, "업데이트 받다 끊김 ${part.length()}/${i.size}: $e")
                        tries = if (part.length() > had) 0 else tries + 1   // 조금이라도 더 받았으면 계속 이어 간다
                        if (tries >= 3) throw IOException("인터넷이 끊겨 다 받지 못했어요")
                        Thread.sleep(2000)
                    }
                }
                if (sha(part) != i.sha) { part.delete(); throw IOException("받은 파일이 온전하지 않아 지웠어요") }
                if (!part.renameTo(f)) throw IOException("받은 파일을 옮기지 못했어요")
            } catch (e: Exception) {
                Log.w(Pipeline.TAG, "업데이트 받기 실패", e)
                err = e.message ?: e.toString()
            }
            main.post {
                percent = -1
                val now = act.get()?.takeIf { !it.isDestroyed && !it.isFinishing }
                if (err != null) { failed = true; Ui.toast(app, "새 버전을 받지 못했어요. 잠시 뒤 다시 해 보세요") } else file = f
                onChange?.invoke()
                if (err == null && now != null && onChange != null) install(now, f)   // 문서함을 보고 있을 때만 바로 설치 화면
            }
        }
    }

    private fun fetch(i: Info, part: File) {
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
                        val p = (got * 100 / i.size).toInt().coerceIn(0, 100)
                        if (p != percent) main.post { if (percent >= 0) { percent = p; onChange?.invoke() } }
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
        check(a)
    }
}
