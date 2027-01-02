package app.scanote

import android.app.Activity
import android.app.ActivityManager
import android.app.AlertDialog
import android.app.ApplicationExitInfo
import android.content.Context
import android.content.Intent
import android.os.Build
import android.util.Log
import com.chaquo.python.android.PyApplication
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import app.scanote.Ui.say

/**
 * 앱 전체. 앱이 멈추면(자바·코틀린 예외) 그 내용을 파일로 남겨 두고, 다음에 열 때 보여 준다.
 * 파이썬·그림 라이브러리 같은 네이티브 코드에서 멈춘 경우는 안드로이드 11+가 남기는 종료 기록(ApplicationExitInfo)으로 알린다.
 */
class App : PyApplication() {
    override fun onCreate() {
        super.onCreate()
        Press.everywhere(this)
        Notes.init(this)
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            try {
                CrashLog.write(this, t, e)
            } catch (_: Throwable) {
            }
            prev?.uncaughtException(t, e)
        }
    }
}

object CrashLog {
    private fun file(ctx: Context) = if (Pipeline.lane > 0) crewFile(ctx) else File(ctx.filesDir, "crash.txt")
    private fun crewFile(ctx: Context) = File(ctx.filesDir, "crash_w.txt")      // 변환 일꾼 프로세스의 것
    private fun doingFile(ctx: Context) = File(ctx.filesDir, "doing.txt")
    private fun pyFault(ctx: Context) = File(File(ctx.cacheDir, "scan2svg"), "py_fault.txt")

    /** 지금 하는 일을 파일에 적어 둔다(네이티브 오류로 앱이 갑자기 죽어도 다음 실행 때 알 수 있게). null이면 지운다. */
    fun mark(ctx: Context, what: String?) {
        try {
            if (what == null) doingFile(ctx).delete()
            else doingFile(ctx).writeText("${stamp(System.currentTimeMillis())}  $what")
        } catch (_: Exception) {
        }
    }
    private fun prefs(ctx: Context) = ctx.getSharedPreferences("crash", Context.MODE_PRIVATE)

    /** 지금 하던 일(변환 중인 쪽 등). 멈춘 기록에 함께 적는다. */
    @Volatile var context: String = ""

    fun write(ctx: Context, t: Thread, e: Throwable) {
        val sw = StringWriter()
        e.printStackTrace(PrintWriter(sw))
        val head = "${stamp(System.currentTimeMillis())}  스레드 ${t.name}\n" + info(ctx) +
            (if (context.isNotEmpty()) "하던 일: $context\n" else "")
        file(ctx).writeText(head + "\n" + sw.toString().take(30000))
    }

    private fun stamp(ms: Long) = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.KOREA).format(Date(ms))

    private fun info(ctx: Context): String {
        val v = try {
            ctx.packageManager.getPackageInfo(ctx.packageName, 0).versionName
        } catch (_: Exception) {
            "?"
        }
        return "앱 $v · ${Build.MANUFACTURER} ${Build.MODEL} · Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})\n"
    }

    /** 지난번 실행이 비정상으로 끝났으면 그 기록(없으면 null). 한 번 읽으면 지운다. */
    fun takePending(ctx: Context): String? {
        val parts = mutableListOf<String>()
        val crew = mutableListOf<String>()      // 변환 일꾼이 꺼진 기록: 앱은 꺼지지 않았고 그 쪽은 다시 했으므로 화면에 알리지 않고 자료로만 보낸다
        val f = file(ctx)
        if (f.exists()) {
            parts += f.readText()
            f.delete()
        }
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                val am = ctx.getSystemService(ActivityManager::class.java)
                val seen = prefs(ctx).getLong("exit_seen", 0L)
                val list = am.getHistoricalProcessExitReasons(ctx.packageName, 0, 5)
                val newest = list.maxOfOrNull { it.timestamp } ?: 0L
                for (x in list.filter { it.timestamp > seen }.sortedBy { it.timestamp }) {
                    val why = when (x.reason) {
                        ApplicationExitInfo.REASON_CRASH -> if (parts.isNotEmpty()) null else "앱 오류로 종료"
                        ApplicationExitInfo.REASON_CRASH_NATIVE -> "네이티브 코드 오류로 종료(파이썬·그림 처리 쪽)"
                        ApplicationExitInfo.REASON_ANR -> "앱이 응답하지 않아 종료"
                        // 뒤에 있던 앱을 안드로이드가 정리한 것은 오류가 아니다. 쓰는 중이거나 변환하던 때만 적는다
                        ApplicationExitInfo.REASON_LOW_MEMORY -> if (x.importance <= ActivityManager.RunningAppProcessInfo.IMPORTANCE_VISIBLE) "기기 메모리가 모자라 종료" else null
                        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "자원을 너무 많이 써서 종료"
                        ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "앱 시작 실패"
                        else -> null
                    } ?: continue
                    var extra = ""
                    if (x.reason == ApplicationExitInfo.REASON_CRASH_NATIVE && Build.VERSION.SDK_INT >= 31) {
                        extra = try { x.traceInputStream?.use { val b = it.readBytes(); crashFrames(b).ifEmpty { nativeFrames(b) } } ?: "" } catch (_: Exception) { "" }
                    }
                    val to = if (':' in x.processName) crew else parts
                    to += "${stamp(x.timestamp)}  $why\n" + info(ctx) +
                        "기록: ${x.description ?: "-"} (상태 ${x.status}, 메모리 ${x.pss / 1024}MB, 중요도 ${x.importance})" +
                        (if (extra.isNotEmpty()) "\n$extra" else "")
                }
                if (newest > seen) prefs(ctx).edit().putLong("exit_seen", newest).apply()
            } catch (e: Exception) {
                Log.w(Pipeline.TAG, "exit info", e)
            }
        }
        if (parts.isNotEmpty()) {
            doingFile(ctx).takeIf { it.exists() }?.let { parts += "멈출 때 하던 일: " + it.readText(); it.delete() }
            Engine.quickMark(ctx).takeIf { it.exists() }?.let { parts += "멈출 때 하던 일: " + it.readText() }   // 지우기는 Engine.resume이
            pyFault(ctx).takeIf { it.exists() && it.length() > 0 }?.let {
                parts += "파이썬 위치:\n" + it.readText().take(6000)
                it.writeText("")
            }
        }
        crewFile(ctx).takeIf { it.exists() }?.let { crew += it.readText(); it.delete() }
        if (crew.isNotEmpty()) {
            for (n in 1..3) File(File(ctx.cacheDir, "scan2svg/w$n"), "py_fault.txt").takeIf { it.exists() && it.length() > 0 }?.let { crew += "일꾼 $n 파이썬 위치:\n" + it.readText().take(4000); it.writeText("") }
            Outbox.addCrash(ctx, crew.joinToString("\n\n"))
        }
        if (parts.isEmpty()) return null
        val txt = parts.joinToString("\n\n")
        Outbox.addCrash(ctx, txt)
        return txt
    }

    /** 네이티브 멈춤 기록(tombstone, protobuf)에서 꺼진 스레드의 이름·신호·호출 자리만 꺼낸다 */
    private fun crashFrames(b: ByteArray): String {
        class R(val a: ByteArray, var p: Int, val end: Int) {
            fun varint(): Long { var r = 0L; var s = 0; while (p < end) { val c = a[p++].toInt(); r = r or ((c and 0x7F).toLong() shl s); if (c >= 0) break; s += 7 }; return r }
            /** 칸마다 (번호, 값 또는 0, 속 내용 또는 null) */
            fun each(f: (Int, Long, R?) -> Unit) {
                while (p < end) {
                    val t = varint().toInt()
                    when (t and 7) {
                        0 -> f(t shr 3, varint(), null)
                        1 -> { p += 8 }
                        5 -> { p += 4 }
                        2 -> { val n = varint().toInt(); if (n < 0 || p + n > end) return; val q = R(a, p, p + n); p += n; f(t shr 3, 0, q) }
                        else -> return
                    }
                }
            }
            fun str() = String(a, p, end - p, Charsets.UTF_8)
        }
        var tid = 0L; var sig = ""; var abort = ""
        val threads = HashMap<Long, R>()
        R(b, 0, b.size).each { n, v, r ->
            when (n) {
                6 -> tid = v
                10 -> r?.each { k, x, q -> when (k) { 2 -> sig += q?.str() ?: ""; 4 -> sig += " " + (q?.str() ?: ""); 9 -> sig += " 주소 0x" + java.lang.Long.toHexString(x) } }
                14 -> abort = r?.str() ?: ""
                16 -> { var id = 0L; var th: R? = null; r?.each { k, x, q -> if (k == 1) id = x else if (k == 2) th = q }; th?.let { threads[id] = it } }
            }
        }
        val th = threads[tid] ?: return ""
        val o = StringBuilder()
        var name = ""; var i = 0
        th.each { n, _, r ->
            if (n == 2) name = r?.str() ?: ""
            if (n == 4 && r != null && i < 40) {
                var pc = 0L; var fn = ""; var off = 0L; var file = ""
                r.each { k, x, q -> when (k) { 1 -> pc = x; 4 -> fn = q?.str() ?: ""; 5 -> off = x; 6 -> file = q?.str() ?: "" } }
                o.append("  #%02d %s+0x%x %s\n".format(i++, file.substringAfterLast('/'), pc, if (fn.isEmpty()) "" else "$fn+$off"))
            }
        }
        return "꺼진 스레드 $name · $sig ${abort.take(300)}\n$o"
    }

    /** 네이티브 멈춤 기록(tombstone, protobuf)에서 읽을 수 있는 라이브러리·함수 이름만 뽑는다 */
    private fun nativeFrames(b: ByteArray): String {
        val runs = mutableListOf<String>()
        val sb = StringBuilder()
        for (x in b) {
            val c = x.toInt() and 0xFF
            if (c in 0x20..0x7E) sb.append(c.toChar()) else {
                if (sb.length >= 5) runs += sb.toString()
                sb.setLength(0)
            }
        }
        val keep = runs.filter { it.contains(".so") || it.startsWith("SIG") || it.contains("Abort") || it.contains("abort") ||
            it.contains("::") || it.startsWith("_Z") || it.contains("Fatal") }
        return keep.distinct().take(30).joinToString("\n") { "  " + it.take(160) }
    }

    /** 지난번에 멈춘 기록이 있으면 알려 주고, 복사·공유할 수 있게 한다. */
    fun showIfAny(a: Activity) {
        val txt = takePending(a) ?: return
        AlertDialog.Builder(a)
            .setTitle("지난번에 앱이 갑자기 꺼졌어요")
            .say("문서와 필기는 그대로 있어요. 같은 일이 되풀이되면 오류 기록을 보내 주세요.")
            .setNeutralButton("기록 보내기") { _, _ ->
                a.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain")
                    .putExtra(Intent.EXTRA_TEXT, txt), "오류 기록 보내기"))
            }
            .setNegativeButton("닫기", null)
            .show()
    }
}
