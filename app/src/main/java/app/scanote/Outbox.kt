package app.scanote

import android.app.job.JobInfo
import android.app.job.JobParameters
import android.app.job.JobScheduler
import android.app.job.JobService
import android.content.ComponentName
import android.content.Context
import android.util.Log
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.Executors

/**
 * 인식을 고치는 데 쓸 자료 보내기(1046, 사용자가 멈추자고 할 때까지): 사진 한 쪽의 변환이 끝날 때마다
 * 원래 사진·스캔본·변환본·기록을 zip 하나로 묶어 만든 사람의 PC 서버로 보낸다. 필기(ink.json)와 문서 이름은 넣지 않는다.
 *
 * 서버 주소·토큰은 저장소에 없다(PC의 scanote-server/server.properties → BuildConfig). 그 파일 없이 만든 앱
 * (GitHub에서 빌드한 것)은 [available]이 거짓이라 아무것도 보내지 않고 설정에도 스위치가 없다.
 *
 * 묶음은 files/outbox에 쌓아 두고 JobScheduler가 인터넷이 될 때 보낸다(앱을 닫아도, 꺼져 있어도 나중에 이어서).
 */
object Outbox {
    private const val JOB = 7302
    private const val MAX_BYTES = 1024L * 1024 * 1024   // 오래 인터넷이 없을 때 기기를 채우지 않게: 넘으면 오래된 것부터 버린다
    private val worker = Executors.newSingleThreadExecutor()
    private val base = BuildConfig.SERVER_URL.trimEnd('/')

    val available get() = base.isNotEmpty() && BuildConfig.SERVER_TOKEN.isNotEmpty()

    private fun dir(ctx: Context) = File(ctx.filesDir, "outbox").apply { mkdirs() }
    private fun waiting(ctx: Context) = dir(ctx).listFiles { f -> f.name.endsWith(".zip") }?.sortedBy { it.lastModified() } ?: emptyList()
    fun count(ctx: Context) = waiting(ctx).size

    /** 변환이 끝난 쪽을 보낼 줄에 넣는다. 변환 스레드에서 부른다. 여기서 난 문제로 변환이 실패로 보이면 안 되므로 다 삼킨다. */
    fun add(ctx: Context, doc: Doc, page: Page) {
        if (!available || page.kind == Page.KIND_NOTE || !Settings.sendScans(ctx)) return
        // 불러온 PDF 쪽(교과서 스캔본)도 보낸다(1063, 사용자). 200쪽짜리 책도 있으니 PC에서 다시 만들 수 있는 그림은 뺀다
        val tmp = File(dir(ctx), "${page.id}.tmp")
        try {
            Saver.zipDiag(ctx, listOf("" to page.dir(doc)), tmp, skip = setOf("ink.json", "result_compare.jpg", "result_preview.png"))
            tmp.renameTo(File(dir(ctx), "${page.id}-${System.currentTimeMillis() / 1000}.zip"))
            var sum = 0L
            for (f in waiting(ctx).reversed()) { sum += f.length(); if (sum > MAX_BYTES) f.delete() }
            // 그 사이 스위치를 껐으면 남기지 않는다
            if (!Settings.sendScans(ctx)) clear(ctx) else kick(ctx)
        } catch (e: Throwable) {
            Log.w(Pipeline.TAG, "보낼 자료 묶기 실패", e)
        } finally {
            tmp.delete()
        }
    }

    /** 앱이 꺼진 기록을 같은 길로 보낸다(1059: 폰에서만 꺼지는 문제를 PC에서 볼 길이 없었다). 문서 이름은 뺀다 */
    fun addCrash(ctx: Context, text: String) {
        if (!available || !Settings.sendScans(ctx)) return
        val app = ctx.applicationContext
        worker.execute {
            try {
                val t = text.replace(Regex("변환: .*? / 쪽"), "변환: 쪽")
                val tmp = File(dir(app), "crash.tmp")
                java.util.zip.ZipOutputStream(tmp.outputStream()).use { z ->
                    z.putNextEntry(java.util.zip.ZipEntry("crash.txt")); z.write(t.toByteArray()); z.closeEntry()
                }
                tmp.renameTo(File(dir(app), "crash-${System.currentTimeMillis() / 1000}.zip"))
                kick(app)
            } catch (e: Throwable) {
                Log.w(Pipeline.TAG, "멈춘 기록 묶기 실패", e)
            }
        }
    }

    fun clear(ctx: Context) {
        ctx.getSystemService(JobScheduler::class.java).cancel(JOB)
        waiting(ctx).forEach { it.delete() }
    }

    /** 쌓인 것이 있으면 인터넷이 될 때 보내도록 맡긴다 */
    fun kick(ctx: Context) {
        if (!available || waiting(ctx).isEmpty()) return
        try {
            ctx.getSystemService(JobScheduler::class.java).schedule(
                JobInfo.Builder(JOB, ComponentName(ctx, SendJob::class.java))
                    .setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY)
                    .setBackoffCriteria(60_000, JobInfo.BACKOFF_POLICY_EXPONENTIAL).build())
        } catch (e: Throwable) {
            Log.w(Pipeline.TAG, "보내기 예약 실패", e)
        }
    }

    /** 쌓인 것을 차례로 보낸다. 끝나면 done(다시 해야 하는지). */
    private fun drain(ctx: Context, stopped: () -> Boolean, done: (Boolean) -> Unit) = worker.execute {
        var again = false
        try {
            for (f in waiting(ctx)) {
                if (stopped()) { again = true; break }
                if (!Settings.sendScans(ctx)) break
                val code = send(f)
                Log.i(Pipeline.TAG, "자료 보내기 ${f.name} ${f.length() / 1024}KB → $code")
                when (code) {
                    200, 413 -> f.delete()                       // 받았거나, 너무 커서 다시 보내도 안 되는 것
                    410 -> { clear(ctx); break }                 // 서버에서 받기를 끔(다음 스캔 때 다시 물어보게 된다)
                    else -> { again = true; break }              // 서버가 꺼졌거나 인터넷 문제: 나중에
                }
            }
        } catch (e: Throwable) {
            Log.i(Pipeline.TAG, "자료 보내기 미룸: $e")
            again = true
        }
        done(again)
    }

    private fun send(f: File): Int {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { s -> val b = ByteArray(65536); while (true) { val n = s.read(b); if (n < 0) break; md.update(b, 0, n) } }
        val c = URL("$base/scanote/scan/${f.nameWithoutExtension}").openConnection() as HttpURLConnection
        try {
            c.requestMethod = "PUT"
            c.connectTimeout = 15000; c.readTimeout = 60000
            c.setRequestProperty("Authorization", "Bearer ${BuildConfig.SERVER_TOKEN}")
            c.setRequestProperty("X-Sha256", md.digest().joinToString("") { "%02x".format(it) })
            c.setRequestProperty("Content-Type", "application/zip")
            c.doOutput = true
            c.setFixedLengthStreamingMode(f.length())
            f.inputStream().use { s -> c.outputStream.use { s.copyTo(it, 65536) } }
            return c.responseCode
        } finally {
            c.disconnect()
        }
    }

    class SendJob : JobService() {
        @Volatile private var stop = false
        override fun onStartJob(p: JobParameters): Boolean {
            drain(applicationContext, { stop }) { again -> if (!stop) jobFinished(p, again) }
            return true
        }

        override fun onStopJob(p: JobParameters): Boolean { stop = true; return true }
    }
}
