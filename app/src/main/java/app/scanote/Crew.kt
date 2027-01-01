package app.scanote

import android.app.ActivityManager
import android.app.Service
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import android.os.Process
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * 변환 일꾼(1064, 사용자: "한 쪽이 30초 이내로 끝나면 좋겠어", 수업 자료는 한 번에 열 쪽씩 나온다).
 * 파이썬은 한 프로세스에서 한 번에 한 가지 일만 하므로 스레드를 늘려도 빨라지지 않는다 → 일꾼마다 따로 프로세스를 둔다.
 * 덤으로, 변환하는 동안에도 글 고치기가 밀리지 않고, 변환하다 그림 처리 코드가 꺼져도 앱은 꺼지지 않는다.
 * 여기(Worker)는 일꾼 프로세스에서 돌고, 아래 Crew는 앱 프로세스에서 일을 맡기고 기다린다.
 */
open class Worker : Service() {
    class One : Worker()
    class Two : Worker()
    class Three : Worker()

    private val job = Executors.newSingleThreadExecutor()
    private val side = Executors.newSingleThreadExecutor()
    private val box = Messenger(Handler(Looper.getMainLooper()) { m ->
        when (m.what) {
            RUN -> run(m.data, m.replyTo)
            STOP -> side.execute { Pipeline.stop(this) }
            QUIT -> Process.killProcess(Process.myPid())
        }
        true
    })

    override fun onCreate() {
        super.onCreate()
        Pipeline.lane = when (this) { is One -> 1; is Two -> 2; else -> 3 }
        try { com.google.mlkit.common.MlKit.initialize(applicationContext) } catch (e: Throwable) { Log.w(Pipeline.TAG, "ML Kit 준비", e) }   // 앱 프로세스가 아니면 저절로 준비되지 않는다
        side.execute { try { Pipeline.python(this).getModule("android_main") } catch (_: Throwable) {} }
    }

    override fun onBind(intent: Intent?): IBinder = box.binder

    /** 일이 끝나 모두 손을 뗐다: 메모리를 바로 돌려준다 */
    override fun onDestroy() {
        super.onDestroy()
        Process.killProcess(Process.myPid())
    }

    private fun run(b: Bundle, to: Messenger) {
        fun send(what: Int, fill: Bundle.() -> Unit = {}) = try {
            to.send(Message.obtain(null, what).apply { data = Bundle().apply(fill) })
        } catch (_: Exception) {}
        job.execute {
            val dir = File(b.getString("dir")!!)
            val r = Pipeline.runPage(applicationContext, File(b.getString("src")!!), dir,
                { s -> send(LOG) { putString("s", s.take(4000)) } },
                { f, l -> send(PROGRESS) { putFloat("f", f); putString("l", l) } },
                { w, h -> send(SCAN) { putInt("w", w); putInt("h", h) } },
                noRectify = b.getBoolean("flat"), options = b.getString("opts"))
            // 길 수 있어 파일로 넘긴다. 변환하는 동안 문서를 지웠으면 폴더가 없다(1064: 여기서 앱이 꺼졌다)
            try { File(dir, RESULT).writeText(r.toString()) } catch (e: java.io.IOException) { Log.w(Pipeline.TAG, "결과를 쓸 곳이 없음 $dir", e) }
            send(DONE)
        }
    }

    companion object {
        const val RUN = 1; const val STOP = 2; const val QUIT = 3
        const val LOG = 11; const val PROGRESS = 12; const val SCAN = 13; const val DONE = 14
        const val RESULT = "run.json"
    }
}

/** 앱 프로세스 쪽: 일꾼을 부르고, 일을 맡기고, 멈추고, 한동안 일이 없으면 돌려보낸다 */
object Crew {
    private val types = listOf(Worker.One::class.java, Worker.Two::class.java, Worker.Three::class.java)

    /** 함께 변환할 쪽 수. 한 쪽에 메모리가 1.2GB까지 든다(1064에 잼: 성도 쪽). 0이면 일꾼을 두지 않고 앱 안에서 하나씩(메모리가 적은 기기) */
    fun size(ctx: Context): Int {
        File(ctx.cacheDir, "lanes").takeIf { it.exists() }?.let { f -> f.readText().trim().toIntOrNull()?.let { return it.coerceIn(0, types.size) } }   // 시험용
        val m = ActivityManager.MemoryInfo()
        (ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(m)
        val cores = Runtime.getRuntime().availableProcessors()
        return when {
            m.totalMem > 10_500_000_000L && cores >= 8 -> 3
            m.totalMem > 6_500_000_000L && cores >= 6 -> 2
            m.totalMem > 5_000_000_000L -> 1
            else -> 0
        }
    }

    private class Lane(val n: Int) {
        var out: Messenger? = null
        var link: ServiceConnection? = null
        @Volatile var wait: CountDownLatch? = null     // 지금 맡긴 일
        @Volatile var died = false
        var onMsg: ((Message) -> Unit)? = null
    }

    private val lanes = types.indices.map { Lane(it) }
    private val main = Handler(Looper.getMainLooper())
    private val ear = android.os.HandlerThread("crew").apply { start() }      // 일꾼의 소식을 듣는 스레드(화면을 막지 않게)
    private const val REST_MS = 90_000L

    private fun bind(app: Context, l: Lane): Boolean {
        main.removeCallbacksAndMessages(l)
        if (l.out != null) return true
        val ready = CountDownLatch(1)
        val c = object : ServiceConnection {
            override fun onServiceConnected(name: ComponentName?, b: IBinder?) { l.out = Messenger(b); ready.countDown() }
            override fun onServiceDisconnected(name: ComponentName?) { lost(app, l, this) }
            override fun onBindingDied(name: ComponentName?) { lost(app, l, this) }
            override fun onNullBinding(name: ComponentName?) { ready.countDown() }
        }
        l.link = c
        val ok = try { app.bindService(Intent(app, types[l.n]), c, Context.BIND_AUTO_CREATE or Context.BIND_IMPORTANT) } catch (_: Exception) { false }
        if (!ok || !ready.await(30, TimeUnit.SECONDS) || l.out == null) { drop(app, l); return false }
        return true
    }

    /** 일꾼 프로세스가 꺼졌다 */
    private fun lost(app: Context, l: Lane, c: ServiceConnection) {
        if (l.link !== c) return
        l.died = true
        drop(app, l)
        l.wait?.countDown()
    }

    private fun drop(app: Context, l: Lane) {
        l.link?.let { try { app.unbindService(it) } catch (_: Exception) {} }
        l.link = null; l.out = null
    }

    /** 일꾼 n에게 한 쪽을 맡기고 끝날 때까지 기다린다. 일꾼이 꺼졌으면 {"ok": false, "died": true} */
    fun run(app: Context, n: Int, src: File, dir: File, onLog: (String) -> Unit, onProgress: (Float, String) -> Unit,
            onScan: (Int, Int) -> Unit, noRectify: Boolean): JSONObject {
        val l = lanes[n]
        Pipeline.fontDirs(app); Ort.modelDir(app)          // 앱에 든 글꼴·모델은 일꾼들이 함께 풀지 않게 여기서 미리
        val res = File(dir, Worker.RESULT)
        res.delete()
        if (!bind(app, l)) return Pipeline.runPage(app, src, dir, onLog, onProgress, onScan, noRectify)     // 일꾼을 못 부르면 앱 안에서
        val done = CountDownLatch(1)
        l.died = false; l.wait = done
        val back = Messenger(Handler(ear.looper) { m ->
            if (l.wait === done) when (m.what) {
                Worker.LOG -> onLog(m.data.getString("s") ?: "")
                Worker.PROGRESS -> onProgress(m.data.getFloat("f"), m.data.getString("l") ?: "")
                Worker.SCAN -> onScan(m.data.getInt("w"), m.data.getInt("h"))
                Worker.DONE -> done.countDown()
            }
            true
        })
        try {
            l.out!!.send(Message.obtain(null, Worker.RUN).apply {
                replyTo = back
                data = Bundle().apply { putString("src", src.absolutePath); putString("dir", dir.absolutePath); putBoolean("flat", noRectify); putString("opts", Settings.options(app)) }
            })
            done.await()
        } catch (e: Exception) {
            l.died = true
        }
        l.wait = null
        main.postAtTime({ if (l.wait == null) drop(app, l) }, l, android.os.SystemClock.uptimeMillis() + REST_MS)      // 곧 다음 쪽이 올 수 있다
        val r = try { if (res.exists()) JSONObject(res.readText()) else null } catch (_: Exception) { null }
        res.delete()
        return r ?: JSONObject().put("ok", false).put("error", "변환 일꾼이 꺼짐").put("died", true)
    }

    /** 그 일꾼이 하던 쪽을 그만두게 한다. 8초 안에 안 멈추면 일꾼째 끈다(다음 쪽은 새로 켜서 한다) */
    fun stop(n: Int) {
        val l = lanes[n]
        val w = l.wait ?: return
        val o = l.out ?: return
        try { o.send(Message.obtain(null, Worker.STOP)) } catch (_: Exception) {}
        main.postDelayed({ if (l.wait === w) try { o.send(Message.obtain(null, Worker.QUIT)) } catch (_: Exception) {} }, 8000)
    }
}
