package app.scanote

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import android.os.Process
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.EnumSet
import kotlin.math.abs

/**
 * 인식 모델을 GPU·NPU에 넘기기(1065, 사용자: "CPU를 과도하게 많이 사용한다는데, GPU로 넘길 수 있는 부분이 있으면 최대한 넘겨").
 * 폰마다 드라이버가 달라 되는지·빠른지·답이 맞는지 미리 알 수 없다 → 변환이 없을 때 따로 둔 프로세스에서 같은 그림으로 CPU와 겨뤄 보고,
 * 답이 같고 CPU를 절반 아래로 쓸 때만 넘긴다. 시험하다 드라이버 때문에 꺼져도 앱은 그대로이고, 그 모델은 CPU로 한다.
 */
object Chip {
    /** 입력 크기가 늘 같은 큰 모델들: 세로·가로와, 모델 파일에 이름만 적힌 크기 */
    private class Size(val h: Long, val w: Long, vararg val names: Pair<String, Long>)
    private val sizes = mapOf(
        "mfd" to Size(768, 768, "batch" to 1, "height" to 768, "width" to 768),
        "mfr_encoder" to Size(384, 384, "batch_size" to 1, "num_channels" to 3, "height" to 384, "width" to 384),
        "unwarp" to Size(712, 488, "DynamicDimension.0" to 1, "DynamicDimension.1" to 712, "DynamicDimension.2" to 488))
    private const val TRIES = 3

    private fun dir(ctx: Context) = File(ctx.filesDir, "chip").apply { mkdirs() }
    private fun note(ctx: Context, name: String) = File(dir(ctx), "$name.json")
    private fun sample(ctx: Context, name: String) = File(dir(ctx), "$name.bin")
    private fun trying(ctx: Context, name: String) = File(dir(ctx), "$name.trying")

    /** 폰의 시스템이나 앱이 바뀌면 다시 겨룬다 */
    private fun stamp(ctx: Context) = Build.FINGERPRINT + "|" + try { ctx.packageManager.getPackageInfo(ctx.packageName, 0).lastUpdateTime } catch (_: Exception) { 0L }

    private fun verdict(ctx: Context, name: String): JSONObject? = try {
        JSONObject(note(ctx, name).readText()).takeIf { it.optString("stamp") == stamp(ctx) }
    } catch (_: Exception) { null }

    private fun able(name: String) = name in sizes && Build.VERSION.SDK_INT >= 29      // 그 아래에서는 CPU를 빼 달라고 할 수 없다

    fun use(ctx: Context, name: String): Boolean {
        if (!able(name) || verdict(ctx, name)?.optBoolean("use") != true) return false
        // 넘겨 돌리다 꺼진 프로세스의 표가 남아 있으면 그만 넘긴다
        val dead = dir(ctx).listFiles { f -> f.name.startsWith("$name.") && f.name.endsWith(".live") }.orEmpty()
            .filter { !File("/proc/" + it.name.removePrefix("$name.").removeSuffix(".live")).exists() }
        if (dead.isEmpty()) return true
        dead.forEach { it.delete() }
        giveUp(ctx, name, "돌리다 꺼짐")
        return false
    }

    /** 넘긴 모델이 도는 동안만 표를 둔다 */
    fun <T> watched(ctx: Context, name: String, run: () -> T): T {
        val f = File(dir(ctx), "$name.${Process.myPid()}.live")
        try { f.writeText("") } catch (_: Exception) {}
        return try { run() } finally { f.delete() }
    }

    /** 넘기는 설정 */
    fun options(name: String): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        addConfigEntry("session.intra_op.allow_spinning", "0")
        setIntraOpNumThreads(2)
        sizes[name]?.names?.forEach { (k, v) -> setSymbolicDimensionValue(k, v) }
        addNnapi(EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.CPU_DISABLED))
    }

    /** 쓰다가 문제가 났다: 이 모델은 CPU로 */
    fun giveUp(ctx: Context, name: String, why: String) {
        try { note(ctx, name).writeText(JSONObject().put("stamp", stamp(ctx)).put("use", false).put("why", why.take(200)).toString()) } catch (_: Exception) {}
    }

    /** 겨룰 때 쓸 그림으로, 실제 변환에 들어온 것을 하나 남겨 둔다 */
    fun keep(ctx: Context, name: String, input: File) {
        if (!able(name) || verdict(ctx, name) != null || sample(ctx, name).exists()) return
        try {
            val part = File(dir(ctx), "$name.${Process.myPid()}.part")
            input.copyTo(part, true)
            part.renameTo(sample(ctx, name))
        } catch (_: Exception) {}
    }

    /** 변환이 모두 끝나 쉬는 때에 부른다. 아직 겨루지 않은 모델이 있으면 시험 프로세스를 켠다 */
    fun rest(ctx: Context) {
        if (sizes.keys.none { able(it) && verdict(ctx, it) == null && sample(ctx, it).exists() }) return
        try { ctx.startService(Intent(ctx, ChipTest::class.java)) } catch (_: Exception) {}      // 앱이 뒤에 있으면 다음에
    }

    /** 진단에 적을 한 줄씩 */
    fun report(ctx: Context): String = sizes.keys.joinToString("") { n ->
        val v = verdict(ctx, n)
        if (v == null) "$n: 아직 겨루지 않음\n" else "$n: ${if (v.optBoolean("use")) "넘김" else "CPU"} ${v.apply { remove("stamp") }}\n"
    }

    /** 설정에 보여 줄 말(사용자: "GPU가 하고 있다는 것을 어떻게 확인할 수 있는 거지?"): 같은 그림으로 잰 CPU가 일한 시간을 그대로 */
    fun lines(ctx: Context): String {
        if (Build.VERSION.SDK_INT < 29) return "이 안드로이드 버전에서는 CPU로만 계산해요"
        val s = { v: JSONObject, k: String -> "%.1f초".format(java.util.Locale.US, v.optDouble(k, 0.0) / 1000) }
        return listOf("unwarp" to "종이 펴기", "mfd" to "수식 찾기", "mfr_encoder" to "수식 읽기").joinToString("\n") { (n, t) ->
            val v = verdict(ctx, n)
            "$t: " + when {
                v == null -> "아직 재지 않았어요"
                v.optBoolean("use") -> "넘겼어요. CPU가 일한 시간 ${s(v, "cpu")} → ${s(v, "gpu_cpu")}"
                v.has("cpu") && !v.optBoolean("same") -> "CPU로 해요. 넘기면 답이 달라져요"
                v.has("cpu") -> "CPU로 해요. 넘겨도 이득이 없어요(${s(v, "cpu")} → ${s(v, "gpu_cpu")})"
                else -> "CPU로 해요. 이 기기에서는 넘길 수 없어요"
            }
        }
    }

    /** 시험 프로세스에서: 하나씩 겨뤄 적는다 */
    fun test(ctx: Context) {
        for (name in sizes.keys) {
            val f = sample(ctx, name)
            if (!able(name) || verdict(ctx, name) != null || !f.exists()) continue
            val t = trying(ctx, name)
            if (t.exists()) {                                  // 지난번에 이 모델을 시험하다 프로세스가 꺼졌다
                giveUp(ctx, name, "시험하다 꺼짐")
                t.delete(); f.delete()
                continue
            }
            val o = try {
                t.writeText("1")
                race(ctx, name, f)
            } catch (e: Throwable) {
                JSONObject().put("use", false).put("why", e.toString().take(200))
            }
            note(ctx, name).writeText(o.put("stamp", stamp(ctx)).toString())
            Log.i(Pipeline.TAG, "chip $name $o")
            t.delete(); f.delete()
        }
    }

    private class Score(val out: FloatArray, val wall: Double, val cpu: Double, val ready: Double)

    private fun race(ctx: Context, name: String, input: File): JSONObject {
        val path = File(Ort.modelDir(ctx), "$name.onnx").absolutePath
        val a = lap(path, Ort.plain(ctx, name), input, name)
        val b = lap(path, options(name), input, name)
        var far = 0.0; var top = 1e-6; var sum = 0.0
        for (i in a.out.indices) {
            val d = abs(a.out[i] - b.out[i]).toDouble()
            far = maxOf(far, d); sum += d; top = maxOf(top, abs(a.out[i]).toDouble())
        }
        val same = a.out.size == b.out.size && b.out.all { it.isFinite() } && far / top < 0.03 && sum / a.out.size / top < 0.003
        val good = same && b.cpu < 0.5 * a.cpu && b.wall < 1.3 * a.wall && b.ready < 6000
        return JSONObject().put("use", good).put("same", same).put("off", "%.5f".format(java.util.Locale.US, far / top))
            .put("ms", a.wall.toInt()).put("gpu_ms", b.wall.toInt()).put("cpu", a.cpu.toInt()).put("gpu_cpu", b.cpu.toInt()).put("ready", b.ready.toInt())
    }

    private fun lap(path: String, opts: OrtSession.SessionOptions, input: File, name: String): Score {
        val env = OrtEnvironment.getEnvironment()
        val s0 = System.nanoTime()
        env.createSession(path, opts).use { s ->
            val key = s.inputNames.first()
            RandomAccessFile(input, "r").use { f ->
                val z = sizes[name]!!
                val shape = longArrayOf(1, 3, z.h, z.w)
                val buf = f.channel.map(FileChannel.MapMode.READ_ONLY, 0, f.length()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                OnnxTensor.createTensor(env, buf, shape).use { x ->
                    fun once(): FloatArray = s.run(mapOf(key to x)).use { r -> val b = (r.get(0) as OnnxTensor).floatBuffer; FloatArray(b.remaining()).also { b.get(it) } }
                    var out = once()                           // 처음 한 번은 준비가 섞인다
                    val ready = (System.nanoTime() - s0) / 1e6
                    val t = System.nanoTime(); val c = Process.getElapsedCpuTime()
                    repeat(TRIES) { out = once() }
                    return Score(out, (System.nanoTime() - t) / 1e6 / TRIES, (Process.getElapsedCpuTime() - c).toDouble() / TRIES, ready)
                }
            }
        }
    }
}

/** 겨루기만 하는 프로세스(:chip). 끝나면 스스로 꺼진다 */
class ChipTest : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (!busy) {
            busy = true
            Thread {
                try { Chip.test(applicationContext) } catch (e: Throwable) { Log.w(Pipeline.TAG, "chip", e) }
                stopSelf()
                Process.killProcess(Process.myPid())
            }.apply { priority = Thread.MIN_PRIORITY }.start()
        }
        return START_NOT_STICKY
    }

    private var busy = false
}
