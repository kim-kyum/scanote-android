package app.scanote

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * 수식 모델(ONNX)을 돌리는 범용 실행기. 무엇을 넣고 꺼낼지는 파이썬(math_ocr.py)이 JSON으로 정한다.
 *  요청: {"model": "mfr_encoder", "inputs": {이름: {"file"|"data"|"ref", "shape", "dtype"}},
 *        "outputs": [{"name", "file"} | {"name", "keep": 키} | {"name", "mode": "argmax_last" | "argmax_seq"}]}
 *  응답: {"outputs": {이름: {"shape", "file"} | {"kept": true} | {"argmax": n} | {"seq": [n…], "val": [x…]}}} 또는 {"error": "..."}
 * 큰 배열은 파일(리틀 엔디언 float32/int64)로 주고받는다. "keep"한 출력은 메모리에 두고 다음 요청에서 "ref"로 쓴다
 * (수식 읽기에서 인코더 결과를 글자마다 다시 넘기지 않으려고).
 */
object Ort {
    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private val sessions = HashMap<String, OrtSession>()
    private val kept = HashMap<String, OnnxTensor>()

    /** 앱에 든 모델(assets/models)을 파일로 풀어 둔 폴더 */
    fun modelDir(ctx: Context): File {
        val dir = File(ctx.filesDir, "models").apply { mkdirs() }
        val stamp = File(dir, ".stamp")
        val version = try {
            ctx.packageManager.getPackageInfo(ctx.packageName, 0).lastUpdateTime.toString()
        } catch (e: Exception) {
            "0"
        }
        if (stamp.exists() && stamp.readText() == version) return dir   // 다른 모델이 도는 동안 기다리지 않게
        synchronized(this) {
            if (!stamp.exists() || stamp.readText() != version) {
                close()
                dir.listFiles()?.forEach { it.delete() }
                for (name in ctx.assets.list("models") ?: emptyArray()) {
                    ctx.assets.open("models/$name").use { i -> File(dir, name).outputStream().use { i.copyTo(it) } }
                }
                stamp.writeText(version)
            }
        }
        return dir
    }

    fun available(ctx: Context): Boolean = has(ctx, "mfd")

    fun has(ctx: Context, model: String): Boolean =
        (ctx.assets.list("models") ?: emptyArray()).contains("$model.onnx")

    @Synchronized
    fun close() {
        sessions.values.forEach { try { it.close() } catch (e: Exception) {} }
        sessions.clear()
        kept.values.forEach { it.close() }
        kept.clear()
    }

    private val mapLock = Any()

    private fun session(ctx: Context, name: String): OrtSession = synchronized(mapLock) { sessions.getOrPut(name) {
        val path = File(modelDir(ctx), "$name.onnx").absolutePath
        if (Chip.use(ctx, name)) try {
            return@getOrPut env.createSession(path, Chip.options(name)).also { given.add(name) }
        } catch (e: Throwable) {
            Chip.giveUp(ctx, name, "준비 못 함: $e")
        }
        env.createSession(path, plain(ctx, name))
    } }

    private val given = java.util.Collections.synchronizedSet(HashSet<String>())      // GPU·NPU로 넘긴 모델

    /** CPU로 돌리는 설정 */
    fun plain(ctx: Context, name: String): OrtSession.SessionOptions {
        val opts = OrtSession.SessionOptions()
        // 스레드가 다음 일을 기다리며 헛도는 것을 끈다: 답도 걸리는 시간도 같은데 CPU를 두 배로 썼다(1065에 잼: 47초 → 24초)
        opts.addConfigEntry("session.intra_op.allow_spinning", "0")
        opts.setIntraOpNumThreads(if (Pipeline.lane > 0 && Crew.size(ctx) > 1) 2 else 3)
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        if (name == "mfd" || name == "hand" || name == "unwarp") {   // 쪽마다 한 번만 도는 큰 모델: 쓴 메모리를 붙잡아 두지 않는다(메모리가 적은 기기에서 변환 중 앱이 꺼졌다)
            opts.setCPUArenaAllocator(false)
            opts.setMemoryPatternOptimization(false)
        }
        return opts
    }

    private fun readBuf(path: String): ByteBuffer {
        // 파일을 메모리에 옮기지 않고 그대로 비춰 쓴다(앱 메모리 한도가 작은 기기에서 손글씨 찾기가 빠졌다, 1061)
        RandomAccessFile(path, "r").use { f ->
            return f.channel.map(FileChannel.MapMode.READ_ONLY, 0, f.length()).order(ByteOrder.LITTLE_ENDIAN)
        }
    }

    private fun shapeOf(a: JSONArray) = LongArray(a.length()) { a.getLong(it) }

    private fun tensor(spec: JSONObject): OnnxTensor {
        val shape = shapeOf(spec.getJSONArray("shape"))
        val int64 = spec.optString("dtype") == "int64"
        if (spec.has("data")) {
            val d = spec.getJSONArray("data")
            return if (int64) OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(LongArray(d.length()) { d.getLong(it) }), shape)
            else OnnxTensor.createTensor(env, java.nio.FloatBuffer.wrap(FloatArray(d.length()) { d.getDouble(it).toFloat() }), shape)
        }
        val b = readBuf(spec.getString("file"))
        return if (int64) OnnxTensor.createTensor(env, b.asLongBuffer(), shape)
        else OnnxTensor.createTensor(env, b.asFloatBuffer(), shape)
    }

    private val unwarpLock = Any()

    /** 펴기 모델(빠른 스캔)은 앞 쪽의 긴 수식·글자 모델이 도는 동안에도 기다리지 않게 따로 잠근다 */
    fun run(ctx: Context, request: String): String =
        if (request.contains("\"model\": \"unwarp\"")) synchronized(unwarpLock) { exec(ctx, request) } else synchronized(this) { exec(ctx, request) }

    private fun exec(ctx: Context, request: String): String {
        val name = JSONObject(request).getString("model")
        val r = if (name in given) Chip.watched(ctx, name) { once(ctx, request) } else once(ctx, request)
        if (name !in given || !r.startsWith("{\"error\"")) return r
        // 넘긴 모델이 돌다가 말썽이 났다: CPU로 바꿔 바로 다시
        Chip.giveUp(ctx, name, r)
        synchronized(mapLock) { sessions.remove(name)?.let { try { it.close() } catch (_: Exception) {} }; given.remove(name) }
        return once(ctx, request)
    }

    private fun once(ctx: Context, request: String): String = try {
        val req = JSONObject(request)
        val sess = session(ctx, req.getString("model"))
        val ins = req.getJSONObject("inputs")
        val feeds = HashMap<String, OnnxTensor>()
        val owned = ArrayList<OnnxTensor>()
        for (k in ins.keys()) {
            val spec = ins.getJSONObject(k)
            if (spec.has("ref")) {
                feeds[k] = kept[spec.getString("ref")] ?: throw IllegalStateException("없는 참조: " + spec.getString("ref"))
            } else {
                if (spec.has("file")) Chip.keep(ctx, req.getString("model"), File(spec.getString("file")))
                val t = tensor(spec)
                owned.add(t)
                feeds[k] = t
            }
        }
        val outs = req.getJSONArray("outputs")
        val want = (0 until outs.length()).map { outs.getJSONObject(it).getString("name") }.toSet()
        val res = JSONObject()
        sess.run(feeds, want).use { r ->
            for (i in 0 until outs.length()) {
                val o = outs.getJSONObject(i)
                val name = o.getString("name")
                val t = r.get(name).get() as OnnxTensor
                val shape = t.info.shape
                val fb = t.floatBuffer
                when {
                    o.has("keep") -> {
                        val copy = java.nio.FloatBuffer.allocate(fb.remaining())
                        copy.put(fb); copy.rewind()
                        kept.remove(o.getString("keep"))?.close()
                        kept[o.getString("keep")] = OnnxTensor.createTensor(env, copy, shape)
                        res.put(name, JSONObject().put("kept", true))
                    }
                    o.optString("mode") == "argmax_last" -> {
                        val v = shape[shape.size - 1].toInt()
                        val start = fb.remaining() - v
                        var best = 0
                        var bv = Float.NEGATIVE_INFINITY
                        for (j in 0 until v) {
                            val x = fb.get(start + j)
                            if (x > bv) { bv = x; best = j }
                        }
                        res.put(name, JSONObject().put("argmax", best))
                    }
                    o.optString("mode") == "topk_seq" -> {  // 칸마다 1~8순위 번호와 값: 1순위가 틀린 글자의 정답은 대개 2~4순위에 있다(1060)
                        val v = shape[shape.size - 1].toInt()
                        val n = fb.remaining() / v
                        val row = FloatArray(v)
                        val k = minOf(8, v)
                        val top = IntArray(k)
                        val seq = JSONArray()
                        val value = JSONArray()
                        for (s in 0 until n) {
                            fb.get(row)
                            var m = 0
                            for (j in 0 until v) {
                                if (m == k && row[j] <= row[top[k - 1]]) continue
                                var q = if (m < k) m++ else k - 1
                                while (q > 0 && row[top[q - 1]] < row[j]) { top[q] = top[q - 1]; q-- }
                                top[q] = j
                            }
                            for (q in 0 until k) { seq.put(top[q]); value.put(row[top[q]].toDouble()) }
                        }
                        res.put(name, JSONObject().put("seq", seq).put("val", value).put("k", k))
                    }
                    o.optString("mode") == "argmax_seq" -> {  // 칸마다 으뜸 번호와 값(글자 읽기): 큰 배열을 파일로 넘기지 않게
                        val v = shape[shape.size - 1].toInt()
                        val n = fb.remaining() / v
                        val row = FloatArray(v)
                        val seq = JSONArray()
                        val value = JSONArray()
                        for (s in 0 until n) {
                            fb.get(row)
                            var best = 0
                            for (j in 1 until v) if (row[j] > row[best]) best = j
                            seq.put(best)
                            value.put(row[best].toDouble())
                        }
                        res.put(name, JSONObject().put("seq", seq).put("val", value))
                    }
                    else -> {
                        val bytes = fb.remaining() * 4L          // 쓸 때도 앱 메모리에 옮기지 않는다
                        RandomAccessFile(o.getString("file"), "rw").use { f ->
                            f.setLength(bytes)
                            if (bytes > 0) f.channel.map(FileChannel.MapMode.READ_WRITE, 0, bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().put(fb)
                        }
                        res.put(name, JSONObject().put("shape", JSONArray(shape.toList())).put("file", o.getString("file")))
                    }
                }
            }
        }
        owned.forEach { it.close() }
        JSONObject().put("outputs", res).toString()
    } catch (e: Throwable) {
        android.util.Log.e(Pipeline.TAG, "ort failed", e)
        JSONObject().put("error", e.toString()).toString()
    }
}
