package app.scanote

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** 폰용(arm64) 앱을 번역 에뮬레이터에서 돌려 '바로 스캔'이 꺼지는 자리를 찾는다. 꺼지면 py_fault.txt에 파이썬 줄이 남는다 */
@RunWith(AndroidJUnit4::class)
class ArmTest {
    private val inst = InstrumentationRegistry.getInstrumentation()
    private val ctx = inst.targetContext
    private val out = Pipeline.outDir(ctx)
    private fun note(s: String) { File(out, "arm.txt").appendText(s + "\n"); android.util.Log.i("scan2svg", "ARM $s") }
    private fun fault() {
        com.chaquo.python.Python.getInstance().getModule("android_main").callAttr("_fault_on", Pipeline.cacheDir(ctx).absolutePath)
    }
    private fun src(n: String) = File(ctx.cacheDir, n).also { f -> ctx.assets.open("samples/$n").use { i -> f.outputStream().use { i.copyTo(it) } } }
    private fun names() = InstrumentationRegistry.getArguments().getString("only")?.let { k -> ctx.assets.list("samples")!!.filter { it.startsWith(k) } }
        ?: ctx.assets.list("samples")!!.toList()

    @Test
    fun quick() {
        note("abi ${android.os.Build.SUPPORTED_ABIS.toList()} lib ${ctx.applicationInfo.nativeLibraryDir} " + Pipeline.versions(ctx))
        fault()
        for (n in names()) {
            val d = File(ctx.filesDir, "q_$n").apply { mkdirs() }
            note("quick start $n")
            val t = System.currentTimeMillis()
            // 앱과 같은 자리: 따로 만든 스레드
            var r: Pipeline.Quick? = null
            java.util.concurrent.Executors.newSingleThreadExecutor().submit { r = Pipeline.quickScan(ctx, src(n), d, false) }.get()
            note("quick end $n ${r?.w}x${r?.h} ${System.currentTimeMillis() - t}ms")
        }
    }

    @Test
    fun full() {
        fault()
        val n = names().first()
        note("full start $n")
        val r = Pipeline.runPage(ctx, src(n), File(ctx.filesDir, "f_$n").apply { mkdirs() }, onLog = {}, onProgress = { f, l -> note("  $f $l") })
        note("full end ok=${r.optBoolean("ok")} ${r.optString("error")}")
        // 1060: 글자 고치기와 문서(DOCX)·PDF 저장까지 폰용 앱에서 돌려 본다
        val d = File(ctx.filesDir, "f_$n")
        val js = org.json.JSONObject(File(d, "elements.json").readText()).getJSONArray("lines")
        val ed = org.json.JSONArray()
        for (i in 0 until js.length()) {
            val l = js.getJSONObject(i)
            if (!l.optBoolean("outline") && ed.length() < 4) ed.put(org.json.JSONObject().put("op", "line").put("ids", l.get("ids")).put("text", l.getString("text") + " 더함").put("right", l.get("right")))
        }
        File(d, "edits.json").writeText(ed.toString())
        note("edit start"); val e = Pipeline.applyEdits(ctx, d, ed); note("edit end ok=${e.optBoolean("ok")} ${e.toString().take(300)}")
        val py = com.chaquo.python.Python.getInstance().getModule("android_main")
        val pg = org.json.JSONObject().put("dir", d.absolutePath).put("edits", File(d, "edits.json").absolutePath)
        val f = File(out, "$n.docx")
        note("docx start")
        val w = py.callAttr("export_docx", org.json.JSONObject().put("title", "시험").put("pages", org.json.JSONArray().put(pg)).toString(), f.absolutePath, Pipeline.fontDirs(ctx), Pipeline.cacheDir(ctx).absolutePath).toString()
        note("docx end ${f.length()} ${w.take(400)}")
    }

    @Test
    fun probe() {
        fault()
        val op = InstrumentationRegistry.getArguments().getString("op")!!
        note("probe start $op")
        var r = ""
        val f = src("01_math_arch.jpg")
        java.util.concurrent.Executors.newSingleThreadExecutor().submit { r = com.chaquo.python.Python.getInstance().getModule("armprobe").callAttr("run", op, f.absolutePath).toString() }.get()
        note("probe end $op $r")
    }










    /** 일꾼 둘이 서로 다른 프로세스에서 두 쪽을 함께 바꾸고, 꺼진 일꾼은 꺼졌다고 알리는지(1064) */
    @Test
    fun crew() {
        File(ctx.cacheDir, "lanes").writeText("2")
        val t0 = System.currentTimeMillis()
        val res = java.util.concurrent.ConcurrentHashMap<Int, String>()
        val ts = listOf("05", "06").mapIndexed { k, p ->
            val n = ctx.assets.list("samples")!!.first { it.startsWith(p) }
            Thread {
                val news = java.util.concurrent.atomic.AtomicInteger()
                val r = Crew.run(ctx, k, src(n), File(ctx.filesDir, "c_$n").apply { mkdirs() }, {}, { f, l -> if (news.incrementAndGet() % 25 == 1) note("crew$k $f $l") }, { w, h -> note("crew$k scan ${w}x$h") }, false)
                res[k] = "ok=${r.optBoolean("ok")} died=${r.optBoolean("died")} news=${news.get()} ${(System.currentTimeMillis() - t0) / 1000}s ${r.optString("error").take(200)} ocr=${r.optJSONObject("stats")?.optInt("ocr_calls")}"
                note("crew$k end ${res[k]}")
            }.apply { start() }
        }
        ts.forEach { it.join() }
        // 일하던 일꾼이 꺼지면 곧바로 알린다
        val n = ctx.assets.list("samples")!!.first { it.startsWith("05") }
        Thread { Thread.sleep(20_000); Crew.stop(0) ; note("crew stop sent") }.start()
        val t1 = System.currentTimeMillis()
        val r = Crew.run(ctx, 0, src(n), File(ctx.filesDir, "c2").apply { mkdirs() }, {}, { _, _ -> }, { _, _ -> }, false)
        note("crew stopped after ${(System.currentTimeMillis() - t1) / 1000}s ok=${r.optBoolean("ok")} died=${r.optBoolean("died")} ${r.optString("error").take(120)}")
        check(res.values.all { it.startsWith("ok=true") }) { res.toString() }
        check(!r.optBoolean("ok"))
    }
}
