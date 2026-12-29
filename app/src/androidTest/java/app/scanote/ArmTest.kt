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
}
