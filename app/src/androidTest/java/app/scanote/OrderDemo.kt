package app.scanote

import android.content.Intent
import android.os.SystemClock
import android.view.InputDevice
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** 순서가 필요한 필기를 화면의 단추와 펜 손짓만으로 실제로 써 본다(steps.json을 넣었을 때만 돈다) */
@RunWith(AndroidJUnit4::class)
class OrderDemo {
    private val ins = InstrumentationRegistry.getInstrumentation()
    private val ctx = ins.targetContext
    private lateinit var act: DocActivity
    private lateinit var page: PageView

    private fun all(v: View): Sequence<View> = sequence { yield(v); if (v is ViewGroup) for (i in 0 until v.childCount) yieldAll(all(v.getChildAt(i))) }
    private fun tap(name: String) {
        ins.runOnMainSync {
            val v = all(act.window.decorView).firstOrNull { it.isShown && it.hasOnClickListeners() && (it.contentDescription?.toString() == name || (it as? TextView)?.text?.toString() == name) } ?: throw AssertionError("단추가 없다: $name")
            v.performClick()
        }
        ins.waitForIdleSync()
    }

    /** 쪽 좌표(너비 1000)의 점들을 펜으로 긋는다 */
    private fun draw(l: JSONArray) = ins.runOnMainSync {
        val a = page.toPagePoint(0f, 0f); val b = page.toPagePoint(page.width.toFloat(), page.height.toFloat()); val k = page.pageW / 1000f
        val t0 = SystemClock.uptimeMillis()
        fun send(act: Int, i: Int) {
            val q = l.getJSONArray(i)
            val x = (q.getDouble(0).toFloat() * k - a[0]) / (b[0] - a[0]) * page.width; val y = (q.getDouble(1).toFloat() * k - a[1]) / (b[1] - a[1]) * page.height
            val p = MotionEvent.PointerProperties().apply { id = 0; toolType = MotionEvent.TOOL_TYPE_STYLUS }
            val c = MotionEvent.PointerCoords().apply { this.x = x; this.y = y; pressure = if (i == 0 || i == l.length() - 1) 0.35f else 0.6f; size = 0.1f }
            val e = MotionEvent.obtain(t0, t0 + 6L * i, act, 1, arrayOf(p), arrayOf(c), 0, 0, 1f, 1f, 0, 0, InputDevice.SOURCE_STYLUS, 0)
            page.dispatchTouchEvent(e); e.recycle()
        }
        send(MotionEvent.ACTION_DOWN, 0)
        for (i in 1 until l.length()) send(MotionEvent.ACTION_MOVE, i)
        send(MotionEvent.ACTION_UP, l.length() - 1)
    }

    @Test fun cellDivision() {
        val f = File(ctx.getExternalFilesDir(null), "steps.json")
        assumeTrue(f.exists())
        val steps = JSONArray(f.readText())
        val doc = Store.create(ctx, "체세포 분열 정리"); Store.addNotePage(doc, "plain"); Store.save(doc)
        act = ins.startActivitySync(Intent(ctx, DocActivity::class.java).putExtra(DocActivity.EXTRA_DOC, doc.id).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) as DocActivity
        ins.waitForIdleSync(); Thread.sleep(1500)
        ins.runOnMainSync { page = all(act.window.decorView).filterIsInstance<PageView>().first(); page.partialErase = false; page.areaErase = false; page.penType = Stroke.TOOL_PEN }
        for (i in 0 until steps.length()) {
            val s: JSONObject = steps.getJSONObject(i)
            when (s.getString("do")) {
                "order" -> tap("순서")
                "next" -> tap("다음 모습")
                "end" -> tap("끝")
                else -> {
                    val erase = s.getString("do") == "erase"
                    ins.runOnMainSync {
                        page.tool = if (erase) PageView.TOOL_ERASER else PageView.TOOL_PEN
                        if (!erase) { page.penColor = android.graphics.Color.parseColor(s.getString("c")); page.penWidth = s.getDouble("w").toFloat() * page.pageW / 1000f }
                    }
                    val l = s.getJSONArray("s")
                    for (k in 0 until l.length()) draw(l.getJSONArray(k))
                }
            }
        }
        Thread.sleep(1500)
        val p = Tracks.load(doc.pages[0].ink(doc))
        File(ctx.getExternalFilesDir(null), "demo.txt").writeText("${doc.id} 획 ${p.strokes.size} 요소 ${p.tracks.size}: ${p.tracks.map { t -> t.looks.map { it.size } }}")
        assertEquals(listOf(5, 2, 2), p.tracks.map { it.looks.size })
    }
}
