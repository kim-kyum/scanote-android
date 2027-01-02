package app.scanote

import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.RectF
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import org.json.JSONArray
import java.io.File

/** 자주 쓰는 필기 모음(1066): 올가미로 고른 필기를 모아 두었다가 어느 문서에나 꺼내 붙인다. 앱 전체에서 하나 */
object Stamps {
    private const val MOST = 60
    private fun file(c: Context) = File(c.filesDir, "stamps.json")

    fun all(c: Context): MutableList<List<Stroke>> = try {
        val a = JSONArray(file(c).takeIf { it.exists() }?.readText() ?: "[]")
        MutableList(a.length()) { i -> a.getJSONArray(i).let { l -> List(l.length()) { Stroke.fromJson(l.getJSONObject(it)) } } }
    } catch (_: Exception) { mutableListOf() }

    private fun save(c: Context, l: List<List<Stroke>>) {
        val t = File(c.filesDir, "stamps.json.tmp")
        t.writeText(JSONArray().apply { for (s in l) put(JSONArray().apply { for (q in s) put(q.toJson()) }) }.toString())
        t.renameTo(file(c))
    }

    fun add(c: Context, l: List<Stroke>): Boolean {
        if (l.isEmpty()) return false
        save(c, (listOf(l) + all(c)).take(MOST)); return true
    }

    fun bounds(l: List<Stroke>): RectF {
        val r = RectF()
        for ((i, s) in l.withIndex()) {
            var x0 = 1e9f; var y0 = 1e9f; var x1 = -1e9f; var y1 = -1e9f
            for (k in 0 until s.n) { val x = s.pts[3 * k]; val y = s.pts[3 * k + 1]; x0 = minOf(x0, x); x1 = maxOf(x1, x); y0 = minOf(y0, y); y1 = maxOf(y1, y) }
            val q = RectF(x0, y0, x1, y1).apply { inset(-s.width / 2, -s.width / 2) }
            if (i == 0) r.set(q) else r.union(q)
        }
        return r
    }

    private class Cell(ctx: Context, val l: List<Stroke>) : View(ctx) {
        private val b = bounds(l)
        override fun onDraw(c: Canvas) {
            val p = Ui.dp(context, 8f)
            val k = minOf((width - 2 * p) / maxOf(1f, b.width()), (height - 2 * p) / maxOf(1f, b.height()), Ui.dp(context, 1f))
            c.translate(width / 2f - b.centerX() * k, height / 2f - b.centerY() * k); c.scale(k, k)
            for (s in l) Ink.draw(c, s)
        }
    }

    /** 모음 상자: 누르면 보고 있는 자리 가운데에 붙고, 길게 누르면 뺀다 */
    fun show(a: Activity, anchor: View, put: (List<Stroke>) -> Unit) {
        var pw: android.widget.PopupWindow? = null
        val box = Ui.col(a)
        fun build() {
            box.removeAllViews()
            val l = all(a); val w = Ui.dpi(a, 304)
            box.addView(Ui.row(a).apply {
                setPadding(Ui.dpi(a, 4), Ui.dpi(a, 4), Ui.dpi(a, 4), Ui.dpi(a, 8))
                addView(Ui.text(a, "모아 둔 필기", 15f, bold = true), Ui.lp(0, -2, 1f))
                if (l.isNotEmpty()) addView(Ui.text(a, "길게 누르면 빼요", 11f, Ui.DIM))
            }, LinearLayout.LayoutParams(w, -2))
            if (l.isEmpty()) box.addView(Ui.text(a, "올가미로 필기를 고른 뒤 '모아 두기'를 누르면 여기에 쌓여요", 14f, Ui.DIM).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 4), Ui.dpi(a, 4), Ui.dpi(a, 12)) }, LinearLayout.LayoutParams(w, -2))
            for ((r, chunk) in l.chunked(3).withIndex()) box.addView(Ui.row(a).apply {
                for ((k, s) in chunk.withIndex()) addView(Ui.press(Cell(a, s)).apply {
                    background = Ui.round(0xFFFFFFFF.toInt(), Ui.dp(a, 12f), Ui.LINE, Ui.dpi(a, 1)); contentDescription = "모아 둔 필기 ${r * 3 + k + 1}"
                    setOnClickListener { pw?.dismiss(); put(s) }
                    setOnLongClickListener { save(a, all(a).also { if (r * 3 + k < it.size) it.removeAt(r * 3 + k) }); Ui.toast(a, "모음에서 뺐어요"); build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) }; true }
                }, LinearLayout.LayoutParams(0, Ui.dpi(a, 84), 1f).apply { val q = Ui.dpi(a, 3); setMargins(q, q, q, q) })
                repeat(3 - chunk.size) { addView(View(a), LinearLayout.LayoutParams(0, 1, 1f).apply { val q = Ui.dpi(a, 3); setMargins(q, q, q, q) }) }
            }, LinearLayout.LayoutParams(w, -2))
        }
        build()
        pw = Ui.popup(anchor, box)
    }
}
