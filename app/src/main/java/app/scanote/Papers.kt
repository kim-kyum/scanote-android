package app.scanote

import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PathMeasure
import android.graphics.Typeface
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout

/** 빈 노트의 속지(1066). 무늬는 한 군데([paint])서만 정하고 화면·작은 그림·내보내기(SVG)가 함께 쓴다 */
object Papers {
    val ALL = listOf("lined" to "줄 노트", "grid" to "모눈", "dot" to "점", "plain" to "무지", "cornell" to "코넬 노트", "wrong" to "오답 노트",
        "vocab" to "단어장", "music" to "오선지", "week" to "주간 계획")

    interface Out {
        fun line(x0: Float, y0: Float, x1: Float, y1: Float, color: Int, w: Float)
        fun dot(x: Float, y: Float, r: Float, color: Int)
        fun text(s: String, x: Float, y: Float, size: Float, color: Int)
    }

    private const val THIN = 0xFFD5DEE9.toInt()
    private const val RULE = 0xFFB9C7D8.toInt()
    private const val EDGE = 0xFF8FA3B8.toInt()
    private const val WORD = 0xFF7F90A3.toInt()

    fun paint(kind: String, w: Float, h: Float, o: Out) {
        val s = Store.PAPER_STEP
        fun rule(x0: Float, x1: Float, from: Float, to: Float, gap: Float = s) { var y = from; while (y <= to + 0.5f) { o.line(x0, y, x1, y, RULE, 2f); y += gap } }
        fun box(x0: Float, y0: Float, x1: Float, y1: Float) { o.line(x0, y0, x1, y0, EDGE, 3f); o.line(x0, y1, x1, y1, EDGE, 3f); o.line(x0, y0, x0, y1, EDGE, 3f); o.line(x1, y0, x1, y1, EDGE, 3f) }
        /** 이름을 적는 칸: 작은 이름표와 밑줄 */
        fun field(t: String, x0: Float, x1: Float, y: Float) { o.text(t, x0, y - 14f, 32f, WORD); o.line(x0 + 32f * t.length + 20f, y, x1, y, RULE, 2f) }
        val m = s * 1.5f
        when (kind) {
            "lined" -> rule(m, w - m, s * 3, h - s - 1)
            "grid" -> {
                var y = s; while (y < h) { o.line(0f, y, w, y, THIN, 1.5f); y += s }
                var x = s; while (x < w) { o.line(x, 0f, x, h, THIN, 1.5f); x += s }
            }
            "dot" -> { var y = s; while (y < h) { var x = s; while (x < w) { o.dot(x, y, 2.6f, 0xFFA9B6C6.toInt()); x += s }; y += s } }
            "cornell" -> {
                val top = s * 3; val cue = w * 0.3f; val low = top + s * 26
                field("제목", m, w * 0.66f, top - s * 0.5f); field("날짜", w * 0.7f, w - m, top - s * 0.5f)
                rule(cue, w - m, top + s, low - s)
                rule(m, w - m, low + s * 1.6f, h - s)
                o.line(m, top, w - m, top, EDGE, 3f); o.line(m, low, w - m, low, EDGE, 3f); o.line(cue, top, cue, low, EDGE, 3f)
                o.text("핵심", m, top + 46f, 32f, WORD); o.text("정리", m, low + 46f, 32f, WORD)
            }
            "wrong" -> {
                val top = s * 2.6f; val mid = w / 2; val a = top + s * 12; val b = a + s * 14; val c = h - s
                field("과목", m, w * 0.36f, top - s * 0.5f); field("단원", w * 0.4f, w * 0.68f, top - s * 0.5f); field("날짜", w * 0.72f, w - m, top - s * 0.5f)
                box(m, top, w - m, c); o.line(m, a, w - m, a, EDGE, 3f); o.line(m, b, w - m, b, EDGE, 3f); o.line(mid, a, mid, b, EDGE, 3f)
                for ((t, x, y) in listOf(Triple("문제", m, top), Triple("내 풀이", m, a), Triple("바른 풀이", mid, a), Triple("틀린 까닭", m, b))) o.text(t, x + 20f, y + 46f, 32f, WORD)
                rule(m + 20f, w - m - 20f, b + s * 1.8f, c - s * 0.5f)
            }
            "vocab" -> {
                val top = s * 2.4f; val g = s * 1.2f; val n = ((h - s - top) / g).toInt(); val end = top + n * g; val mid = w / 2; val gap = s * 0.35f
                for ((x0, x1) in listOf(m to mid - gap, mid + gap to w - m)) {
                    val k = x0 + (x1 - x0) * 0.42f
                    o.text("낱말", x0 + 12f, top - 18f, 32f, WORD); o.text("뜻", k + 16f, top - 18f, 32f, WORD)
                    rule(x0, x1, top + g, end, g)
                    o.line(x0, top, x1, top, EDGE, 3f); o.line(k, top, k, end, EDGE, 2f)
                }
            }
            "music" -> {
                val gap = 24f; var y = s * 3
                while (y + 4 * gap < h - s) { for (i in 0..4) o.line(m, y + i * gap, w - m, y + i * gap, EDGE, 2f); y += gap * 4 + 102f }
            }
            "week" -> {
                val top = s * 2.6f; val row = (h - s - top) / 7; val k = m + s * 1.6f
                field("이번 주 목표", m, w - m, top - s * 0.6f)
                for ((i, d) in listOf("월", "화", "수", "목", "금", "토", "일").withIndex()) {
                    val y = top + row * i
                    o.line(m, y, w - m, y, EDGE, 3f); o.text(d, m + 24f, y + 62f, 42f, WORD)
                    rule(k, w - m, y + row / 4, y + row - row / 4, row / 4)
                }
                o.line(m, top + row * 7, w - m, top + row * 7, EDGE, 3f); o.line(k, top, k, top + row * 7, EDGE, 2f)
            }
        }
    }

    private val pen = Paint(Paint.ANTI_ALIAS_FLAG)
    private val face: Typeface = Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)

    /** least: 작은 미리보기에서 줄이 사라지지 않게 하는 가장 가는 굵기(쪽 좌표) */
    fun draw(c: Canvas, kind: String, w: Float, h: Float, least: Float = 0f) = synchronized(pen) {
        paint(kind, w, h, object : Out {
            override fun line(x0: Float, y0: Float, x1: Float, y1: Float, color: Int, w: Float) { pen.color = color; pen.strokeWidth = maxOf(w, least); c.drawLine(x0, y0, x1, y1, pen) }
            override fun dot(x: Float, y: Float, r: Float, color: Int) { pen.color = color; c.drawCircle(x, y, maxOf(r, least * 0.6f), pen) }
            override fun text(s: String, x: Float, y: Float, size: Float, color: Int) { pen.color = color; pen.textSize = size; pen.typeface = face; c.drawText(s, x, y, pen) }
        })
    }

    /** 내보내기의 바탕. 이름표는 기기 글꼴의 윤곽을 그대로 그려, 다른 곳에서 열어도 같은 모양이다 */
    fun svg(kind: String, w: Int, h: Int): String {
        val b = StringBuilder()
        fun hex(c: Int) = "#%06x".format(c and 0xFFFFFF)
        fun n(v: Float) = "%.1f".format(java.util.Locale.US, v)
        paint(kind, w.toFloat(), h.toFloat(), object : Out {
            override fun line(x0: Float, y0: Float, x1: Float, y1: Float, color: Int, w: Float) { b.append("<line x1=\"${n(x0)}\" y1=\"${n(y0)}\" x2=\"${n(x1)}\" y2=\"${n(y1)}\" stroke=\"${hex(color)}\" stroke-width=\"${n(w)}\"/>") }
            override fun dot(x: Float, y: Float, r: Float, color: Int) { b.append("<circle cx=\"${n(x)}\" cy=\"${n(y)}\" r=\"${n(r)}\" fill=\"${hex(color)}\"/>") }
            override fun text(s: String, x: Float, y: Float, size: Float, color: Int) {
                val p = Path(); Paint(Paint.ANTI_ALIAS_FLAG).apply { typeface = face; textSize = size }.getTextPath(s, 0, s.length, x, y, p)
                val d = StringBuilder(); val at = FloatArray(2); val q = PathMeasure(p, false)
                do {
                    val len = q.length; if (len < 0.5f) continue
                    val k = kotlin.math.ceil(len / 1.5f).toInt().coerceAtLeast(4)
                    for (i in 0 until k) { q.getPosTan(len * i / k, at, null); d.append(if (i == 0) "M" else "L").append(n(at[0])).append(' ').append(n(at[1])) }
                    d.append('Z')
                } while (q.nextContour())
                if (d.isNotEmpty()) b.append("<path d=\"$d\" fill=\"${hex(color)}\" fill-rule=\"nonzero\"/>")
            }
        })
        return b.toString()
    }

    fun last(ctx: Context): String = ctx.getSharedPreferences("tools", Context.MODE_PRIVATE).getString("paper", "lined") ?: "lined"

    private class Sheet(ctx: Context, val kind: String, val on: Boolean) : View(ctx) {
        init { background = Ui.round(0xFFFFFFFF.toInt(), Ui.dp(ctx, 8f), if (on) Ui.KEY else Ui.LINE, Ui.dpi(ctx, if (on) 2 else 1)); clipToOutline = true }
        override fun onDraw(c: Canvas) { val k = width / 1700f; c.save(); c.scale(k, k); Papers.draw(c, kind, 1700f, height / k, 1f / k); c.restore() }
    }

    /** 속지 고르기: 모양을 보고 누른다. 마지막에 쓴 것이 표시된다 */
    fun pick(a: Activity, now: String = last(a), go: (String) -> Unit) {
        val dlg = android.app.Dialog(a, R.style.Scanote_Sheet)
        val box = Ui.col(a).apply { val p = Ui.dpi(a, 16); setPadding(p, p, p, p) }
        box.addView(Ui.text(a, "속지", 20f, bold = true).apply { setPadding(Ui.dpi(a, 6), 0, 0, Ui.dpi(a, 8)) })
        for (chunk in ALL.chunked(3)) box.addView(Ui.row(a).apply {
            for ((kind, name) in chunk) addView(Ui.press(Ui.col(a)).apply {
                gravity = Gravity.CENTER_HORIZONTAL; contentDescription = name; isSelected = kind == now
                val q = Ui.dpi(a, 6); setPadding(q, q, q, q)
                addView(Sheet(a, kind, kind == now), LinearLayout.LayoutParams(-1, Ui.dpi(a, 132)))
                addView(Ui.text(a, name, 13f, bold = kind == now).apply { gravity = Gravity.CENTER; setPadding(0, Ui.dpi(a, 5), 0, 0) })
                setOnClickListener { a.getSharedPreferences("tools", Context.MODE_PRIVATE).edit().putString("paper", kind).apply(); dlg.dismiss(); go(kind) }
            }, LinearLayout.LayoutParams(0, -2, 1f))
        })
        dlg.setContentView(android.widget.ScrollView(a).apply {
            val q = Ui.dp(a, 28f); isVerticalScrollBarEnabled = false; addView(box)
            background = android.graphics.drawable.GradientDrawable().apply { setColor(Ui.SURFACE); cornerRadii = floatArrayOf(q, q, q, q, 0f, 0f, 0f, 0f) }
        })
        dlg.window?.apply {
            setGravity(Gravity.BOTTOM); navigationBarColor = Ui.SURFACE
            setLayout(if (a.resources.configuration.screenWidthDp >= 600) Ui.dpi(a, 480) else -1, -2)
        }
        dlg.show()
    }
}
