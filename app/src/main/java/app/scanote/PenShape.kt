package app.scanote

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.view.View
import androidx.core.graphics.PathParser

/**
 * 세워 놓은 펜 그림(1066). 몸통과 촉을 그 펜의 색으로 칠해 어느 펜이 무슨 색인지 바로 보인다(사용자: "펜들의 색을 칠해서, 기억하기 편하게").
 * 테두리 없이 면만 세 톤으로 나눈다(로고와 같은 결). 40x64 칸에 그리고 보이는 곳은 위쪽 54까지.
 * L·M·D = 펜 색의 밝은·그대로·어두운 면, 나머지는 쇠·잡는 곳·나무.
 */
object PenShape {
    private val SRC = mapOf(
        "pen" to listOf("L" to "M 11 64 V 32 H 17.1 V 64 Z", "M" to "M 17.1 64 V 32 H 24 V 64 Z", "D" to "M 24 64 V 32 H 29 V 64 Z", "m2" to "M 11 32 V 30.19 H 20 V 32 Z", "m3" to "M 20 32 V 30.19 H 29 V 32 Z", "k1" to "M 12.5 30.19 L 14.5 22.57 H 20 L 20 30.19 Z", "k2" to "M 20 30.19 L 20 22.57 H 25.5 L 27.5 30.19 Z", "m1" to "M 15.5 22.57 L 13.2 17.14 C 14.2 12.79 18.6 9.16 20 3 V 22.57 Z", "m3" to "M 24.5 22.57 L 26.8 17.14 C 25.8 12.79 21.4 9.16 20 3 V 22.57 Z", "M" to "M 17.9 8.8 C 18.9 7.06 19.6 5.17 20 3 C 20.4 5.17 21.1 7.06 22.1 8.8 L 20 10.61 Z", "k2" to "M 19.5 10.25 H 20.5 V 16.05 H 19.5 Z", "k2" to "M 20 15.04 A 1.9 1.9 0 1 1 19.99 15.04 Z"),
        "ball" to listOf("L" to "M 11 64 V 28 H 17.1 V 64 Z", "M" to "M 17.1 64 V 28 H 24 V 64 Z", "D" to "M 24 64 V 28 H 29 V 64 Z", "m1" to "M 11 28 L 16.8 12.68 H 20 V 28 Z", "m3" to "M 29 28 L 23.2 12.68 H 20 V 28 Z", "m2" to "M 18.1 12.68 L 18.9 7.84 H 21.1 L 21.9 12.68 Z", "M" to "M20 4.300 A1.5 1.5 0 1 1 19.99 4.300 Z", "k2" to "M 11 35 H 29 V 36.6 H 11 Z", "k2" to "M 11 39 H 29 V 40.6 H 11 Z", "k2" to "M 11 43 H 29 V 44.6 H 11 Z"),
        "pencil" to listOf("w1" to "M 11 29 L 20 4.58 V 29 Z", "w2" to "M 29 29 L 20 4.58 V 29 Z", "M" to "M 16.8 13.24 L 20 4.58 V 13.24 Z", "D" to "M 23.2 13.24 L 20 4.58 V 13.24 Z", "L" to "M 11 64 V 28.21 Q 14 23.88 17.1 28.21 V 64 Z", "M" to "M 17.1 64 V 28.21 Q 20.5 23.48 24 28.21 V 64 Z", "D" to "M 24 64 V 28.21 Q 26.5 23.88 29 28.21 V 64 Z"),
        "brush" to listOf("L" to "M 13 64 V 34 H 17.8 V 64 Z", "M" to "M 17.8 64 V 34 H 23.1 V 64 Z", "D" to "M 23.1 64 V 34 H 27 V 64 Z", "m1" to "M 13 34 L 12.2 24.17 H 17 L 17.8 34 Z", "m2" to "M 17.8 34 L 17 24.17 H 23 L 22.6 34 Z", "m3" to "M 22.6 34 L 23 24.17 H 27.8 L 27 34 Z", "k2" to "M 12.5 27.95 H 27.5 V 28.93 H 12.5 Z", "L" to "M 12.2 24.17 C 10 17.37 17.5 12.07 21 3 C 17.8 12.07 16 18.88 17 24.17 Z", "M" to "M 17 24.17 C 16 18.88 17.8 12.07 21 3 C 22.4 10.56 23.8 18.12 23 24.17 Z", "D" to "M 23 24.17 C 23.8 18.12 22.4 10.56 21 3 C 22.6 10.56 30 17.37 27.8 24.17 Z"),
        "calli" to listOf("L" to "M 11 64 V 31 H 17.1 V 64 Z", "M" to "M 17.1 64 V 31 H 24 V 64 Z", "D" to "M 24 64 V 31 H 29 V 64 Z", "m2" to "M 11 31 V 29.25 H 20 V 31 Z", "m3" to "M 20 31 V 29.25 H 29 V 31 Z", "k1" to "M 12.5 29.25 L 14.5 21.9 H 20 L 20 29.25 Z", "k2" to "M 20 29.25 L 20 21.9 H 25.5 L 27.5 29.25 Z", "m1" to "M 15.5 21.9 L 13 10.56 L 20 8.11 V 21.9 Z", "m3" to "M 24.5 21.9 L 27 5.66 L 20 8.11 V 21.9 Z", "M" to "M 13.6 13.29 L 13 10.56 L 27 5.66 L 26.6 8.74 Z", "k2" to "M 19.5 12.8 H 20.5 V 19.1 H 19.5 Z"),
        "dash" to listOf("L" to "M 11 64 V 28 H 17.1 V 64 Z", "M" to "M 17.1 64 V 28 H 24 V 64 Z", "D" to "M 24 64 V 28 H 29 V 64 Z", "k1" to "M 11 28 L 16.5 16.71 H 20 L 20 28 Z", "k2" to "M 20 28 L 20 16.71 H 23.5 L 29 28 Z", "m2" to "M 17.8 16.71 L 18.6 7.84 H 21.4 L 22.2 16.71 Z", "M" to "M 18.6 7.84 L 19 4.61 H 21 L 21.4 7.84 Z", "p" to "M 18.7 33 H 21.3 V 39 H 18.7 Z", "p" to "M 18.7 43 H 21.3 V 49 H 18.7 Z", "p" to "M 18.7 53 H 21.3 V 64 H 18.7 Z"),
        "hl" to listOf("L" to "M 8 64 V 28 H 16.2 V 64 Z", "M" to "M 16.2 64 V 28 H 25.3 V 64 Z", "D" to "M 25.3 64 V 28 H 32 V 64 Z", "k1" to "M 8 28 L 13 18.91 H 20 L 20 28 Z", "k2" to "M 20 28 L 20 18.91 H 27 L 32 28 Z", "L" to "M 13.5 18.91 V 10.95 L 18 9.21 V 18.91 Z", "M" to "M 18 18.91 V 9.21 L 23 7.32 V 18.91 Z", "D" to "M 23 18.91 V 7.32 L 26.5 6.03 V 18.91 Z"),
    )
    private val FIXED = mapOf("m1" to 0xFFEFE9DC.toInt(), "m2" to 0xFFD3CAB7.toInt(), "m3" to 0xFFABA190.toInt(), "k1" to 0xFF4A463F.toInt(), "k2" to 0xFF2B2925.toInt(), "w1" to 0xFFF2DCB6.toInt(), "w2" to 0xFFD9B98A.toInt(), "p" to 0xFFFBF8F2.toInt())
    private val paths = HashMap<String, List<Pair<String, Path>>>()
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)

    private fun mix(a: Int, b: Int, t: Float): Int {
        fun f(x: Int, y: Int) = (x + (y - x) * t).toInt()
        return Color.rgb(f(Color.red(a), Color.red(b)), f(Color.green(a), Color.green(b)), f(Color.blue(a), Color.blue(b)))
    }

    /** (x, y)를 왼쪽 위로, 너비 w(높이는 w의 1.35배)에 그린다 */
    fun draw(c: Canvas, type: String, color: Int, x: Float, y: Float, w: Float) {
        val key = if (type in SRC) type else Stroke.TOOL_PEN
        val l = paths.getOrPut(key) { SRC.getValue(key).map { (q, d) -> q to PathParser.createPathFromPathData(d)!! } }
        val dark = 0.3f * Color.red(color) + 0.59f * Color.green(color) + 0.11f * Color.blue(color) < 0.12f * 255
        c.save(); c.translate(x, y); c.scale(w / 40f, w / 40f); c.clipRect(0f, 0f, 40f, 54f)
        for ((q, d) in l) {
            p.color = when (q) {
                "M" -> color or 0xFF000000.toInt()
                "L" -> mix(color, Color.WHITE, if (dark) 0.26f else 0.30f)
                "D" -> if (dark) mix(color, Color.WHITE, 0.10f) else mix(color, 0xFF1A1A1A.toInt(), 0.24f)
                else -> FIXED.getValue(q)
            }
            c.drawPath(d, p)
        }
        c.restore()
    }
}

/** 펜 그림 하나가 선 칸. 쥔 펜은 위로 쑥 올라온다 */
class PenView(ctx: Context, type: String, color: Int) : View(ctx) {
    private var type = type
    private var tint = color
    private var up = 0f
    private var run: android.animation.ValueAnimator? = null

    fun show(t: String, c: Int) { if (t != type || c != tint) { type = t; tint = c; invalidate() } }

    fun hold(on: Boolean, move: Boolean = true) {
        val to = if (on) 1f else 0f
        run?.cancel()
        if (!move || !isShown) { up = to; invalidate(); return }
        run = android.animation.ValueAnimator.ofFloat(up, to).apply {
            duration = 160; interpolator = android.view.animation.DecelerateInterpolator()
            addUpdateListener { up = it.animatedValue as Float; invalidate() }; start()
        }
    }

    override fun onDraw(c: Canvas) {
        val gap = height * 0.06f
        val w = minOf(width.toFloat(), (height - gap) / 1.35f)
        PenShape.draw(c, type, tint, (width - w) / 2, gap + (1 - up) * height * 0.16f, w)
    }
}
