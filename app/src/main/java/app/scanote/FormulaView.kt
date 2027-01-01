package app.scanote

import android.content.Context
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.view.View
import org.json.JSONObject

/** 수식 고치기 창의 미리보기(1064). 파이썬이 준 경로(M·L·Q·C·Z, 모두 절대 좌표)를 칸에 맞춰 그린다. */
class FormulaView(ctx: Context) : View(ctx) {
    private var path: Path? = null
    private var box = FloatArray(4)
    private var stale = false
    private val ink = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Ui.ON }
    private val note = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Ui.DIM; textSize = Ui.dp(ctx, 12f); textAlign = Paint.Align.CENTER }

    init { background = Ui.round(Ui.SURFACE2, Ui.dp(ctx, 12f)); contentDescription = "수식 미리보기" }

    /** r이 null이면 아직 덜 쓴 식(비었으면 blank) */
    fun show(r: JSONObject?, blank: Boolean) {
        if (r != null) {
            val b = r.getJSONArray("box"); box = FloatArray(4) { b.getDouble(it).toFloat() }
            path = parse(r.getString("d")); stale = false
        } else { stale = !blank; if (blank) path = null }
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val p = path
        if (p != null && box[2] > 0 && box[3] > 0) {
            val m = Ui.dp(context, 12f); val low = if (stale) Ui.dp(context, 14f) else 0f
            val k = minOf((width - 2 * m) / box[2], (height - 2 * m - low) / box[3], Ui.dp(context, 24f) / 100f)
            val t = Matrix(); t.setScale(k, k)
            t.postTranslate((width - box[2] * k) / 2 - box[0] * k, (height - low - box[3] * k) / 2 - box[1] * k)
            ink.alpha = if (stale) 90 else 255
            c.save(); c.concat(t); c.drawPath(p, ink); c.restore()
        }
        if (stale) c.drawText("식을 마저 쓰면 모양이 나와요", width / 2f, height - Ui.dp(context, 8f), note)
    }

    private fun parse(d: String): Path {
        val w = d.split(' ', ',', '\n').filter { it.isNotEmpty() }
        val p = Path(); var i = 0; var op = 'M'
        fun f() = w[i++].toFloat()
        try {
            while (i < w.size) {
                if (w[i].length == 1 && w[i][0].isLetter()) op = w[i++][0]
                when (op) {
                    'M' -> { p.moveTo(f(), f()); op = 'L' }
                    'L' -> p.lineTo(f(), f())
                    'Q' -> p.quadTo(f(), f(), f(), f())
                    'C' -> p.cubicTo(f(), f(), f(), f(), f(), f())
                    'Z', 'z' -> p.close()
                    else -> return p
                }
            }
        } catch (_: RuntimeException) {}      // 모르는 모양은 그린 데까지만
        return p
    }
}
