package app.scanote

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.round
import kotlin.math.sin

/** 화면 위에 놓는 자(1066). 손가락 하나로 옮기고 둘로 돌린다. 가장자리에 펜을 대고 그으면 곧은 선이 된다. 자리는 화면 좌표 */
class Ruler(private val v: View) {
    var on = false
        set(b) { field = b; if (b && x == 0f) { x = v.width / 2f; y = v.height / 2f }; held = false; v.invalidate() }
    var held = false; private set
    private var x = 0f; private var y = 0f
    private var deg = 0f; private var free = 0f        // free: 자석에 붙기 전의 각도
    private val d = Ui.dp(v.context, 1f)
    private val half = 34 * d
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private var px = 0f; private var py = 0f; private var pa = 0f; private var count = 0

    private fun c() = cos(Math.toRadians(deg.toDouble())).toFloat()
    private fun s() = sin(Math.toRadians(deg.toDouble())).toFloat()
    private fun off(ex: Float, ey: Float) = (ey - y) * c() - (ex - x) * s()
    fun inside(ex: Float, ey: Float) = on && abs(off(ex, ey)) < half
    /** 이 자리에서 긋기 시작하면 붙을 가장자리(-1 위, 1 아래, 0 없음) */
    fun side(ex: Float, ey: Float) = if (on && abs(off(ex, ey)) < half + 16 * d) (if (off(ex, ey) < 0) -1 else 1) else 0
    /** 가장자리 위로 옮긴 점. w = 선 굵기의 절반 */
    fun stick(ex: Float, ey: Float, side: Int, w: Float): FloatArray {
        val t = (ex - x) * c() + (ey - y) * s(); val o = side * (half + w)
        return floatArrayOf(x + t * c() - o * s(), y + t * s() + o * c())
    }

    fun touch(e: MotionEvent): Boolean {
        val act = e.actionMasked
        if (act == MotionEvent.ACTION_UP || act == MotionEvent.ACTION_CANCEL) { held = false; count = 0; v.invalidate(); return true }
        held = true
        val skip = if (act == MotionEvent.ACTION_POINTER_UP) e.actionIndex else -1
        val k = (0 until e.pointerCount).filter { it != skip }.take(2)
        val mx = k.map { e.getX(it) }.average().toFloat(); val my = k.map { e.getY(it) }.average().toFloat()
        val a = if (k.size > 1) Math.toDegrees(atan2(e.getY(k[1]) - e.getY(k[0]), e.getX(k[1]) - e.getX(k[0])).toDouble()).toFloat() else 0f
        if (act == MotionEvent.ACTION_MOVE && k.size == count) {
            x += mx - px; y += my - py
            if (k.size > 1) {
                var t = a - pa; while (t > 180) t -= 360; while (t < -180) t += 360
                free += t
                val near = round(free / 45) * 45
                val to = if (abs(free - near) < 4) near else free
                if (to == near && deg != near) v.performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
                deg = to
            }
            x = x.coerceIn(0f, v.width.toFloat()); y = y.coerceIn(0f, v.height.toFloat())
        }
        px = mx; py = my; pa = a; count = k.size
        v.invalidate()
        return true
    }

    /** mm = 화면에서 1 mm의 길이(쪽 너비를 A4로 보고) */
    fun draw(c: Canvas, mm: Float) {
        if (!on) return
        val l = hypot(v.width.toFloat(), v.height.toFloat())
        c.save(); c.translate(x, y); c.rotate(deg)
        p.style = Paint.Style.FILL; p.color = if (Ui.NIGHT) 0xD93A3833.toInt() else 0xD9F4F2ED.toInt(); c.drawRect(-l, -half, l, half, p)
        p.color = if (Ui.NIGHT) 0xFFBDB8AC.toInt() else 0xFF4A4742.toInt(); p.strokeWidth = d
        c.drawLine(-l, -half, l, -half, p); c.drawLine(-l, half, l, half, p)
        val step = if (mm >= 3 * d) 1 else if (mm >= 1.2f * d) 5 else 10
        p.textSize = 10 * d; p.textAlign = Paint.Align.CENTER
        val n = (l / mm).toInt()
        for (i in -n..n step 1) if (i % step == 0) {
            val h = if (i % 10 == 0) 12 * d else if (i % 5 == 0) 8 * d else 5 * d
            c.drawLine(i * mm, -half, i * mm, -half + h, p); c.drawLine(i * mm, half, i * mm, half - h, p)
        }
        val a = ((round(deg).toInt() % 180) + 180) % 180
        c.rotate(-deg)
        p.color = Ui.KEY; c.drawCircle(0f, 0f, 18 * d, p)
        p.color = if (Ui.NIGHT) Color.BLACK else Color.WHITE; p.textSize = 13 * d; p.isFakeBoldText = true
        c.drawText("${if (a == 0) 0 else 180 - a}°", 0f, 4.5f * d, p); p.isFakeBoldText = false
        c.restore()
    }
}
