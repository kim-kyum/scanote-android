package app.scanote

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View

/**
 * 밀어서 쪽을 넘기는 바(1064, 사용자). 손잡이를 끌면 가는 쪽 번호가 바로 바뀌고, 잠깐 멈추거나 손을 떼면 그 쪽을 연다.
 * 바의 아무 데나 누르면 그 자리의 쪽으로 간다.
 */
class PageBar(ctx: Context, private val go: (Int) -> Unit) : View(ctx) {
    var count = 0
        private set
    var at = 0
        private set
    private var drag = false
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private val t = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER; textSize = Ui.dp(ctx, 13f); typeface = android.graphics.Typeface.DEFAULT_BOLD }
    private val r = RectF()
    private val open = Runnable { go(at) }

    init { isFocusable = true }

    fun set(i: Int, n: Int) {
        if (drag) { if (n != count) { count = n; at = at.coerceIn(0, maxOf(0, n - 1)) }; return }
        count = n; at = i.coerceIn(0, maxOf(0, n - 1))
        contentDescription = "쪽 넘기는 바, ${n}쪽 중 ${at + 1}쪽"
        invalidate()
    }

    private fun handle() = Ui.dp(context, 64f)
    private fun x(i: Int): Float { val h = handle(); return h / 2 + (width - h) * (if (count < 2) 0f else i / (count - 1f)) }
    private fun near(px: Float): Int { val h = handle(); return if (count < 2 || width <= h) 0 else Math.round((px - h / 2) / (width - h) * (count - 1)).coerceIn(0, count - 1) }

    override fun onDraw(c: Canvas) {
        if (count < 2) return
        val y = height / 2f; val hh = Ui.dp(context, 14f); val th = Ui.dp(context, 2.5f); val cx = x(at); val hw = handle() / 2
        p.color = Ui.SURFACE2; r.set(hw / 2, y - th, width - hw / 2, y + th); c.drawRoundRect(r, th, th, p)
        if (drag) { p.color = Ui.ACCENT; r.set(hw / 2, y - th, cx, y + th); c.drawRoundRect(r, th, th, p) }
        p.color = if (drag) Ui.ACCENT else Ui.SURFACE2
        r.set(cx - hw, y - hh, cx + hw, y + hh); c.drawRoundRect(r, hh, hh, p)
        t.color = if (drag) Ui.ON_ACCENT else Ui.ON
        c.drawText("${at + 1} / $count", cx, y - (t.ascent() + t.descent()) / 2, t)
    }

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (count < 2) return false
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                if (!drag) { drag = true; parent?.requestDisallowInterceptTouchEvent(true); invalidate() }
                val i = near(e.x)
                if (i != at) {
                    at = i; invalidate()
                    performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
                    removeCallbacks(open); postDelayed(open, 250)
                }
            }
            MotionEvent.ACTION_UP -> { drag = false; removeCallbacks(open); invalidate(); performClick(); go(at) }
            MotionEvent.ACTION_CANCEL -> { drag = false; removeCallbacks(open); invalidate(); go(at) }
        }
        return true
    }

    override fun performClick(): Boolean { super.performClick(); return true }
}
