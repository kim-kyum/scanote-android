package app.scanote

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs

/**
 * 끌어서 쪽을 넘기는 것 두 가지(1064, 사용자가 그린 모양).
 * 바: 손잡이를 끌면 그 자리의 쪽으로 간다(먼 쪽까지 한 번에). 바의 빈 곳을 누르면 그 자리로.
 * 알약([pill]): 어디서든 옆으로 끄는 만큼 넘어간다. 처음 몇 쪽은 한 쪽씩, 더 끌수록 빨리.
 * 번호를 누르기만 하면 쪽을 골라 가는 창([pick]).
 */
class PageBar(ctx: Context, private val go: (Int) -> Unit, private val pick: () -> Unit) : View(ctx) {
    var pill = false
        set(v) { if (field != v) { field = v; invalidate() } }
    private var count = 0
    private var at = 0
    private var down = false
    private var drag = false
    private var downX = 0f
    private var from = 0
    private var dx = 0f
    private var onHandle = false
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private val t = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER; textSize = Ui.dp(ctx, 14f); typeface = android.graphics.Typeface.DEFAULT_BOLD }
    private val r = RectF()
    private val path = android.graphics.Path()
    private var beat = 0f                  // 쪽이 넘어갈 때마다 1에서 0으로: 손잡이가 툭 커졌다 돌아온다
    private var run: android.animation.ValueAnimator? = null
    private val open = Runnable { go(at) }

    init { isFocusable = true }

    fun set(i: Int, n: Int) {
        if (down) { if (n != count) { count = n; at = at.coerceIn(0, maxOf(0, n - 1)) }; return }
        count = n; at = i.coerceIn(0, maxOf(0, n - 1))
        contentDescription = "${n}쪽 중 ${at + 1}쪽, 옆으로 끌면 다른 쪽으로 가기"
        invalidate()
    }

    private fun handle() = maxOf(Ui.dp(context, 64f), t.measureText("$count / $count") + Ui.dp(context, 28f))
    private fun x(i: Int): Float { val h = handle(); return h / 2 + (width - h) * (if (count < 2) 0f else i / (count - 1f)) }
    private fun near(px: Float): Int { val h = handle(); return if (count < 2 || width <= h) 0 else Math.round((px - h / 2) / (width - h) * (count - 1)).coerceIn(0, count - 1) }

    /** 알약: 왼쪽으로 끌면 다음 쪽(쪽을 미는 것과 같은 쪽). 세 쪽까지는 40dp에 한 쪽, 그 뒤로는 끌수록 빨리 */
    private fun steps(d: Float): Int {
        val u = abs(d) / Ui.dp(context, 40f)
        val n = if (u < 3) u else 3 + (u - 3) * (1 + (u - 3) * count / 120f)
        return if (d < 0) n.toInt() else -n.toInt()
    }

    override fun onDraw(c: Canvas) {
        if (count < 2) return
        val y = height / 2f; val hh = Ui.dp(context, 15f); val ty = y - (t.ascent() + t.descent()) / 2
        if (pill) {
            val w = minOf(width.toFloat(), Ui.dp(context, 300f)); val cx = width / 2f
            p.color = if (drag) Ui.ACCENT else Ui.SURFACE2
            r.set(cx - w / 2, y - hh - Ui.dp(context, 2f), cx + w / 2, y + hh + Ui.dp(context, 2f)); block(c)
            t.color = if (drag) Ui.ON_ACCENT else Ui.ON
            val lean = if (drag) (dx * 0.25f).coerceIn(-w * 0.22f, w * 0.22f) else 0f      // 글자가 손가락 쪽으로 조금 따라온다
            c.drawText("${at + 1}쪽 / ${count}쪽", cx + lean, ty, t)
            return
        }
        val th = Ui.dp(context, 2.5f); val cx = x(at); val hw = handle() / 2
        p.color = Ui.SURFACE2; r.set(hw / 2, y - th, width - hw / 2, y + th); c.drawRoundRect(r, th, th, p)
        if (drag) { p.color = Ui.ACCENT; r.set(hw / 2, y - th, cx, y + th); c.drawRoundRect(r, th, th, p) }
        p.color = if (drag) Ui.ACCENT else Ui.SURFACE2
        r.set(cx - hw, y - hh, cx + hw, y + hh); block(c)
        t.color = if (drag) Ui.ON_ACCENT else Ui.ON
        c.drawText("${at + 1} / $count", cx, ty, t)
    }

    /** 스위치와 같은 모양의 조각 */
    private fun block(c: Canvas) {
        val g = beat * Ui.dp(context, 2f)
        r.inset(-g, -g)
        c.drawPath(Ui.snip(path, r.left, r.top, r.right, r.bottom, Ui.dp(context, 11f), Ui.dp(context, 10f)), p)
    }

    private fun thump() {
        run?.cancel()
        run = android.animation.ValueAnimator.ofFloat(1f, 0f).apply { duration = 160; addUpdateListener { beat = it.animatedValue as Float; invalidate() }; start() }
    }

    private fun move(i: Int) {
        if (i == at) return
        at = i
        thump()
        performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
        removeCallbacks(open); postDelayed(open, 250)
    }

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (count < 2) return false
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                down = true; drag = false; downX = e.x; from = at; dx = 0f
                onHandle = pill || abs(e.x - x(at)) <= handle() / 2
                parent?.requestDisallowInterceptTouchEvent(true)
            }
            MotionEvent.ACTION_MOVE -> {
                dx = e.x - downX
                if (!drag && abs(dx) > Ui.dp(context, 8f)) drag = true
                if (drag) { move(if (pill) (from + steps(dx)).coerceIn(0, count - 1) else near(if (onHandle) x(from) + dx else e.x)); invalidate() }
            }
            MotionEvent.ACTION_UP -> {
                val moved = drag
                down = false; drag = false; removeCallbacks(open); invalidate()
                if (moved) { Press.hit(this); thump(); go(at) } else performClick()
            }
            MotionEvent.ACTION_CANCEL -> { down = false; drag = false; removeCallbacks(open); invalidate(); go(at) }
        }
        return true
    }

    /** 누르기만 했을 때: 번호를 눌렀으면 고르는 창, 바의 빈 곳이면 그 자리의 쪽 */
    override fun performClick(): Boolean {
        super.performClick()
        performHapticFeedback(android.view.HapticFeedbackConstants.VIRTUAL_KEY); thump()
        if (onHandle) pick() else { at = near(downX); invalidate(); go(at) }
        return true
    }
}
