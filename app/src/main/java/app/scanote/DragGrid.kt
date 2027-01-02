package app.scanote

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.widget.BaseAdapter
import android.widget.GridView

/**
 * 꾹 눌러 끌면 차례가 바뀌는 격자(1066, 사용자: "페이지 쪽 바꾸기를 창 띄워서 드래그 방식").
 * 칸은 길게 눌렀을 때 [lift]를 부르고, 보일 때 [held]인 칸은 비워 둔다. 끄는 동안 [swap]이 불리고 놓으면 [drop]이 한 번 불린다.
 */
class DragGrid(ctx: Context) : GridView(ctx) {
    /** 들고 있는 칸의 지금 자리. 들지 않았으면 -1 */
    var held = -1
        private set
    private var start = -1
    private var pic: Bitmap? = null
    private var fx = 0f; private var fy = 0f        // 손가락
    private var ox = 0f; private var oy = 0f        // 손가락에서 그림의 왼쪽 위까지
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val shade = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x30000000 }
    var swap: (Int, Int) -> Unit = { _, _ -> }
    var drop: (Int, Int) -> Unit = { _, _ -> }

    fun lift(at: Int, cell: View): Boolean {
        if (held >= 0 || cell.width == 0) return false
        pic = Bitmap.createBitmap(cell.width, cell.height, Bitmap.Config.ARGB_8888).also { cell.draw(Canvas(it)) }
        held = at; start = at
        ox = cell.left - fx; oy = cell.top - fy
        cell.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        cell.alpha = 0f
        parent?.requestDisallowInterceptTouchEvent(true)
        postOnAnimation(edge); invalidate()
        return true
    }

    /** 위아래 끝으로 끌면 저절로 넘어간다. 끝에 가까울수록 빠르게 */
    private val edge = object : Runnable {
        override fun run() {
            if (held < 0) return
            val z = Ui.dp(context, 56f)
            val v = if (fy < z) -(z - fy) else if (fy > height - z) fy - (height - z) else 0f
            if (v != 0f) { scrollListBy((v / z * Ui.dp(context, 11f)).toInt()); look(); invalidate() }
            postOnAnimation(this)
        }
    }

    private fun look() {
        val p = pic ?: return
        var at = pointToPosition((fx + ox + p.width / 2).toInt().coerceIn(1, width - 2), (fy + oy + p.height / 2).toInt().coerceIn(1, height - 2))
        if (at == INVALID_POSITION) at = pointToPosition(fx.toInt(), fy.toInt())
        if (at == INVALID_POSITION || at == held) return
        swap(held, at); held = at
        (adapter as BaseAdapter).notifyDataSetChanged()
    }

    private fun let() {
        val a = start; val b = held
        held = -1; start = -1; pic = null
        removeCallbacks(edge)
        (adapter as BaseAdapter).notifyDataSetChanged(); invalidate()
        if (a >= 0 && a != b) drop(a, b)
    }

    override fun onInterceptTouchEvent(e: MotionEvent): Boolean {
        fx = e.x; fy = e.y
        if (held < 0) return super.onInterceptTouchEvent(e)
        if (e.actionMasked == MotionEvent.ACTION_UP || e.actionMasked == MotionEvent.ACTION_CANCEL) let()
        return true
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        fx = e.x; fy = e.y
        if (held < 0) return super.onTouchEvent(e)
        when (e.actionMasked) {
            MotionEvent.ACTION_MOVE -> { look(); invalidate() }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> let()
        }
        return true
    }

    override fun dispatchDraw(c: Canvas) {
        super.dispatchDraw(c)
        val p = pic ?: return
        val d = Ui.dp(context, 1f)
        val x = fx + ox; val y = fy + oy
        c.save(); c.scale(1.05f, 1.05f, x + p.width / 2, y + p.height / 2)
        c.drawRoundRect(x + 2 * d, y + 4 * d, x + p.width - 2 * d, y + p.height + 3 * d, 10 * d, 10 * d, shade)
        c.drawBitmap(p, x, y, paint)
        c.restore()
    }
}
