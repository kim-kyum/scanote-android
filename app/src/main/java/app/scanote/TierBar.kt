package app.scanote

import android.annotation.SuppressLint
import android.content.Context
import android.widget.FrameLayout

/**
 * 위쪽 모드 바(1066 사용자 설계). 세 칸(필기|편집|보기)이거나 네 칸(대표|변환본|스캔|원본)이다.
 * 켜진 모드를 한 번 더 누르면 그 모드가 아이콘 하나로 줄며 네 칸이 되고, 네 칸에서 대표를 누르면 나머지가 오른쪽으로 밀려 나가며 세 칸이 된다.
 */
@SuppressLint("ViewConstructor")
class TierBar(ctx: Context, private val stages: List<Pair<Int, String>>, raws: List<String>, private val stage: (Int) -> Unit, private val raw: (Int) -> Unit) : FrameLayout(ctx) {
    private val three = Ui.Seg(ctx, stages, 15f, 44, true) { stage(it) }
    private val four = Ui.Seg(ctx, listOf<Pair<Int?, String>>(stages[0].first to "") + raws.map { null to it }, 15f, 44, true) { if (it == 0) stage(-1) else raw(it - 1) }
    private var folded = false
    private var k = 0f
    private var run: android.animation.ValueAnimator? = null

    init {
        background = Ui.Snip(Ui.SURFACE2, Ui.dp(ctx, 12f), Ui.dp(ctx, 11f)); clipToOutline = true
        addView(three, LayoutParams(-1, -2)); addView(four, LayoutParams(-1, -2))
        four.visibility = INVISIBLE
    }

    /** at: 지금 모드, rawAt: 보고 있는 변환본·스캔·원본(없으면 -1) */
    fun show(at: Int, rawAt: Int, fold: Boolean) {
        three.set(at); four.icon(0, stages[at].first, stages[at].second + "로 돌아가기"); four.set(rawAt + 1)
        if (fold == folded) return
        folded = fold
        run?.cancel()
        val to = if (fold) 1f else 0f
        if (!isShown || width == 0) { k = to; place(); return }
        run = android.animation.ValueAnimator.ofFloat(k, to).apply {
            duration = 220; interpolator = android.view.animation.DecelerateInterpolator(1.6f)
            addUpdateListener { k = it.animatedValue as Float; place() }; start()
        }
    }

    private fun place() {
        three.translationX = -k * width; four.translationX = (1 - k) * width
        three.visibility = if (k >= 1f) INVISIBLE else VISIBLE
        four.visibility = if (k <= 0f) INVISIBLE else VISIBLE
    }
    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) { super.onSizeChanged(w, h, ow, oh); place() }
}
