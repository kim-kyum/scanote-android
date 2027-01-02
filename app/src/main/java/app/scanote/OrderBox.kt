package app.scanote

import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.BaseAdapter
import android.widget.FrameLayout
import android.widget.LinearLayout
import kotlin.math.min

/**
 * 순서 창(1066): 이 쪽의 순서 요소들과, 요소 하나의 모습들. 꾹 눌러 끌면 차례가 바뀐다.
 * 급할 때 쓰는 길은 도구 막대의 '순서'이고, 이 창은 나중에 다듬을 때 쓴다.
 */
class OrderBox(private val a: Activity, private val page: PageView, private var pick: Long = 0L) {
    private val dlg = android.app.Dialog(a, R.style.Scanote_Sheet)
    private val box = Ui.col(a)
    private val direct = pick != 0L

    fun show() {
        build()
        dlg.setContentView(box)
        box.background = android.graphics.drawable.GradientDrawable().apply { val q = Ui.dp(a, 28f); setColor(Ui.SURFACE); cornerRadii = floatArrayOf(q, q, q, q, 0f, 0f, 0f, 0f) }
        val wide = a.resources.configuration.screenWidthDp >= 600
        dlg.window?.apply { setGravity(Gravity.BOTTOM); setLayout(if (wide) Ui.dpi(a, 460) else ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT); navigationBarColor = Ui.SURFACE }
        dlg.show()
    }

    private fun build() {
        box.removeAllViews()
        val p = Ui.dpi(a, 16); box.setPadding(p, p, p, p)
        val t = page.tracks.firstOrNull { it.id == pick }
        if (pick != 0L && t == null) { if (direct || page.tracks.isEmpty()) { dlg.dismiss(); return }; pick = 0L }
        if (t == null) { if (page.tracks.isEmpty()) dlg.dismiss() else all() } else one(t)
    }

    private fun title(s: String, back: Boolean) = box.addView(Ui.row(a).apply {
        if (back) addView(Ui.icon(a, R.drawable.ic_arrow_back, "모든 순서", 40) { pick = 0L; build() })
        addView(Ui.text(a, s, 20f, bold = true).apply { setPadding(Ui.dpi(a, 6), 0, 0, 0) }, Ui.lp(0, -2, 1f))
        addView(Ui.text(a, "꾹 눌러 끌면 순서가 바뀌어요", 13f, Ui.DIM))
    }, LinearLayout.LayoutParams(-1, Ui.dpi(a, 44)))

    /** 이 쪽의 모든 순서: 전체 재생은 위에서부터 */
    private fun all() {
        title("순서", false)
        val order = page.tracks.toMutableList()
        val g = DragGrid(a).apply { numColumns = 1; verticalSpacing = Ui.dpi(a, 8); selector = android.graphics.drawable.ColorDrawable(0) }
        g.swap = { x, y -> order.add(y, order.removeAt(x)) }
        g.drop = { x, y -> page.moveTrack(x, y) }
        g.adapter = object : BaseAdapter() {
            override fun getCount() = order.size
            override fun getItem(k: Int): Any = order[k]
            override fun getItemId(k: Int) = order[k].id
            override fun getView(k: Int, old: View?, parent: ViewGroup): View {
                val t = order[k]
                return Ui.press(Ui.row(a)).apply {
                    background = Ui.Snip(Ui.BG, Ui.dp(a, 14f), Ui.dp(a, 11f)); clipToOutline = true
                    setPadding(Ui.dpi(a, 12), Ui.dpi(a, 8), Ui.dpi(a, 6), Ui.dpi(a, 8))
                    addView(Ui.text(a, "${k + 1}", 16f, bold = true).apply { gravity = Gravity.CENTER }, LinearLayout.LayoutParams(Ui.dpi(a, 24), -2))
                    // 모습이 많으면 칸을 좁혀 다 보여 준다(다섯 중 넷만 보이면 하나가 빠진 줄 안다)
                    val room = (g.width.takeIf { it > 0 } ?: Ui.dpi(a, 320)) - Ui.dpi(a, 80)
                    val one = (room / t.looks.size).coerceIn(Ui.dpi(a, 36), Ui.dpi(a, 66)); val fit = room / one
                    val some = if (t.looks.size <= fit) t.looks else t.looks.take(fit - 1) + listOf(t.last)
                    for (l in some) addView(LookView(a, l, t.box), LinearLayout.LayoutParams(one - Ui.dpi(a, 6), Ui.dpi(a, 52)).apply { marginStart = Ui.dpi(a, 6) })
                    addView(View(a), Ui.lp(0, 1, 1f))
                    addView(android.widget.ImageView(a).apply { setImageResource(R.drawable.ic_chevron_right); imageTintList = android.content.res.ColorStateList.valueOf(Ui.DIM) }, LinearLayout.LayoutParams(Ui.dpi(a, 24), Ui.dpi(a, 24)))
                    contentDescription = "순서 ${k + 1}, 모습 ${t.looks.size}개"
                    alpha = if (k == g.held) 0f else 1f
                    setOnClickListener { pick = t.id; build() }
                    setOnLongClickListener { g.lift(k, this) }
                    layoutParams = android.widget.AbsListView.LayoutParams(-1, -2)
                }
            }
        }
        val h = min(order.size * Ui.dpi(a, 76), (a.resources.displayMetrics.heightPixels * 0.5f).toInt())
        box.addView(g, LinearLayout.LayoutParams(-1, h).apply { topMargin = Ui.dpi(a, 8) })
    }

    /** 요소 하나의 모습들: 누르면 쪽에 꺼내 고치고, −로 빼고, +로 다음 모습을 쓴다 */
    private fun one(t: Track) {
        title("모습 ${t.looks.size}개", !direct)
        val looks = t.looks.toMutableList()
        val cols = 3
        val g = DragGrid(a).apply { numColumns = cols; verticalSpacing = Ui.dpi(a, 10); horizontalSpacing = Ui.dpi(a, 10); selector = android.graphics.drawable.ColorDrawable(0) }
        g.swap = { x, y -> if (x < looks.size && y < looks.size) looks.add(y, looks.removeAt(x)) }
        g.drop = { _, _ -> page.setTrack(t.id, looks.toList(), t.fx); build() }
        g.adapter = object : BaseAdapter() {
            override fun getCount() = looks.size + 1
            override fun getItem(k: Int): Any = k
            override fun getItemId(k: Int) = k.toLong()
            @SuppressLint("ViewHolder")
            override fun getView(k: Int, old: View?, parent: ViewGroup): View = FrameLayout(a).apply {
                layoutParams = android.widget.AbsListView.LayoutParams(-1, Ui.dpi(a, 104))
                if (k == looks.size) {
                    addView(Ui.press(Ui.col(a)).apply {
                        gravity = Gravity.CENTER
                        background = Ui.round(Ui.BG, Ui.dp(a, 10f), Ui.LINE, Ui.dpi(a, 1))
                        addView(android.widget.ImageView(a).apply { setImageResource(R.drawable.ic_add); imageTintList = android.content.res.ColorStateList.valueOf(Ui.DIM) }, LinearLayout.LayoutParams(Ui.dpi(a, 28), Ui.dpi(a, 28)))
                        contentDescription = "다음 모습 쓰기"
                        setOnClickListener { dlg.dismiss(); page.startOrder() }
                    }, FrameLayout.LayoutParams(-1, -1).apply { topMargin = Ui.dpi(a, 8) })
                    return@apply
                }
                addView(Ui.press(LookView(a, looks[k], t.box, k + 1)).apply {
                    contentDescription = "${k + 1}번째 모습 고치기"
                    setOnClickListener { dlg.dismiss(); page.editLook(t.id, k) }
                    setOnLongClickListener { g.lift(k, this@apply) }
                }, FrameLayout.LayoutParams(-1, -1).apply { topMargin = Ui.dpi(a, 8); marginEnd = Ui.dpi(a, 8) })
                addView(Ui.press(MinusView(a)).apply {
                    contentDescription = "${k + 1}번째 모습 빼기"
                    setOnClickListener { page.setTrack(t.id, looks.filterIndexed { i, _ -> i != k }, t.fx); build() }
                }, FrameLayout.LayoutParams(Ui.dpi(a, 34), Ui.dpi(a, 34), Gravity.TOP or Gravity.END))
                alpha = if (k == g.held) 0f else 1f
            }
        }
        val rows = looks.size / cols + 1
        box.addView(g, LinearLayout.LayoutParams(-1, min(rows * Ui.dpi(a, 114), (a.resources.displayMetrics.heightPixels * 0.42f).toInt())).apply { topMargin = Ui.dpi(a, 4) })
        box.addView(Ui.text(a, "나타나는 모습", 14f, bold = true).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 12), 0, Ui.dpi(a, 6)) })
        box.addView(Ui.row(a).apply { for ((i, s) in listOf("써지기", "서서히", "바로").withIndex()) addView(Ui.chip(a, s, i == t.fx) { page.setTrack(t.id, t.looks, i); build() }.apply { textSize = 15f }, Ui.lp().apply { marginEnd = Ui.dpi(a, 8) }) })
        box.addView(Ui.button(a, "지금 모습만 남기고 순서 없애기", 1) { page.setTrack(t.id, listOf(t.last), t.fx); dlg.dismiss() }, LinearLayout.LayoutParams(-1, Ui.dpi(a, 44)).apply { topMargin = Ui.dpi(a, 14) })
    }

    /** 모습 하나의 작은 그림. 같은 요소의 모습들은 같은 자리·같은 크기로 그린다 */
    class LookView(ctx: Context, private val look: List<Stroke>, private val at: RectF, private val no: Int = 0) : View(ctx) {
        private val p = Paint(Paint.ANTI_ALIAS_FLAG)
        init { background = Ui.round(0xFFFFFFFF.toInt(), Ui.dp(ctx, 10f), Ui.LINE, Ui.dpi(ctx, 1)); clipToOutline = true }
        override fun onDraw(c: Canvas) {
            val q = Ui.dp(context, 7f)
            val k = min((width - 2 * q) / at.width().coerceAtLeast(1f), (height - 2 * q) / at.height().coerceAtLeast(1f))
            c.save()
            c.translate(width / 2f, height / 2f); c.scale(k, k); c.translate(-at.centerX(), -at.centerY())
            for (s in look) Ink.draw(c, s)
            c.restore()
            if (no > 0) { p.color = Ui.DIM; p.textSize = Ui.dp(context, 12f); p.isFakeBoldText = true; c.drawText("$no", Ui.dp(context, 7f), Ui.dp(context, 16f), p) }
        }
    }
}

/** 빼기 표시(팔레트 고치기의 것과 같은 모양) */
class MinusView(ctx: Context) : View(ctx) {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    override fun onDraw(c: Canvas) {
        val d = Ui.dp(context, 1f); val x = width / 2f; val y = height / 2f
        p.style = Paint.Style.FILL; p.color = Ui.mix(Ui.LINE, Ui.DIM, 0.35f); c.drawCircle(x, y, 11.2f * d, p); p.color = Ui.SURFACE; c.drawCircle(x, y, 10 * d, p)
        p.style = Paint.Style.STROKE; p.color = Ui.DANGER; p.strokeWidth = 2.2f * d; p.strokeCap = Paint.Cap.ROUND; c.drawLine(x - 4.5f * d, y, x + 4.5f * d, y, p)
    }
}
