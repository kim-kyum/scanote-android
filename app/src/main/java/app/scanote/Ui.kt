package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.content.res.ColorStateList
import android.widget.Button
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.PopupWindow
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.FileProvider
import java.io.File

/** 화면을 코드로 짜기 위한 작은 도구들(색, 단추, 공유). */
object Ui {
    // 3차 화면(1063). 기준은 'dev/예쁜 화면 기준.md': 바탕에 무늬 없음, 진하게 채운 단추는 한 화면에 하나,
    // 강조색(KEY)은 고른 것과 하는 중인 것에만, 모서리는 둥글게. 누르는 으뜸 단추·스위치·고르는 조각은 오른쪽 아래를 비스듬히 자른다(Snip, 1065 사용자).
    @JvmField var BG = 0xFFF4EFE4.toInt()        // 바탕
    @JvmField var SURFACE = 0xFFFBF8F2.toInt()   // 떠 있는 창
    @JvmField var SURFACE2 = 0xFFE6DDC9.toInt()  // 단추·칸
    @JvmField var ON = 0xFF1A1A1A.toInt()        // 글자·아이콘(펜 잉크)
    @JvmField var DIM = 0xFF6B6253.toInt()       // 흐린 글자
    @JvmField var ACCENT = 0xFF1A1A1A.toInt()    // 켜진 것: 잉크로 칠함
    @JvmField var ON_ACCENT = 0xFFFBF8F2.toInt() // 켜진 것 위의 글자
    @JvmField var DIM_ACCENT = 0xFFC9BFA9.toInt()// 켜진 것 위의 흐린 글자
    @JvmField var DANGER = 0xFF9A2F24.toInt()
    @JvmField var DANGER_PALE = 0xFFF7E1DC.toInt()
    /** 고른 것을 두르는 선(쪽은 늘 흰 종이라 낮·밤이 같다). 바탕은 옅게 */
    const val SELECT = 0xFF1F7A6B.toInt()
    const val SELECT_PALE = 0x381F7A6B
    @JvmField var KEY = 0xFF1F7A6B.toInt()       // 고른 것·하는 중
    @JvmField var KEY_PALE = 0xFFDCEBE6.toInt()  // 고른 것의 바탕
    @JvmField var LINE = 0x1F1A1A1A              // 가는 구분선
    const val FOLD = 0xFF8D877B.toInt()          // 스캔하기 단추의 접힌 귀퉁이(로고 종이와 같은 색)
    @JvmField var NIGHT = false

    fun isNight(ctx: Context) =
        (ctx.resources.configuration.uiMode and android.content.res.Configuration.UI_MODE_NIGHT_MASK) ==
            android.content.res.Configuration.UI_MODE_NIGHT_YES

    /** 낮/밤 색을 고른다(각 화면 onCreate 맨 앞에서). */
    fun applyTheme(ctx: Context) {
        NIGHT = isNight(ctx)
        if (NIGHT) {
            BG = 0xFF151514.toInt(); SURFACE = 0xFF242321.toInt(); SURFACE2 = 0xFF34322E.toInt()
            KEY = 0xFF7FCDBC.toInt(); KEY_PALE = 0xFF25423C.toInt()
            ON = 0xFFECE8E0.toInt(); DIM = 0xFFA8A297.toInt(); ACCENT = 0xFFECE8E0.toInt(); ON_ACCENT = 0xFF1A1A1A.toInt()
            DIM_ACCENT = 0xFF5F584B.toInt(); DANGER = 0xFFE09A8C.toInt(); DANGER_PALE = 0xFF4A2B26.toInt(); LINE = 0x26ECE8E0
        } else {
            BG = 0xFFF4F2ED.toInt(); SURFACE = 0xFFFFFFFF.toInt(); SURFACE2 = 0xFFE9E6DE.toInt()
            KEY = 0xFF1F7A6B.toInt(); KEY_PALE = 0xFFDCEBE6.toInt()
            ON = 0xFF1A1A1A.toInt(); DIM = 0xFF6A655B.toInt(); ACCENT = 0xFF1A1A1A.toInt(); ON_ACCENT = 0xFFFBF8F2.toInt()
            DIM_ACCENT = 0xFFC9BFA9.toInt(); DANGER = 0xFF9A2F24.toInt(); DANGER_PALE = 0xFFF7E1DC.toInt(); LINE = 0x1F1A1A1A
        }
    }

    /**
     * 모서리가 둥근 칸. [cut]은 모서리 반지름(px).
     */
    class Box(private val fill: Int, private val cut: Float,
                  private val stroke: Int = 0, private val strokeW: Float = 0f) : android.graphics.drawable.Drawable() {
        private val fillPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = fill }
        private val pen = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            color = stroke; style = android.graphics.Paint.Style.STROKE; strokeWidth = strokeW
        }
        private var outline = android.graphics.Path()
        private var rad = 0f

        override fun onBoundsChange(b: android.graphics.Rect) {
            super.onBoundsChange(b)
            val s = strokeW / 2
            val l = b.left + s; val t = b.top + s; val r = b.right - s; val bt = b.bottom - s
            val c = minOf(cut, (r - l) / 2, (bt - t) / 2).coerceAtLeast(0f)
            outline = android.graphics.Path().apply { addRoundRect(l, t, r, bt, c, c, android.graphics.Path.Direction.CW) }
            rad = c
        }
        override fun draw(cv: android.graphics.Canvas) {
            if (Color.alpha(fill) > 0) cv.drawPath(outline, fillPaint)
            if (strokeW > 0) cv.drawPath(outline, pen)
        }
        /** 그림자(elevation)가 접힌 모양을 따라가게 */
        override fun getOutline(o: android.graphics.Outline) {
            if (outline.isEmpty) return
            o.setRoundRect(bounds, rad)
            if (Color.alpha(fill) == 0) o.alpha = 0f      // 모양은 알려 준다. 비워 두면 물결을 자를 때 안의 아이콘까지 통째로 잘린다
        }
        override fun setAlpha(alpha: Int) {
            fillPaint.alpha = Color.alpha(fill) * alpha / 255
            pen.alpha = Color.alpha(stroke) * alpha / 255; invalidateSelf()
        }
        override fun setColorFilter(cf: android.graphics.ColorFilter?) {
            fillPaint.colorFilter = cf; pen.colorFilter = cf
        }
        @Deprecated("Deprecated in Java")
        override fun getOpacity() = android.graphics.PixelFormat.TRANSLUCENT
    }

    fun foldPath(l: Float, t: Float, r: Float, b: Float, c: Float) = android.graphics.Path().apply {
        moveTo(l, t); lineTo(r, t); lineTo(r, b - c); lineTo(r - c, b); lineTo(l, b); close()
    }

    /** 칸의 바탕이 왼쪽부터 차오르는 칸(앱 업데이트, 1066 사용자: "뒤에 바가 차는 것"). [to]로 갈 곳만 알려 주면 부드럽게 따라간다. 음수면 비운다 */
    class Tank(private val fill: Int, private val water: Int, private val rad: Float) : android.graphics.drawable.Drawable() {
        private val p = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG)
        private val path = android.graphics.Path()
        private var goal = 0f
        private var shown = 0f
        private var last = 0L

        fun to(f: Float) {
            if (f < 0f || f < shown) shown = f.coerceIn(0f, 1f)     // 비우거나 처음부터 다시 받을 때는 바로
            goal = f.coerceIn(0f, 1f); last = 0L
            invalidateSelf()
        }
        override fun onBoundsChange(b: android.graphics.Rect) {
            val c = minOf(rad, b.width() / 2f, b.height() / 2f)
            path.reset(); path.addRoundRect(android.graphics.RectF(b), c, c, android.graphics.Path.Direction.CW)
        }
        override fun draw(cv: android.graphics.Canvas) {
            val now = android.os.SystemClock.uptimeMillis()
            val dt = if (last == 0L) 16L else (now - last).coerceIn(0, 100)
            last = now
            shown += (goal - shown) * (1 - kotlin.math.exp(-dt / 250f))
            if (goal - shown < 0.0005f) shown = goal
            p.color = fill; cv.drawPath(path, p)
            if (shown > 0f) {
                // 둥근 칸과 같은 테두리에 맞춰 자른다: 잘라 낸 자리도 매끈하게(clipPath는 계단이 진다)
                val w = android.graphics.Path().apply { addRect(bounds.left.toFloat(), bounds.top.toFloat(), bounds.left + bounds.width() * shown, bounds.bottom.toFloat(), android.graphics.Path.Direction.CW) }
                w.op(path, android.graphics.Path.Op.INTERSECT)
                p.color = water; cv.drawPath(w, p)
            }
            if (shown != goal) invalidateSelf()
        }
        override fun setAlpha(alpha: Int) {}
        override fun setColorFilter(cf: android.graphics.ColorFilter?) { p.colorFilter = cf }
        @Deprecated("Deprecated in Java")
        override fun getOpacity() = android.graphics.PixelFormat.TRANSLUCENT
    }

    /** 누르는 동안 살짝 어두워지게 */
    fun <T : View> press(v: T): T = v.apply {
        foreground = android.graphics.drawable.RippleDrawable(ColorStateList.valueOf(0x24808080), null, Box(Color.WHITE, dp(context, 12f)))
        post {                                                    // 물결이 칸의 모서리를 따라간다
            val b = background
            if (b is Box) clipToOutline = true
            if (b is Snip) foreground = android.graphics.drawable.RippleDrawable(ColorStateList.valueOf(0x24808080), null, b.same())
        }
    }

    fun dp(ctx: Context, v: Float) = v * ctx.resources.displayMetrics.density
    fun dpi(ctx: Context, v: Int) = (v * ctx.resources.displayMetrics.density + 0.5f).toInt()

    /** 굵은 글자: 아주 굵은 것(700)보다 한 단계 가벼운 굵기로 */
    val STRONG: Typeface = if (android.os.Build.VERSION.SDK_INT >= 28) Typeface.create(Typeface.DEFAULT, 600, false) else Typeface.DEFAULT_BOLD

    /** 칸 바탕: 모서리가 둥근 칸 */
    fun round(color: Int, radius: Float, stroke: Int = 0, strokeW: Int = 0): android.graphics.drawable.Drawable =
        Box(color, radius, stroke, strokeW.toFloat())

    /** 한글 낱말 가운데서 줄이 바뀌지 않게 글자 사이에 보이지 않는 이음표(U+2060)를 넣는다. 화면에 보이는 글에만 쓴다 */
    fun whole(s: CharSequence): String = s.toString().replace(JOIN, "\u2060")
    private val JOIN = Regex("(?<=[가-힣])(?=[^\\s\u2060])|(?<=[^\\s\u2060])(?=[가-힣])")
    /** setText를 부를 때마다 whole을 거치게 한다 */
    val wholeWords = arrayOf(android.text.InputFilter { src, a, b, _, _, _ -> if (src is android.text.Spanned) null else whole(src.subSequence(a, b)) })
    fun AlertDialog.Builder.say(s: CharSequence): AlertDialog.Builder = setMessage(whole(s))

    fun text(ctx: Context, s: String, size: Float = 15f, color: Int = ON, bold: Boolean = false) = TextView(ctx).apply {
        filters = wholeWords; text = s; textSize = size; setTextColor(color)
        if (bold) typeface = STRONG
    }

    /** kind: 0 채움(강조), 1 옅은 채움, 2 글자만 */
    fun button(ctx: Context, label: String, kind: Int = 1, onClick: (View) -> Unit): Button = Button(ctx).apply {
        text = label
        isAllCaps = false
        textSize = 14f
        stateListAnimator = null
        minHeight = 0; minimumHeight = 0; minWidth = 0; minimumWidth = 0
        val r = dp(ctx, 12f)
        typeface = STRONG
        val (bg, fg) = when (kind) {
            0 -> ACCENT to ON_ACCENT
            1 -> SURFACE2 to ON
            else -> Color.TRANSPARENT to ACCENT
        }
        background = if (kind == 0) Snip(bg, r, dp(ctx, 11f)) else round(bg, r)
        press(this)
        setTextColor(fg)
        val ph = dpi(ctx, 16); val pv = dpi(ctx, 9)
        setPadding(ph, pv, ph, pv)
        setOnClickListener(onClick)
    }

    /** 도구 단추(눌림 상태 표시) */
    fun toolButton(ctx: Context, label: String, onClick: (View) -> Unit): Button = button(ctx, label, 1, onClick).apply {
        val ph = dpi(ctx, 12); val pv = dpi(ctx, 7)
        setPadding(ph, pv, ph, pv)
        textSize = 14f
    }

    fun setActive(b: View, on: Boolean) {
        val ctx = b.context
        (b as? Button)?.let {
            it.background = round(if (on) KEY_PALE else SURFACE2, dp(ctx, 12f))
            it.setTextColor(if (on) KEY else ON)
        }
        (b as? ImageButton)?.let {
            it.background = round(if (on) KEY_PALE else Color.TRANSPARENT, dp(ctx, 14f))
            it.imageTintList = ColorStateList.valueOf(if (on) KEY else ON)
        }
    }

    /** 아이콘 단추. 길게 누르면(또는 펜을 올리면) 이름이 뜬다. */
    fun icon(ctx: Context, res: Int, desc: String, size: Int = 44, onClick: (View) -> Unit): ImageButton = ImageButton(ctx).apply {
        setImageResource(res)
        imageTintList = ColorStateList.valueOf(ON)
        background = round(Color.TRANSPARENT, dp(ctx, 12f))
        scaleType = ImageView.ScaleType.CENTER
        contentDescription = desc
        if (android.os.Build.VERSION.SDK_INT >= 26) tooltipText = desc
        val p = dpi(ctx, 8)
        setPadding(p, p, p, p)
        layoutParams = LinearLayout.LayoutParams(dpi(ctx, size), dpi(ctx, size))
        press(this)
        setOnClickListener(onClick)
    }

    /** 아이콘 + 짧은 이름(내보내기 고르기 등에 쓰는 큰 칸). 켜고 끌 수 있다. */
    fun tile(ctx: Context, res: Int, label: String, on: Boolean = false, onClick: (View) -> Unit): LinearLayout = col(ctx).apply {
        gravity = Gravity.CENTER
        val p = dpi(ctx, 8)
        setPadding(p, p, p, p)
        addView(ImageView(ctx).apply {
            setImageResource(res)
            layoutParams = LinearLayout.LayoutParams(dpi(ctx, 28), dpi(ctx, 28))
        })
        addView(text(ctx, label, 12f).apply { gravity = Gravity.CENTER; setPadding(0, dpi(ctx, 4), 0, 0) })
        setOnClickListener(onClick)
        setTileOn(this, on)
    }

    fun setTileOn(t: LinearLayout, on: Boolean) {
        val ctx = t.context
        t.isSelected = on
        t.background = round(if (on) KEY_PALE else SURFACE2, dp(ctx, 16f))
        (t.getChildAt(0) as? ImageView)?.imageTintList = ColorStateList.valueOf(if (on) KEY else ON)
        (t.getChildAt(1) as? TextView)?.setTextColor(if (on) KEY else ON)
    }

    /**
     * 단추 아래에 작은 창(색 고르기·굵기 고르기 등)을 띄운다. 화면 밖으로 나가지 않게 자리와 크기를 맞추고,
     * 다 들어가지 않으면 안에서 위아래로 밀어 본다. 내용이 바뀌면 [fitPopup]을 다시 부른다.
     */
    fun popup(anchor: View, content: View, focus: Boolean = true): PopupWindow {   // focus=false: 자판을 그대로 둔다
        val ctx = anchor.context
        val box = LinearLayout(ctx).apply {
            background = round(SURFACE, dp(ctx, 24f), if (NIGHT) LINE else 0, if (NIGHT) dpi(ctx, 1) else 0)
            val p = dpi(ctx, 10)
            setPadding(p, p, p, p)
            addView(android.widget.ScrollView(ctx).apply { isVerticalScrollBarEnabled = false; addView(content) })
        }
        return PopupWindow(box, 1, 1, focus).apply {
            elevation = dp(ctx, 8f)
            isOutsideTouchable = true
            val (x, y) = fitPopup(this, anchor)
            showAtLocation(anchor, Gravity.NO_GRAVITY, x, y)
        }
    }

    /** 작은 창의 크기를 내용에 맞추고 놓을 자리(창 좌표)를 돌려준다. 이미 떠 있으면 그 자리로 옮긴다. */
    fun fitPopup(pw: PopupWindow, anchor: View): Pair<Int, Int> {
        val ctx = anchor.context
        val root = anchor.rootView
        val r = android.graphics.Rect(); root.getWindowVisibleDisplayFrame(r)
        val off = IntArray(2); root.getLocationOnScreen(off)
        r.offset(-off[0], -off[1])
        val at = IntArray(2); anchor.getLocationInWindow(at)
        val edge = dpi(ctx, 8); val gap = dpi(ctx, 4)
        val maxW = r.width() - 2 * edge
        val below = r.bottom - edge - (at[1] + anchor.height + gap)
        val above = at[1] - gap - (r.top + edge)
        val v = pw.contentView
        v.measure(View.MeasureSpec.makeMeasureSpec(maxW, View.MeasureSpec.AT_MOST), View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED))
        val w = v.measuredWidth.coerceAtMost(maxW)
        val down = v.measuredHeight <= below || below >= above
        val h = v.measuredHeight.coerceAtMost(if (down) below else above)
        val x = (at[0] + anchor.width / 2 - w / 2).coerceIn(r.left + edge, maxOf(r.left + edge, r.right - edge - w))
        val y = if (down) at[1] + anchor.height + gap else at[1] - gap - h
        pw.width = w; pw.height = h
        if (pw.isShowing) pw.update(x, y, w, h)
        return x to y
    }

    /** 색 동그라미 */
    fun swatch(ctx: Context, color: Int, selected: Boolean, onClick: (View) -> Unit): View = View(ctx).apply {
        val d = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(color)
            setStroke(dpi(ctx, if (selected) 3 else 1), if (selected) KEY else LINE)
        }
        background = d
        contentDescription = String.format("#%06X", color and 0xFFFFFF)
        layoutParams = LinearLayout.LayoutParams(dpi(ctx, 36), dpi(ctx, 36)).apply { setMargins(dpi(ctx, 4), dpi(ctx, 4), dpi(ctx, 4), dpi(ctx, 4)) }
        setOnClickListener(onClick)
    }

    /** 굵기 점(실제 굵기를 그림으로 보여 준다) */
    fun widthDot(ctx: Context, px: Float, color: Int, selected: Boolean, onClick: (View) -> Unit): View = LinearLayout(ctx).apply {
        gravity = Gravity.CENTER
        background = round(if (selected) KEY_PALE else Color.TRANSPARENT, dp(ctx, 12f))
        layoutParams = LinearLayout.LayoutParams(dpi(ctx, 44), dpi(ctx, 44)).apply { setMargins(dpi(ctx, 2), 0, dpi(ctx, 2), 0) }
        val d = (dp(ctx, 4f) + px * dp(ctx, 1.6f)).toInt().coerceAtMost(dpi(ctx, 34))
        addView(View(ctx).apply {
            background = GradientDrawable().apply { shape = GradientDrawable.OVAL; setColor(color) }
            layoutParams = LinearLayout.LayoutParams(d, d)
        })
        setOnClickListener(onClick)
    }

    /** 아래에서 올라오는 메뉴: 아이콘 + 이름 한 줄씩 */
    fun sheet(a: Activity, title: String, entries: List<Triple<Int, String, () -> Unit>>) {
        val dlg = android.app.Dialog(a, R.style.Scanote_Sheet)
        val list = col(a).apply { setPadding(0, dpi(a, 10), 0, dpi(a, 16)) }
        list.addView(View(a).apply { background = Box(LINE, dp(a, 2f)) },       // 끌어 내릴 수 있다는 손잡이
            LinearLayout.LayoutParams(dpi(a, 36), dpi(a, 4)).apply { gravity = Gravity.CENTER_HORIZONTAL; bottomMargin = dpi(a, 14) })
        list.addView(text(a, title, 20f, bold = true).apply { setPadding(dpi(a, 24), 0, dpi(a, 24), dpi(a, 8)) })
        for ((res, label, act) in entries) list.addView(press(row(a)).apply {
            setPadding(dpi(a, 24), 0, dpi(a, 24), 0)
            val c = if (res == R.drawable.ic_delete) DANGER else ON
            addView(ImageView(a).apply { setImageResource(res); imageTintList = ColorStateList.valueOf(c) },
                LinearLayout.LayoutParams(dpi(a, 24), dpi(a, 24)).apply { marginEnd = dpi(a, 18) })
            addView(text(a, label, 16f, c))
            contentDescription = label
            setOnClickListener { dlg.dismiss(); act() }
        }, LinearLayout.LayoutParams(-1, dpi(a, 52)))
        dlg.setContentView(android.widget.ScrollView(a).apply {
            // 위쪽 모서리만 둥글다(아래는 화면 끝에 붙는다)
            val q = dp(a, 28f)
            background = GradientDrawable().apply { setColor(SURFACE); cornerRadii = floatArrayOf(q, q, q, q, 0f, 0f, 0f, 0f) }
            isVerticalScrollBarEnabled = false
            addView(list)
        })
        dlg.window?.apply {
            setGravity(Gravity.BOTTOM)
            val wide = a.resources.configuration.screenWidthDp
            setLayout(if (wide >= 600) dpi(a, 420) else ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            navigationBarColor = SURFACE
        }
        dlg.show()
        Press.install(dlg.window)
    }

    /**
     * 나눔 단추(변환본|스캔|원본, 최근 순|이름 순): 한 칸 안에 여럿, 고른 것만 잉크로 칠한다.
     * 아이콘이 없으면 글자만. pick(i)는 사용자가 누를 때만 부른다(set(i)는 조용히 표시만).
     */
    class Seg(ctx: Context, private val items: List<Pair<Int?, String>>, size: Float = 14f, h: Int = 40,
              private val fill: Boolean = false, private val pick: (Int) -> Unit) : LinearLayout(ctx) {
        private val cells = ArrayList<LinearLayout>()
        private val p = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG)
        private val path = android.graphics.Path()
        private var from = -1
        private var t = 1f
        private var run: android.animation.ValueAnimator? = null
        var index = -1
            private set
        init {
            orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            if (!fill) background = Snip(Ui.SURFACE2, Ui.dp(ctx, 12f), Ui.dp(ctx, 11f))
            val q = Ui.dpi(ctx, 3); setPadding(q, q, q, q)
            for ((k, it) in items.withIndex()) {
                val (res, label) = it
                val c = Ui.row(ctx, Gravity.CENTER).apply {
                    if (fill) setPadding(0, 0, 0, 0) else setPadding(Ui.dpi(ctx, 12), 0, Ui.dpi(ctx, if (res != null) 14 else 12), 0)
                    if (res != null) addView(ImageView(ctx).apply { setImageResource(res) },
                        LinearLayout.LayoutParams(Ui.dpi(ctx, 20), Ui.dpi(ctx, 20)).apply { if (label.isNotEmpty()) marginEnd = Ui.dpi(ctx, 6) })
                    if (label.isNotEmpty()) addView(Ui.text(ctx, label, size, Ui.ON, bold = true).apply { isSingleLine = true })
                    contentDescription = label
                    setOnClickListener { set(k); pick(k) }
                }
                cells += c
                addView(c, if (!fill) LinearLayout.LayoutParams(-2, Ui.dpi(ctx, h - 6)) else if (label.isEmpty()) LinearLayout.LayoutParams(Ui.dpi(ctx, 54), Ui.dpi(ctx, h - 6)) else LinearLayout.LayoutParams(0, Ui.dpi(ctx, h - 6), 1f))
            }
        }
        /** 칸의 아이콘을 바꾼다(모드 바의 대표 칸) */
        fun icon(k: Int, res: Int, desc: String) { (cells[k].getChildAt(0) as? ImageView)?.setImageResource(res); cells[k].contentDescription = desc }

        fun set(i: Int) {
            if (i != index) {
                run?.cancel()
                from = index; index = i
                if (from in cells.indices && i in cells.indices && isShown) {
                    var hit = false
                    t = 0f
                    run = android.animation.ValueAnimator.ofFloat(0f, 1f).apply {
                        duration = Press.MS; interpolator = android.view.animation.LinearInterpolator()
                        addUpdateListener { t = it.animatedValue as Float; if (!hit && t >= Press.HIT) { hit = true; Press.hit(this@Seg) }; invalidate() }
                        start()
                    }
                } else t = 1f
            }
            for ((k, c) in cells.withIndex()) {
                val on = k == i
                c.isSelected = on
                (c.getChildAt(0) as? ImageView)?.imageTintList = ColorStateList.valueOf(if (on) Ui.KEY else Ui.DIM)
                (c.getChildAt(c.childCount - 1) as? TextView)?.setTextColor(if (on) Ui.ON else Ui.DIM)
            }
            invalidate()
        }
        /** 고른 칸의 종이 조각: 앞 칸에서 달려와 부딪친다(스위치와 같은 움직임) */
        override fun dispatchDraw(c: android.graphics.Canvas) {
            val b = cells.getOrNull(index)
            if (b != null && b.width > 0) {
                val a = cells.getOrNull(from) ?: b
                val (lead, tail, shake) = Press.slide(t)
                val right = b.left >= a.left
                fun at(x: Int, y: Int, k: Float) = x + (y - x) * k
                val d = Ui.dp(context, 1f); val sq = shake * 3 * d
                val l = at(a.left, b.left, if (right) tail else lead) + if (right) sq else 0f
                val r = at(a.right, b.right, if (right) lead else tail) - if (right) 0f else sq
                p.color = Ui.SURFACE
                c.drawPath(snip(path, l, b.top - sq * 0.25f, r, b.bottom + sq * 0.25f, 9 * d, 9 * d), p)
            }
            super.dispatchDraw(c)
        }
    }

    /** 도구 묶음 칸(펜·형광펜·지우개… 를 한 칸에 모아 보이게) */
    fun group(ctx: Context) = row(ctx).apply {
        floating(this)
        val p = dpi(ctx, 6); setPadding(p, p, p, p)
    }

    /** 가장 중요한 단추(저장 등): 잉크로 칠한 칸 + 아이콘 + 이름 */
    fun primary(ctx: Context, res: Int, label: String, onClick: (View) -> Unit) = row(ctx, Gravity.CENTER).apply {
        background = Snip(ACCENT, dp(ctx, 12f), dp(ctx, 12f))
        press(this)
        setPadding(dpi(ctx, 14), 0, dpi(ctx, 18), 0)
        addView(ImageView(ctx).apply { setImageResource(res); imageTintList = ColorStateList.valueOf(ON_ACCENT) },
            LinearLayout.LayoutParams(dpi(ctx, 22), dpi(ctx, 22)).apply { marginEnd = dpi(ctx, 8) })
        addView(text(ctx, label, 15f, ON_ACCENT, bold = true))
        contentDescription = label
        if (android.os.Build.VERSION.SDK_INT >= 26) tooltipText = label
        setOnClickListener(onClick)
    }

    /** 이름이 붙은 아이콘 단추(떠 있는 막대용): 아이콘 위, 작은 이름 아래 */
    fun labeled(ctx: Context, res: Int, label: String, desc: String = label, danger: Boolean = false,
                onClick: (View) -> Unit) = col(ctx).apply {
        gravity = Gravity.CENTER
        val col = if (danger) DANGER else ON
        addView(ImageView(ctx).apply { setImageResource(res); imageTintList = ColorStateList.valueOf(col) },
            LinearLayout.LayoutParams(dpi(ctx, 24), dpi(ctx, 24)))
        addView(text(ctx, label, 11f, if (danger) DANGER else DIM).apply { isSingleLine = true; gravity = Gravity.CENTER; setPadding(0, dpi(ctx, 2), 0, 0) }, LinearLayout.LayoutParams(-2, -2))   // 글자 너비만큼(꽉 채우기로 두면 아이콘 너비에 맞춰 잘린다)
        setPadding(dpi(ctx, 8), dpi(ctx, 6), dpi(ctx, 8), dpi(ctx, 4))
        minimumWidth = dpi(ctx, 52)
        press(this)
        contentDescription = desc
        if (android.os.Build.VERSION.SDK_INT >= 26) tooltipText = desc
        setOnClickListener(onClick)
    }

    /** 가는 진행 막대 */
    fun bar(ctx: Context) = android.widget.ProgressBar(ctx, null, android.R.attr.progressBarStyleHorizontal).apply {
        max = 4000
        progressDrawable = barDrawable(ctx)
        minimumHeight = 0
    }

    fun barDrawable(ctx: Context): android.graphics.drawable.Drawable {
        val r = dp(ctx, 3f)
        return android.graphics.drawable.LayerDrawable(arrayOf(Box(SURFACE2, r),
            android.graphics.drawable.ClipDrawable(Box(KEY, r), Gravity.START, android.graphics.drawable.ClipDrawable.HORIZONTAL)
        )).apply { setId(0, android.R.id.background); setId(1, android.R.id.progress) }
    }

    /**
     * 켜고 끄는 스위치(1065, 사용자: 2차 화면의 네모 스위치가 마음에 들었다. 둥근 화면에 어울리면서 더 각지게, 타격감 있게).
     * 오른쪽 아래를 비스듬히 자른 네모 칸 안에서 종이 조각이 달려가 벽에 부딪치고 되튄다.
     */
    class Toggle(ctx: Context) : android.widget.CompoundButton(ctx) {
        private val p = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG)
        private val path = android.graphics.Path()
        private var t = 1f                     // 움직임의 진행
        private var run: android.animation.ValueAnimator? = null
        init { isClickable = true; isFocusable = true }
        override fun onMeasure(w: Int, h: Int) = setMeasuredDimension(Ui.dpi(context, 56), Ui.dpi(context, 32))
        override fun onDraw(c: android.graphics.Canvas) {
            val d = Ui.dp(context, 1f); val m = 2 * d                      // 둘레 2dp는 부딪칠 때 밀릴 자리
            val (lead, tail, shake) = Press.slide(t)
            val dir = if (isChecked) 1 else -1
            val x0 = m + shake * 2.4f * d * dir; val y0 = m; val w = width - 2 * m; val h = height - 2 * m; val k = 4 * d
            val on = if (isChecked) lead else 1 - lead
            p.color = mix(Ui.SURFACE2, Ui.KEY, on)
            c.drawPath(snip(path, x0, y0, x0 + w, y0 + h, 8 * d, 9 * d), p)
            val s = h - 2 * k; val a = x0 + k; val b = x0 + w - k - s      // 꺼짐·켜짐 자리의 왼쪽
            val l: Float; val r: Float
            if (isChecked) { l = a + (b - a) * tail; r = a + (b - a) * lead + s } else { l = b - (b - a) * lead; r = b - (b - a) * tail + s }
            val squash = shake * 3f * d                                     // 부딪치면 벽 쪽으로 납작해졌다 펴진다
            p.color = mix(Ui.DIM, Ui.SURFACE, on)
            c.drawPath(snip(path, if (isChecked) l + squash else l, y0 + k - squash * 0.25f, if (isChecked) r else r - squash, y0 + k + s + squash * 0.25f, 5 * d, 6 * d), p)
        }
        override fun setChecked(v: Boolean) {
            val was = isChecked
            super.setChecked(v)
            if (v == was) return
            run?.cancel()
            if (!isAttachedToWindow || !isShown) { t = 1f; invalidate(); return }
            var hit = false
            t = 0f
            run = android.animation.ValueAnimator.ofFloat(0f, 1f).apply {
                duration = Press.MS; interpolator = android.view.animation.LinearInterpolator()
                addUpdateListener { t = it.animatedValue as Float; if (!hit && t >= Press.HIT) { hit = true; Press.hit(this@Toggle, v) }; invalidate() }
                start()
            }
        }
        override fun getAccessibilityClassName(): CharSequence = android.widget.Switch::class.java.name
    }

    /** 이름 묻기: 어디서나 같은 창. 키보드의 확인을 눌러도 된다 */
    fun askName(a: android.app.Activity, title: String, start: String, hint: String, ok: String, done: (String) -> Unit) {
        val e = android.widget.EditText(a).apply { setText(start); this.hint = hint; isSingleLine = true; imeOptions = android.view.inputmethod.EditorInfo.IME_ACTION_DONE; setSelectAllOnFocus(true); selectAll() }
        val d = android.app.AlertDialog.Builder(a).setTitle(title).setView(android.widget.FrameLayout(a).apply { val q = dpi(a, 20); setPadding(q, q / 4, q, 0); addView(e) })
            .setPositiveButton(ok) { _, _ -> done(e.text.toString().replace("\n", " ").trim()) }.setNegativeButton("취소", null).create()
        e.setOnEditorActionListener { _, _, _ -> d.getButton(android.app.AlertDialog.BUTTON_POSITIVE).performClick(); true }
        d.window?.setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE or android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE)
        d.show(); e.requestFocus()
    }

    fun mix(a: Int, b: Int, t: Float): Int = androidx.core.graphics.ColorUtils.blendARGB(a, b, t.coerceIn(0f, 1f))

    /** 오른쪽 아래를 [cut]만큼 비스듬히 자른 둥근 네모. 잘린 두 모서리도 살짝 굴린다(로고 종이의 접힌 귀퉁이) */
    fun snip(o: android.graphics.Path, l: Float, t: Float, r: Float, b: Float, rad: Float, cut: Float): android.graphics.Path {
        val q = minOf(rad, (r - l) / 2, (b - t) / 2); val c = minOf(cut, (r - l) * 0.45f, (b - t) * 0.45f); val e = minOf(c * 0.35f, q)
        o.rewind()
        o.moveTo(l + q, t); o.lineTo(r - q, t); o.quadTo(r, t, r, t + q)
        o.lineTo(r, b - c - e); o.quadTo(r, b - c, r - e * 0.7f, b - c + e * 0.7f)
        o.lineTo(r - c + e * 0.7f, b - e * 0.7f); o.quadTo(r - c, b, r - c - e, b)
        o.lineTo(l + q, b); o.quadTo(l, b, l, b - q); o.lineTo(l, t + q); o.quadTo(l, t, l + q, t); o.close()
        return o
    }

    /** 오른쪽 아래가 잘린 칸. 으뜸 단추·고르는 조각에만 쓴다. [fold]가 있으면 접힌 면을 그 색으로 */
    class Snip(private val fill: Int, private val rad: Float, private val cut: Float, private val fold: Int = 0) : android.graphics.drawable.Drawable() {
        private val p = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = fill }
        private val path = android.graphics.Path()
        private val flap = android.graphics.Path()
        override fun onBoundsChange(b: android.graphics.Rect) {
            super.onBoundsChange(b)
            snip(path, b.left.toFloat(), b.top.toFloat(), b.right.toFloat(), b.bottom.toFloat(), rad, cut)
            // 접힌 면: 긴 변이 잘린 선과 똑같이 겹치는 직각삼각형, 안쪽 귀만 조금 둥글게
            val r = b.right.toFloat(); val d = b.bottom.toFloat(); val k = cut * 0.245f; val q = cut * 0.2f; val x = r - cut + k; val y = d - cut + k
            flap.rewind(); flap.moveTo(r - k, y); flap.lineTo(x + q, y); flap.quadTo(x, y, x, y + q); flap.lineTo(x, d - k); flap.close()
        }
        override fun draw(c: android.graphics.Canvas) {
            p.color = fill; c.drawPath(path, p)
            if (fold != 0) { p.color = fold; c.drawPath(flap, p) }
        }
        override fun getOutline(o: android.graphics.Outline) { o.setRoundRect(bounds, rad) }
        fun same() = Snip(Color.WHITE, rad, cut)
        override fun setAlpha(a: Int) { p.alpha = a }
        override fun setColorFilter(f: android.graphics.ColorFilter?) { p.colorFilter = f }
        @Deprecated("Deprecated in Java")
        override fun getOpacity() = android.graphics.PixelFormat.TRANSLUCENT
    }

    /** 쪽 위에 떠 있는 칸(고치기 막대·알림): 밝은 칸 + 그림자 */
    fun floating(v: View, fill: Int = SURFACE) {
        val ctx = v.context
        v.background = round(fill, dp(ctx, 22f), if (NIGHT && fill == SURFACE) LINE else 0, if (NIGHT && fill == SURFACE) dpi(ctx, 1) else 0)
        v.elevation = dp(ctx, 6f)
        if (android.os.Build.VERSION.SDK_INT >= 28) { v.outlineSpotShadowColor = 0x66000000; v.outlineAmbientShadowColor = 0x33000000 }
    }

    /** 칩(작은 켜고 끄는 단추) */
    fun chip(ctx: Context, label: String, on: Boolean, onClick: (View) -> Unit): Button = button(ctx, label, 1, onClick).apply {
        val ph = dpi(ctx, 12); val pv = dpi(ctx, 6)
        setPadding(ph, pv, ph, pv)
        textSize = 13f
        setActive(this, on)
    }

    fun row(ctx: Context, gravity: Int = Gravity.CENTER_VERTICAL) = LinearLayout(ctx).apply {
        orientation = LinearLayout.HORIZONTAL; this.gravity = gravity
    }

    fun col(ctx: Context) = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL }

    fun lp(w: Int = ViewGroup.LayoutParams.WRAP_CONTENT, h: Int = ViewGroup.LayoutParams.WRAP_CONTENT, weight: Float = 0f,
           margin: Int = 0) = LinearLayout.LayoutParams(w, h, weight).apply { setMargins(margin, margin, margin, margin) }

    fun toast(ctx: Context, s: String) = Toast.makeText(ctx, whole(s), Toast.LENGTH_LONG).show()

    fun choose(ctx: Context, title: String, items: List<String>, pick: (Int) -> Unit) {
        AlertDialog.Builder(ctx).setTitle(title).setItems(items.toTypedArray()) { _, i -> pick(i) }.show()
    }

    fun uriFor(ctx: Context, f: File): Uri = FileProvider.getUriForFile(ctx, ctx.packageName + ".files", f)

    /** 다른 앱으로 보내기·열기 */
    fun share(a: Activity, f: File, mime: String) {
        val i = Intent(Intent.ACTION_SEND).setType(mime)
            .putExtra(Intent.EXTRA_STREAM, uriFor(a, f))
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        a.startActivity(Intent.createChooser(i, "보내기"))
    }

    fun open(a: Activity, f: File, mime: String) {
        val i = Intent(Intent.ACTION_VIEW).setDataAndType(uriFor(a, f), mime)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try {
            a.startActivity(Intent.createChooser(i, "열 앱 고르기"))
        } catch (e: Exception) {
            toast(a, "열 수 있는 앱이 없어요")
        }
    }

    /** 기기의 원하는 폴더에 저장(파일 앱 화면이 뜬다). 결과는 onActivityResult의 requestCode로 받는다. */
    fun createDocument(a: Activity, name: String, mime: String, requestCode: Int) {
        val i = Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType(mime)
            .putExtra(Intent.EXTRA_TITLE, name)
        a.startActivityForResult(i, requestCode)
    }

    fun copyTo(a: Activity, src: File, uri: Uri) {
        try {
            a.contentResolver.openOutputStream(uri)?.use { o -> src.inputStream().use { it.copyTo(o) } }
            toast(a, "저장했어요")
        } catch (e: Exception) {
            toast(a, "저장하지 못했어요")
        }
    }
}
