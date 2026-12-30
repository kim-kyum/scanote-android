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
    // 앱 아이콘(dev/make_icon.py)과 같은 색: 낮에는 밝은 종이 + 잉크, 다크 모드에서는 짙은 회색 + 베이지.
    // 1049부터 테두리 없이: 칸은 색 면으로만 나누고, 로고 종이처럼 오른쪽 아래 귀퉁이만 접는다(FoldBox). 바탕에는 그물(NetView).
    @JvmField var BG = 0xFFF4EFE4.toInt()        // 바탕
    @JvmField var SURFACE = 0xFFFBF8F2.toInt()   // 떠 있는 창
    @JvmField var SURFACE2 = 0xFFE6DDC9.toInt()  // 단추·칸
    @JvmField var ON = 0xFF1A1A1A.toInt()        // 글자·아이콘(펜 잉크)
    @JvmField var DIM = 0xFF6B6253.toInt()       // 흐린 글자
    @JvmField var ACCENT = 0xFF1A1A1A.toInt()    // 켜진 것: 잉크로 칠함
    @JvmField var ON_ACCENT = 0xFFFBF8F2.toInt() // 켜진 것 위의 글자
    @JvmField var DIM_ACCENT = 0xFFC9BFA9.toInt()// 켜진 것 위의 흐린 글자
    @JvmField var DANGER = 0xFF9A2F24.toInt()
    /** 고른 것을 두르는 선(쪽은 늘 흰 종이라 낮·밤이 같다). 바탕은 옅게 */
    const val SELECT = 0xFF1F7A6B.toInt()
    const val SELECT_PALE = 0x381F7A6B
    @JvmField var LINE = 0x331A1A1A              // 가는 구분선
    @JvmField var FOLD = 0xFF8D877B.toInt()      // 잉크 칸의 접힌 귀퉁이
    @JvmField var NIGHT = false

    fun isNight(ctx: Context) =
        (ctx.resources.configuration.uiMode and android.content.res.Configuration.UI_MODE_NIGHT_MASK) ==
            android.content.res.Configuration.UI_MODE_NIGHT_YES

    /** 낮/밤 색을 고른다(각 화면 onCreate 맨 앞에서). */
    fun applyTheme(ctx: Context) {
        NIGHT = isNight(ctx)
        if (NIGHT) {
            BG = 0xFF161616.toInt(); SURFACE = 0xFF24221F.toInt(); SURFACE2 = 0xFF322F2A.toInt()
            ON = 0xFFE8DDC7.toInt(); DIM = 0xFFA89F8D.toInt(); ACCENT = 0xFFE8DDC7.toInt(); ON_ACCENT = 0xFF1A1A1A.toInt()
            DIM_ACCENT = 0xFF5F584B.toInt(); DANGER = 0xFFE09A8C.toInt(); LINE = 0x33E8DDC7; FOLD = 0xFF8D877B.toInt()
        } else {
            BG = 0xFFF4EFE4.toInt(); SURFACE = 0xFFFBF8F2.toInt(); SURFACE2 = 0xFFE6DDC9.toInt()
            ON = 0xFF1A1A1A.toInt(); DIM = 0xFF6B6253.toInt(); ACCENT = 0xFF1A1A1A.toInt(); ON_ACCENT = 0xFFFBF8F2.toInt()
            DIM_ACCENT = 0xFFC9BFA9.toInt(); DANGER = 0xFF9A2F24.toInt(); LINE = 0x331A1A1A; FOLD = 0xFF8D877B.toInt()
        }
    }

    /**
     * 로고 종이처럼 오른쪽 아래 귀퉁이가 접힌 네모 칸. [cut]은 접힌 길이(px), [fold]가 0이 아니면 접힌 면을 그 색으로 그린다.
     */
    class FoldBox(private val fill: Int, private val cut: Float, private val fold: Int = 0,
                  private val stroke: Int = 0, private val strokeW: Float = 0f) : android.graphics.drawable.Drawable() {
        private val fillPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = fill }
        private val foldPaint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = fold }
        private val pen = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            color = stroke; style = android.graphics.Paint.Style.STROKE; strokeWidth = strokeW
        }
        private var outline = android.graphics.Path()
        private var flap = android.graphics.Path()

        override fun onBoundsChange(b: android.graphics.Rect) {
            super.onBoundsChange(b)
            val s = strokeW / 2
            val l = b.left + s; val t = b.top + s; val r = b.right - s; val bt = b.bottom - s
            val c = minOf(cut, (r - l) * 0.4f, (bt - t) * 0.4f).coerceAtLeast(0f)
            outline = foldPath(l, t, r, bt, c)
            flap = android.graphics.Path().apply { moveTo(r - c, bt - c); lineTo(r, bt - c); lineTo(r - c, bt); close() }
        }
        override fun draw(cv: android.graphics.Canvas) {
            if (Color.alpha(fill) > 0) cv.drawPath(outline, fillPaint)
            if (fold != 0) cv.drawPath(flap, foldPaint)
            if (strokeW > 0) cv.drawPath(outline, pen)
        }
        /** 그림자(elevation)가 접힌 모양을 따라가게 */
        override fun getOutline(o: android.graphics.Outline) {
            if (outline.isEmpty || Color.alpha(fill) == 0) return
            if (android.os.Build.VERSION.SDK_INT >= 30) o.setPath(outline)
            else @Suppress("DEPRECATION") o.setConvexPath(outline)
        }
        override fun setAlpha(alpha: Int) {
            fillPaint.alpha = Color.alpha(fill) * alpha / 255; foldPaint.alpha = Color.alpha(fold) * alpha / 255
            pen.alpha = Color.alpha(stroke) * alpha / 255; invalidateSelf()
        }
        override fun setColorFilter(cf: android.graphics.ColorFilter?) {
            fillPaint.colorFilter = cf; foldPaint.colorFilter = cf; pen.colorFilter = cf
        }
        @Deprecated("Deprecated in Java")
        override fun getOpacity() = android.graphics.PixelFormat.TRANSLUCENT
    }

    fun foldPath(l: Float, t: Float, r: Float, b: Float, c: Float) = android.graphics.Path().apply {
        moveTo(l, t); lineTo(r, t); lineTo(r, b - c); lineTo(r - c, b); lineTo(l, b); close()
    }

    /** 누르는 동안 살짝 어두워지게 */
    fun <T : View> press(v: T): T = v.apply {
        foreground = android.graphics.drawable.RippleDrawable(ColorStateList.valueOf(0x30808080), null,
            android.graphics.drawable.ColorDrawable(Color.WHITE))
    }

    fun dp(ctx: Context, v: Float) = v * ctx.resources.displayMetrics.density
    fun dpi(ctx: Context, v: Int) = (v * ctx.resources.displayMetrics.density + 0.5f).toInt()

    /** 칸 바탕: 귀퉁이가 접힌 네모(FoldBox). radius는 접는 크기의 기준. */
    fun round(color: Int, radius: Float, stroke: Int = 0, strokeW: Int = 0): android.graphics.drawable.Drawable =
        FoldBox(color, radius * 0.5f, 0, stroke, strokeW.toFloat())

    /** 한글 낱말 가운데서 줄이 바뀌지 않게 글자 사이에 보이지 않는 이음표(U+2060)를 넣는다. 화면에 보이는 글에만 쓴다 */
    fun whole(s: CharSequence): String = s.toString().replace(JOIN, "\u2060")
    private val JOIN = Regex("(?<=[가-힣])(?=[^\\s\u2060])|(?<=[^\\s\u2060])(?=[가-힣])")
    /** setText를 부를 때마다 whole을 거치게 한다 */
    val wholeWords = arrayOf(android.text.InputFilter { src, a, b, _, _, _ -> if (src is android.text.Spanned) null else whole(src.subSequence(a, b)) })
    fun AlertDialog.Builder.say(s: CharSequence): AlertDialog.Builder = setMessage(whole(s))

    fun text(ctx: Context, s: String, size: Float = 15f, color: Int = ON, bold: Boolean = false) = TextView(ctx).apply {
        filters = wholeWords; text = s; textSize = size; setTextColor(color)
        if (bold) typeface = Typeface.DEFAULT_BOLD
    }

    /** kind: 0 채움(강조), 1 옅은 채움, 2 글자만 */
    fun button(ctx: Context, label: String, kind: Int = 1, onClick: (View) -> Unit): Button = Button(ctx).apply {
        text = label
        isAllCaps = false
        textSize = 14f
        stateListAnimator = null
        minHeight = 0; minimumHeight = 0; minWidth = 0; minimumWidth = 0
        val r = dp(ctx, 18f)
        typeface = Typeface.DEFAULT_BOLD
        val (bg, fg) = when (kind) {
            0 -> ACCENT to ON_ACCENT
            1 -> SURFACE2 to ON
            else -> Color.TRANSPARENT to ACCENT
        }
        background = round(bg, r)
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
            it.background = round(if (on) ACCENT else SURFACE2, dp(ctx, 16f))
            it.setTextColor(if (on) ON_ACCENT else ON)
        }
        (b as? ImageButton)?.let {
            val ink = (it as? IconBtn)?.onInk == true      // 잉크 막대 위에서는 색이 뒤집힌다
            it.background = round(if (!on) Color.TRANSPARENT else if (ink) ON_ACCENT else ACCENT, dp(ctx, 12f))
            it.imageTintList = ColorStateList.valueOf(if (on != ink) ON_ACCENT else ACCENT)
        }
    }

    /** 아이콘 단추. onInk: 잉크로 칠한 막대 위에 놓임 */
    class IconBtn(ctx: Context) : ImageButton(ctx) { var onInk = false }

    /** 잉크 막대 위에 놓을 아이콘으로 바꾼다 */
    fun <T : View> ink(v: T): T = v.apply {
        (this as? IconBtn)?.let { it.onInk = true; it.imageTintList = ColorStateList.valueOf(ON_ACCENT) }
    }

    /** 아이콘 단추. 길게 누르면(또는 펜을 올리면) 이름이 뜬다. */
    fun icon(ctx: Context, res: Int, desc: String, size: Int = 44, onClick: (View) -> Unit): ImageButton = IconBtn(ctx).apply {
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
        t.background = round(if (on) ACCENT else SURFACE2, dp(ctx, 20f))
        (t.getChildAt(0) as? ImageView)?.imageTintList = ColorStateList.valueOf(if (on) ON_ACCENT else ON)
        (t.getChildAt(1) as? TextView)?.setTextColor(if (on) ON_ACCENT else ON)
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
            setStroke(dpi(ctx, if (selected) 3 else 1), if (selected) FOLD else LINE)
        }
        background = d
        contentDescription = String.format("#%06X", color and 0xFFFFFF)
        layoutParams = LinearLayout.LayoutParams(dpi(ctx, 36), dpi(ctx, 36)).apply { setMargins(dpi(ctx, 4), dpi(ctx, 4), dpi(ctx, 4), dpi(ctx, 4)) }
        setOnClickListener(onClick)
    }

    /** 굵기 점(실제 굵기를 그림으로 보여 준다) */
    fun widthDot(ctx: Context, px: Float, color: Int, selected: Boolean, onClick: (View) -> Unit): View = LinearLayout(ctx).apply {
        gravity = Gravity.CENTER
        background = round(if (selected) ACCENT else Color.TRANSPARENT, dp(ctx, 12f))
        layoutParams = LinearLayout.LayoutParams(dpi(ctx, 44), dpi(ctx, 44)).apply { setMargins(dpi(ctx, 2), 0, dpi(ctx, 2), 0) }
        val d = (dp(ctx, 4f) + px * dp(ctx, 1.6f)).toInt().coerceAtMost(dpi(ctx, 34))
        addView(View(ctx).apply {
            background = GradientDrawable().apply { shape = GradientDrawable.OVAL; setColor(if (selected) ON_ACCENT else color) }
            layoutParams = LinearLayout.LayoutParams(d, d)
        })
        setOnClickListener(onClick)
    }

    /** 아래에서 올라오는 메뉴: 아이콘 + 이름 한 줄씩 */
    fun sheet(a: Activity, title: String, entries: List<Triple<Int, String, () -> Unit>>) {
        val dlg = android.app.Dialog(a, R.style.Scanote_Sheet)
        val list = col(a).apply { setPadding(0, dpi(a, 18), 0, dpi(a, 14)) }
        list.addView(text(a, title, 18f, bold = true).apply { setPadding(dpi(a, 24), 0, dpi(a, 24), dpi(a, 8)) })
        for ((res, label, act) in entries) list.addView(press(row(a)).apply {
            setPadding(dpi(a, 24), 0, dpi(a, 24), 0)
            val c = if (res == R.drawable.ic_delete) DANGER else ON
            addView(ImageView(a).apply { setImageResource(res); imageTintList = ColorStateList.valueOf(c) },
                LinearLayout.LayoutParams(dpi(a, 24), dpi(a, 24)).apply { marginEnd = dpi(a, 18) })
            addView(text(a, label, 16f, c))
            contentDescription = label
            setOnClickListener { dlg.dismiss(); act() }
        }, LinearLayout.LayoutParams(-1, dpi(a, 50)))
        dlg.setContentView(android.widget.ScrollView(a).apply {
            background = FoldBox(SURFACE, dp(a, 26f), FOLD)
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
    }

    /**
     * 나눔 단추(변환본|스캔|원본, 최근 순|이름 순): 한 칸 안에 여럿, 고른 것만 잉크로 칠한다.
     * 아이콘이 없으면 글자만. pick(i)는 사용자가 누를 때만 부른다(set(i)는 조용히 표시만).
     */
    class Seg(ctx: Context, private val items: List<Pair<Int?, String>>, size: Float = 14f, h: Int = 40,
              private val pick: (Int) -> Unit) : LinearLayout(ctx) {
        private val cells = ArrayList<LinearLayout>()
        var index = -1
            private set
        init {
            orientation = HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            background = FoldBox(Ui.SURFACE2, Ui.dp(ctx, 8f))
            val p = Ui.dpi(ctx, 3); setPadding(p, p, p, p)
            for ((k, it) in items.withIndex()) {
                val (res, label) = it
                val c = Ui.row(ctx, Gravity.CENTER).apply {
                    setPadding(Ui.dpi(ctx, 12), 0, Ui.dpi(ctx, 14), 0)
                    if (res != null) addView(ImageView(ctx).apply { setImageResource(res) },
                        LinearLayout.LayoutParams(Ui.dpi(ctx, 20), Ui.dpi(ctx, 20)).apply { marginEnd = Ui.dpi(ctx, 6) })
                    addView(Ui.text(ctx, label, size, Ui.ON, bold = true))
                    contentDescription = label
                    setOnClickListener { set(k); pick(k) }
                }
                cells += c
                addView(c, LinearLayout.LayoutParams(-2, Ui.dpi(ctx, h - 6)))
            }
        }
        fun set(i: Int) {
            index = i
            for ((k, c) in cells.withIndex()) {
                val on = k == i
                c.background = if (on) FoldBox(Ui.ACCENT, Ui.dp(context, 6f)) else null
                (c.getChildAt(0) as? ImageView)?.imageTintList = ColorStateList.valueOf(if (on) Ui.ON_ACCENT else Ui.ON)
                (c.getChildAt(c.childCount - 1) as? TextView)?.setTextColor(if (on) Ui.ON_ACCENT else Ui.ON)
            }
        }
    }

    /** 도구 묶음 칸(펜·형광펜·지우개… 를 한 칸에 모아 보이게) */
    fun group(ctx: Context) = row(ctx).apply {
        background = FoldBox(ACCENT, dp(ctx, 10f), FOLD)
        val p = dpi(ctx, 6); setPadding(p, p, p, p)
    }

    /** 가장 중요한 단추(저장 등): 잉크로 칠한 칸 + 아이콘 + 이름 */
    fun primary(ctx: Context, res: Int, label: String, onClick: (View) -> Unit) = row(ctx, Gravity.CENTER).apply {
        background = FoldBox(ACCENT, dp(ctx, 10f), FOLD)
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
        addView(text(ctx, label, 11f, if (danger) DANGER else DIM).apply { isSingleLine = true; setPadding(0, dpi(ctx, 2), 0, 0) })
        setPadding(dpi(ctx, 8), dpi(ctx, 6), dpi(ctx, 8), dpi(ctx, 4))
        minimumWidth = dpi(ctx, 52)
        press(this)
        contentDescription = desc
        if (android.os.Build.VERSION.SDK_INT >= 26) tooltipText = desc
        setOnClickListener(onClick)
    }

    /** 가는 진행 막대 */
    fun bar(ctx: Context, onInk: Boolean = false) = android.widget.ProgressBar(ctx, null, android.R.attr.progressBarStyleHorizontal).apply {
        max = 1000
        progressDrawable = barDrawable(onInk)
        minimumHeight = 0
    }

    fun barDrawable(onInk: Boolean): android.graphics.drawable.Drawable {
        val c = if (onInk) ON_ACCENT else ACCENT
        return android.graphics.drawable.LayerDrawable(arrayOf(
            android.graphics.drawable.ColorDrawable((c and 0x00FFFFFF) or 0x33000000),
            android.graphics.drawable.ClipDrawable(android.graphics.drawable.ColorDrawable(c), Gravity.START, android.graphics.drawable.ClipDrawable.HORIZONTAL)
        )).apply { setId(0, android.R.id.background); setId(1, android.R.id.progress) }
    }

    /** 켜고 끄는 네모 스위치(귀퉁이가 접힌 칸 안에서 종이 조각이 움직인다) */
    class Toggle(ctx: Context) : android.widget.CompoundButton(ctx) {
        private val p = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG)
        init { isClickable = true; isFocusable = true }
        override fun onMeasure(w: Int, h: Int) = setMeasuredDimension(Ui.dpi(context, 46), Ui.dpi(context, 26))
        override fun onDraw(c: android.graphics.Canvas) {
            val d = Ui.dp(context, 1f); val h = height.toFloat(); val w = width.toFloat(); val k = 4 * d
            p.color = if (isChecked) Ui.ACCENT else Ui.SURFACE2
            c.drawPath(Ui.foldPath(0f, 0f, w, h, 7 * d), p)
            p.color = if (isChecked) Ui.ON_ACCENT else Ui.DIM
            val s = h - 2 * k; val x = if (isChecked) w - k - s else k
            c.drawPath(Ui.foldPath(x, k, x + s, k + s, 5 * d), p)
        }
        override fun setChecked(v: Boolean) { super.setChecked(v); invalidate() }
        override fun getAccessibilityClassName(): CharSequence = android.widget.Switch::class.java.name
    }

    /** 쪽 위에 떠 있는 칸(고치기 막대·알림): 밝은 칸 + 그림자 */
    fun floating(v: View, fill: Int = SURFACE) {
        val ctx = v.context
        v.background = round(fill, dp(ctx, 20f), if (NIGHT && fill == SURFACE) LINE else 0, if (NIGHT && fill == SURFACE) dpi(ctx, 1) else 0)
        v.elevation = dp(ctx, 8f)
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
