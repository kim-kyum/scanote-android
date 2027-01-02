package app.scanote

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.text.Editable
import android.text.Spannable
import android.text.SpannableString
import android.text.Spanned
import android.text.TextPaint
import android.text.style.MetricAffectingSpan
import android.text.style.ReplacementSpan
import android.view.MotionEvent
import android.view.View
import android.widget.Button
import android.widget.EditText
import org.json.JSONArray
import org.json.JSONObject

/*
 * 한글(워드 프로그램)처럼 고칠 때 쓰는 부품: 글 칸 안의 글자 모양, 글자처럼 놓인 그림, 표 크기 고르기.
 * 실제 적용은 엔진(python/hwp.py, edit.py)이 한다. 여기는 치는 동안 같은 모습으로 보여 주고, 무엇을 바꿨는지 모아 보낸다.
 */

/** 글자처럼 놓인 그림·수식 한 개가 글 속에서 차지하는 글자 */
const val OBJ_CHAR = '\uFFFC'

/** 커서가 움직이면 알려 주는 글 칸(막대의 굵게·기울임 표시를 맞춘다) */
/** 쪽 위에 바로 고치는 글 칸(1062, 사용자: "회색으로 생기게 하지 말고, 그냥 진짜 편집을").
 *  고치기 전에는 커서만 보이고 글은 쪽의 것이 그대로 비친다. 고치기 시작하면 쪽과 같은 자리·글꼴·색으로 글자의 윤곽을 직접 그린다
 *  (글 칸이 그리는 글씨는 기기에 따라 옅은 회색이 되었다) */
class PeEdit(ctx: android.content.Context) : EditText(ctx) {
    var onCursor: (() -> Unit)? = null
    var ink = Color.BLACK
    var paper = Color.WHITE

    /** 글을 고쳤다: 이제부터 쪽의 글을 덮고 새 글을 그린다 */
    var live = false
        set(v) { if (field != v) { field = v; invalidate() } }

    /** 이 글이 본디 놓여 있던 자리(이 칸의 좌표): 새 글을 그리기 전에 종이색으로 덮는다. 칸 전체를 덮으면 옆의 다른 글·수식까지 가려진다 */
    var cover: () -> List<RectF> = { emptyList() }

    /** 처음으로 달라진 줄. 그 위의 줄은 쪽에 있는 그대로 보이게 덮지도 그리지도 않는다 */
    var from: () -> Int = { 0 }

    init {
        background = null
        // 줄은 낱말 사이에서만 바뀐다(한글 낱말 가운데서 끊기지 않게)
        if (android.os.Build.VERSION.SDK_INT >= 33) setLineBreakWordStyle(android.graphics.text.LineBreakConfig.LINE_BREAK_WORD_STYLE_PHRASE)
        paintFlags = paintFlags or Paint.SUBPIXEL_TEXT_FLAG or Paint.LINEAR_TEXT_FLAG
        setTextColor(Color.TRANSPARENT)
        highlightColor = (Ui.SELECT_PALE and 0xFFFFFF) or 0x70000000
    }

    /** 첫 줄의 기준선이 놓일 자리(부모 좌표). 키 큰 수식이 끼어 줄이 높아져도 쪽의 글과 어긋나지 않게 맞춘다 */
    var baseAt = Float.NaN

    /** 자판에 가려 남은 높이가 적어도 칸은 글 전체의 높이를 갖는다 */
    override fun onMeasure(w: Int, h: Int) =
        super.onMeasure(w, if (MeasureSpec.getMode(h) == MeasureSpec.AT_MOST) MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED) else h)

    /** 칸 안에서는 스크롤하지 않는다: 글은 쪽에 놓인 그대로인데 칸만 밀려 커서가 글자보다 위에 떴다(1066, 사용자). 보이게 옮기는 것은 쪽이 한다 */
    override fun scrollTo(x: Int, y: Int) = super.scrollTo(0, 0)

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        super.onLayout(changed, l, t, r, b)
        val q = layout ?: return
        if (!baseAt.isNaN()) translationY = baseAt - t - totalPaddingTop - q.getLineBaseline(0)
    }

    override fun onSelectionChanged(a: Int, b: Int) { super.onSelectionChanged(a, b); onCursor?.invoke() }

    /** 글 속의 수식을 짧게 눌렀다(그 수식의 이름). 참을 돌려주면 커서는 옮기지 않는다 */
    var onObj: ((String) -> Boolean)? = null
    private var downX = 0f
    private var downY = 0f

    private fun objAt(x: Float, y: Float): String? {
        val l = layout ?: return null
        val t = text ?: return null
        val px = x - totalPaddingLeft + scrollX; val py = (y - totalPaddingTop + scrollY).toInt()
        if (py < 0 || py > l.height) return null
        val ln = l.getLineForVertical(py)
        return t.getSpans(l.getLineStart(ln), l.getLineEnd(ln), ObjSpan::class.java).firstOrNull {
            val k = t.getSpanStart(it)
            k >= l.getLineStart(ln) && k < l.getLineEnd(ln) && px >= l.getPrimaryHorizontal(k) && px <= l.getPrimaryHorizontal(k) + it.getSize(paint, t, k, k + 1, null)
        }?.key
    }

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (e.actionMasked == MotionEvent.ACTION_DOWN) { downX = e.x; downY = e.y }
        val slop = android.view.ViewConfiguration.get(context).scaledTouchSlop
        if (e.actionMasked == MotionEvent.ACTION_UP && e.eventTime - e.downTime < android.view.ViewConfiguration.getLongPressTimeout() &&
            kotlin.math.hypot(e.x - downX, e.y - downY) < slop) {
            val k = objAt(e.x, e.y)
            if (k != null && onObj?.invoke(k) == true) {
                val c = MotionEvent.obtain(e).apply { action = MotionEvent.ACTION_CANCEL }
                super.onTouchEvent(c); c.recycle()
                return true
            }
        }
        return super.onTouchEvent(e)
    }

    override fun onDraw(c: Canvas) {
        val top = if (live) from().let { k -> layout?.takeIf { k > 0 && k < it.lineCount }?.let { totalPaddingTop + it.getLineTop(k).toFloat() } ?: -1e6f } else 0f
        if (live) {
            val f = Paint().apply { color = paper }
            val old = cover()
            // 줄보다 키가 큰 수식은 줄 위로 솟아 있다: 줄 위쪽에서 자르면 지운 수식의 윗부분이 남아 보였다(1064)
            for (r in old) if (r.height() > 1.5f * textSize && r.centerY() > top) c.drawRect(r, f)
            c.save(); c.clipRect(-1e6f, top, 1e6f, 1e6f)
            for (r in old) c.drawRect(r, f)
            for (r in pieces()) c.drawRect(r, f)
            c.restore()
        }
        quiet = true
        try { super.onDraw(c) } finally { quiet = false }
        if (live) { c.save(); c.clipRect(-1e6f, top, 1e6f, 1e6f); drawInk(c); c.restore() }
    }

    /** 글이 놓인 자리(이 칸의 좌표). 넓은 빈칸은 뺀다: 그 자리에는 이 글에 들지 않은 수식이 놓여 있곤 하다 */
    fun pieces(): List<RectF> {
        val l = layout ?: return emptyList()
        val t = text ?: return emptyList()
        val x0 = totalPaddingLeft.toFloat(); val y0 = totalPaddingTop.toFloat()
        val out = ArrayList<RectF>()
        for (i in 0 until l.lineCount) {
            // getLineLeft는 첫 줄 들여쓰기를 빼고 0을 돌려준다: 그 자리에는 앞 글이나 수식이 있을 수 있어 첫 글자부터 센다
            var a = maxOf(l.getLineLeft(i), l.getPrimaryHorizontal(l.getLineStart(i))); val end = l.getLineRight(i)
            val top = y0 + l.getLineTop(i); val low = y0 + l.getLineBottom(i)
            for (g in t.getSpans(l.getLineStart(i), l.getLineVisibleEnd(i), GapSpan::class.java).sortedBy { t.getSpanStart(it) }) {
                val k = t.getSpanStart(g)
                if (k < l.getLineStart(i) || k + 1 >= l.getLineVisibleEnd(i)) continue
                val p = l.getPrimaryHorizontal(k); val q = l.getPrimaryHorizontal(k + 1)
                if (q - p > 1.2f * textSize) { if (p > a) out += RectF(x0 + a, top, x0 + p, low); a = q }
            }
            if (end > a) out += RectF(x0 + a, top, x0 + end, low)
        }
        return out
    }

    private fun drawInk(c: Canvas) {
        val l = layout ?: return
        val t = text ?: return
        c.save()
        c.translate(totalPaddingLeft.toFloat(), totalPaddingTop.toFloat())
        val p = TextPaint()
        val path = android.graphics.Path()
        for (ln in 0 until l.lineCount) {
            val y = l.getLineBaseline(ln)
            var i = l.getLineStart(ln)
            val end = l.getLineVisibleEnd(ln)
            while (i < end) {
                val j = t.nextSpanTransition(i, end, android.text.style.CharacterStyle::class.java)
                val x = l.getPrimaryHorizontal(i)
                p.set(paint); p.color = ink; p.bgColor = 0; p.baselineShift = 0
                var obj: ReplacementSpan? = null
                for (s in t.getSpans(i, j, android.text.style.CharacterStyle::class.java)) {
                    if (t.getSpanStart(s) >= j || t.getSpanEnd(s) <= i) continue
                    if (s is ReplacementSpan) obj = s else if (s !is android.text.style.UnderlineSpan) s.updateDrawState(p)
                }
                if (obj != null) obj.draw(c, t, i, j, x, l.getLineTop(ln), y, l.getLineBottom(ln), p)
                else {
                    val str = t.subSequence(i, j).toString()
                    val w = p.measureText(str)
                    val base = (y + p.baselineShift).toFloat()
                    if (p.bgColor != 0) c.drawRect(x, y - 0.88f * p.textSize, x + w, y + 0.22f * p.textSize, Paint().apply { color = p.bgColor })
                    p.getTextPath(str, 0, str.length, x, base, path)
                    val f = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = p.color; style = Paint.Style.FILL }
                    c.drawPath(path, f)
                    val line = maxOf(1f, 0.05f * p.textSize)
                    if (p.isUnderlineText) c.drawRect(x, base + 0.12f * p.textSize, x + w, base + 0.12f * p.textSize + line, f)
                    if (p.isStrikeThruText) c.drawRect(x, base - 0.3f * p.textSize, x + w, base - 0.3f * p.textSize + line, f)
                }
                i = j
            }
        }
        c.restore()
    }

    companion object {
        /** 글 칸이 스스로 그리는 동안: 글자는 보이지 않게 하고 커서와 고른 자리만 그리게 한다 */
        var quiet = false
    }
}

/** 쪽에 찍힌 빈칸 너비(쪽 좌표) 그대로: 글 칸을 열어도 글자가 옆으로 움직이지 않는다 */
class GapSpan(private val w: Float, private val px: () -> Float) : MetricAffectingSpan() {
    override fun updateMeasureState(p: TextPaint) {
        p.textScaleX = 1f
        val a = p.measureText(" ")
        if (a > 0f) p.textScaleX = (w * px() / a).coerceIn(0.02f, 40f)
    }
    override fun updateDrawState(p: TextPaint) = updateMeasureState(p)
}

/** 고치면서 바꾼 글자 모양 하나(굵게, 색, 크기 …). px: 쪽 좌표 1이 화면 몇 px인지 */
class FmtSpan(val key: String, val value: Any?, private val face: Typeface?, private val px: () -> Float) : MetricAffectingSpan() {
    override fun updateMeasureState(p: TextPaint) {
        when (key) {
            "bold" -> if (value == true) p.isFakeBoldText = true else {
                p.isFakeBoldText = false
                if (p.typeface?.isBold == true) p.typeface = Typeface.create(p.typeface, Typeface.NORMAL)
            }
            "ital" -> p.textSkewX = if (value == true) -0.21f else 0f
            "font" -> face?.let { p.typeface = it }
            "size" -> p.textSize = (value as Number).toFloat() * px()
            "sup" -> when (value) {
                1 -> { p.baselineShift -= (0.36f * p.textSize).toInt(); p.textSize *= 0.62f }
                -1 -> { p.baselineShift += (0.14f * p.textSize).toInt(); p.textSize *= 0.62f }
            }
        }
    }

    override fun updateDrawState(p: TextPaint) {
        updateMeasureState(p)
        when (key) {
            "color" -> p.color = try { Color.parseColor(value as String) } catch (_: Exception) { Color.BLACK }
            "ul" -> p.isUnderlineText = value == true
            "st" -> p.isStrikeThruText = value == true
            "hl" -> p.bgColor = (value as? String)?.let { Color.parseColor(it) } ?: 0
        }
        if (PeEdit.quiet) { p.color = Color.TRANSPARENT; p.bgColor = 0; p.isUnderlineText = false; p.isStrikeThruText = false }
    }
}

/** 글 속의 그림: 쪽에서 오려 온 모습 그대로 한 글자로 보인다. w·up·down은 쪽 좌표 */
class ObjSpan(val key: String, private val bmp: Bitmap?, private val w: Float, private val up: Float, private val down: Float, private val px: () -> Float) : ReplacementSpan() {
    override fun getSize(p: Paint, t: CharSequence?, a: Int, b: Int, fm: Paint.FontMetricsInt?): Int {
        val k = px()
        fm?.let { it.ascent = minOf(it.ascent, (-up * k).toInt()); it.top = it.ascent; it.descent = maxOf(it.descent, (down * k).toInt()); it.bottom = it.descent }
        return Math.round(w * k)
    }

    override fun draw(c: Canvas, t: CharSequence?, a: Int, b: Int, x: Float, top: Int, y: Int, bottom: Int, p: Paint) {
        if (PeEdit.quiet) return
        val k = px()
        val r = RectF(x - PAD * k, y - (up + PAD) * k, x + (w + PAD) * k, y + (down + PAD) * k)
        // 가장자리가 잘리지 않게 조금 넓게 오려 와 곱해 그린다(흰 바탕이 옆 글자를 가리지 않는다)
        if (bmp != null) c.drawBitmap(bmp, null, r, Paint(Paint.FILTER_BITMAP_FLAG).apply { xfermode = android.graphics.PorterDuffXfermode(android.graphics.PorterDuff.Mode.MULTIPLY) })
        else c.drawRect(r, Paint().apply { color = Ui.SELECT_PALE })
    }

    companion object { const val PAD = 2.5f }
}

object Fmt {
    private fun spans(t: Spanned, key: String, a: Int, b: Int) = t.getSpans(a, b, FmtSpan::class.java).filter { it.key == key }

    fun any(t: Spanned) = t.getSpans(0, t.length, FmtSpan::class.java).any { t.getSpanEnd(it) > t.getSpanStart(it) }

    /** i번째 글자에 새로 입힌 모양(없으면 null을 돌려주고 has가 거짓) */
    fun at(t: Spanned, key: String, i: Int): FmtSpan? = spans(t, key, i, i + 1).lastOrNull { t.getSpanStart(it) <= i && t.getSpanEnd(it) > i }

    fun set(t: Editable, a: Int, b: Int, key: String, value: Any?, face: Typeface?, px: () -> Float) {
        if (b <= a) return
        val put = { x: Int, y: Int, s: FmtSpan ->
            if (y > x) t.setSpan(s, x, y, if (x == 0) Spanned.SPAN_INCLUSIVE_INCLUSIVE else Spanned.SPAN_EXCLUSIVE_INCLUSIVE)
        }
        for (s in spans(t, key, a, b)) {
            val x = t.getSpanStart(s); val y = t.getSpanEnd(s)
            t.removeSpan(s)
            put(x, minOf(y, a), s)
            if (y > b) put(b, y, if (x < a) FmtSpan(s.key, s.value, null, px).let { n -> if (s.key == "font") s.copy(px) else n } else s)
        }
        put(a, b, FmtSpan(key, value, face, px))
    }

    private fun FmtSpan.copy(px: () -> Float) = FmtSpan(key, value, null, px)

    /** 엔진에 보낼 [[a, b, {모양}]…] */
    fun styles(t: Spanned): JSONArray {
        val out = JSONArray()
        for (s in t.getSpans(0, t.length, FmtSpan::class.java)) {
            val a = t.getSpanStart(s); val b = t.getSpanEnd(s)
            if (b <= a) continue
            val st = JSONObject()
            if (s.key == "font") { val f = s.value as JSONObject; for (k in f.keys()) st.put(k, f.get(k)) } else st.put(s.key, s.value ?: JSONObject.NULL)
            out.put(JSONArray().put(a).put(b).put(st))
        }
        return out
    }

    /** '가'에 그 모양을 입혀 보여 주는 단추 */
    fun button(a: Activity, label: String, desc: String, key: String, on: Boolean, f: (View) -> Unit): Button {
        val s = SpannableString(label)
        val n = label.length
        val span: Any? = when (key) {
            "bold" -> android.text.style.StyleSpan(Typeface.BOLD)
            "ul" -> android.text.style.UnderlineSpan()
            "st" -> android.text.style.StrikethroughSpan()
            else -> null
        }
        if (span != null) s.setSpan(span, 0, n, Spannable.SPAN_INCLUSIVE_INCLUSIVE)
        return Ui.chip(a, "", on, f).apply {
            text = s
            typeface = if (key == "bold") Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            if (key == "ital") paint.textSkewX = -0.25f
            textSize = 15f
            contentDescription = desc
            isFocusable = false
            if (!on) background = Ui.round(Color.TRANSPARENT, Ui.dp(a, 12f))
        }
    }
}

/** 표 크기 고르기: 칸을 눌러(또는 끌어) 몇 줄 몇 칸인지 정한다 */
class GridPick(ctx: android.content.Context, private val done: (Int, Int) -> Unit, private val show: (Int, Int) -> Unit) : View(ctx) {
    private val rows = 10; private val cols = 8
    private var r = 2; private var c = 3
    private val gap = Ui.dp(ctx, 4f)
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)

    init { contentDescription = "표 크기 고르기"; show(r, c) }

    private fun cell() = (width - gap) / cols
    override fun onMeasure(ws: Int, hs: Int) {
        val w = minOf(MeasureSpec.getSize(ws), Ui.dpi(context, 320))
        setMeasuredDimension(w, ((w - gap) / cols * rows + gap).toInt())
    }

    override fun onDraw(cv: Canvas) {
        val s = cell()
        for (i in 0 until rows) for (j in 0 until cols) {
            p.color = if (i < r && j < c) Ui.ACCENT else Ui.SURFACE2
            cv.drawRoundRect(gap + j * s, gap + i * s, (j + 1) * s, (i + 1) * s, gap, gap, p)
        }
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        parent?.requestDisallowInterceptTouchEvent(true)
        r = (e.y / cell()).toInt().coerceIn(0, rows - 1) + 1
        c = (e.x / cell()).toInt().coerceIn(0, cols - 1) + 1
        show(r, c); invalidate()
        if (e.actionMasked == MotionEvent.ACTION_UP) { performClick(); done(r, c) }
        return true
    }

    override fun performClick(): Boolean { super.performClick(); return true }
}
