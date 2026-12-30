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
class PeEdit(ctx: android.content.Context) : EditText(ctx) {
    var onCursor: (() -> Unit)? = null
    override fun onSelectionChanged(a: Int, b: Int) { super.onSelectionChanged(a, b); onCursor?.invoke() }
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
    }
}

/** 글 속의 그림: 쪽에서 오려 온 모습 그대로 한 글자로 보인다. w·up·down은 쪽 좌표 */
class ObjSpan(private val bmp: Bitmap?, private val w: Float, private val up: Float, private val down: Float, private val px: () -> Float) : ReplacementSpan() {
    override fun getSize(p: Paint, t: CharSequence?, a: Int, b: Int, fm: Paint.FontMetricsInt?): Int {
        val k = px()
        fm?.let { it.ascent = minOf(it.ascent, (-up * k).toInt()); it.top = it.ascent; it.descent = maxOf(it.descent, (down * k).toInt()); it.bottom = it.descent }
        return (w * k).toInt()
    }

    override fun draw(c: Canvas, t: CharSequence?, a: Int, b: Int, x: Float, top: Int, y: Int, bottom: Int, p: Paint) {
        val k = px()
        val r = RectF(x, y - up * k, x + w * k, y + down * k)
        if (bmp != null) c.drawBitmap(bmp, null, r, Paint(Paint.FILTER_BITMAP_FLAG))
        else c.drawRect(r, Paint().apply { color = Ui.SELECT_PALE })
    }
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
