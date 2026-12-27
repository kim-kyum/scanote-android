package app.scanote

import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.text.InputType
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.sin

/** 펜 한 자루: 종류(Stroke.TOOL_*)·색·굵기 */
data class Pen(val type: String, val color: Int, val width: Float)

/** 펜 즐겨찾기·팔레트·종류마다의 굵기를 기기에 남긴다(문서와 따로, 앱 전체에서 하나). */
object PenStore {
    val TYPES = listOf(Stroke.TOOL_PEN to "만년필", Stroke.TOOL_BALL to "볼펜", Stroke.TOOL_PENCIL to "연필",
        Stroke.TOOL_BRUSH to "붓", Stroke.TOOL_CALLI to "납작펜", Stroke.TOOL_DASH to "점선")
    fun name(t: String) = if (t == Stroke.TOOL_HL) "형광펜" else TYPES.firstOrNull { it.first == t }?.second ?: "펜"

    val COLORS = intArrayOf(
        0xFF000000.toInt(), 0xFF495057.toInt(), 0xFF868E96.toInt(), 0xFFCED4DA.toInt(), 0xFFFFFFFF.toInt(), 0xFF5C3A1E.toInt(), 0xFF8B5A2B.toInt(), 0xFFC49A6C.toInt(),
        0xFF8C1C13.toInt(), 0xFFD62828.toInt(), 0xFFFF6B6B.toInt(), 0xFFE64980.toInt(), 0xFFF783AC.toInt(), 0xFFE8590C.toInt(), 0xFFFF922B.toInt(), 0xFFF5B800.toInt(),
        0xFF1B5E20.toInt(), 0xFF2B8A3E.toInt(), 0xFF69B34C.toInt(), 0xFFA0C334.toInt(), 0xFF0C8599.toInt(), 0xFF20C997.toInt(), 0xFF66D9E8.toInt(), 0xFF1C9CD8.toInt(),
        0xFF1B2A6B.toInt(), 0xFF1A4FD6.toInt(), 0xFF4C8DFF.toInt(), 0xFF3B2E8C.toInt(), 0xFF7048E8.toInt(), 0xFFB197FC.toInt(), 0xFF9C36B5.toInt(), 0xFFE599F7.toInt())
    val HL_COLORS = intArrayOf(
        0xFFFFD400.toInt(), 0xFFFFE066.toInt(), 0xFFFFC078.toInt(), 0xFFFF922B.toInt(), 0xFFFFA8A8.toInt(), 0xFFFFA8D8.toInt(), 0xFFFF6FB5.toInt(), 0xFFD0BFFF.toInt(),
        0xFF8CE99A.toInt(), 0xFFB2F24B.toInt(), 0xFF63E6BE.toInt(), 0xFF66D9E8.toInt(), 0xFF74C0FC.toInt(), 0xFF91A7FF.toInt(), 0xFFD9C7A3.toInt(), 0xFFCED4DA.toInt())

    private fun prefs(c: Context) = c.getSharedPreferences("pens", Context.MODE_PRIVATE)

    fun palette(c: Context, hl: Boolean): MutableList<Int> {
        val def = (if (hl) HL_COLORS else COLORS).toMutableList()
        val s = prefs(c).getString(if (hl) "palHl" else "pal", null) ?: return def
        return try { JSONArray(s).let { a -> MutableList(a.length()) { a.getInt(it) } } } catch (e: Exception) { def }
    }
    fun savePalette(c: Context, hl: Boolean, l: List<Int>) =
        prefs(c).edit().putString(if (hl) "palHl" else "pal", JSONArray(l).toString()).apply()
    fun resetPalette(c: Context, hl: Boolean) = prefs(c).edit().remove(if (hl) "palHl" else "pal").apply()

    fun favorites(c: Context): MutableList<Pen> = try {
        val a = JSONArray(prefs(c).getString("fav", "[]"))
        MutableList(a.length()) { a.getJSONObject(it).let { o -> Pen(o.getString("t"), o.getInt("c"), o.getDouble("w").toFloat()) } }
    } catch (e: Exception) { mutableListOf() }
    fun saveFavorites(c: Context, l: List<Pen>) = prefs(c).edit().putString("fav", JSONArray().apply {
        for (p in l) put(JSONObject().put("t", p.type).put("c", p.color).put("w", p.width.toDouble()))
    }.toString()).apply()

    /** 종류마다 굵기를 따로 기억한다(붓은 굵게, 볼펜은 가늘게) */
    fun width(c: Context, type: String) = prefs(c).getFloat("w_$type", when (type) {
        Stroke.TOOL_BRUSH -> 9f; Stroke.TOOL_CALLI -> 7f; Stroke.TOOL_PENCIL -> 3.5f; Stroke.TOOL_BALL -> 2.5f; Stroke.TOOL_HL -> 28f; else -> 3f })
    fun saveWidth(c: Context, type: String, w: Float) = prefs(c).edit().putFloat("w_$type", w).apply()

    /** "#1a2b3c", "1a2b3c", "#abc", "26, 43, 60" → 색. 못 읽으면 null */
    fun parse(s0: String): Int? {
        val s = s0.trim()
        val n = Regex("""^(?:rgb\()?\s*(\d{1,3})\s*[,\s]\s*(\d{1,3})\s*[,\s]\s*(\d{1,3})\s*\)?$""", RegexOption.IGNORE_CASE).find(s)
        if (n != null) {
            val (r, g, b) = n.destructured
            if (listOf(r, g, b).any { it.toInt() > 255 }) return null
            return Color.rgb(r.toInt(), g.toInt(), b.toInt())
        }
        val h = s.removePrefix("#")
        if (!h.matches(Regex("[0-9a-fA-F]{3}|[0-9a-fA-F]{6}"))) return null
        val f = if (h.length == 3) h.map { "$it$it" }.joinToString("") else h
        return 0xFF000000.toInt() or f.toInt(16)
    }
    fun hex(c: Int) = String.format("#%06X", c and 0xFFFFFF)
}

/** 펜으로 그은 물결 한 줄을 실제로 그려 보여 주는 칸 */
class PenSample(ctx: Context, var pen: Pen, private val maxW: Float = 14f) : View(ctx) {
    private var cache: Stroke? = null
    fun show(p: Pen) { pen = p; cache = null; invalidate() }
    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) { cache = null }
    override fun onDraw(c: Canvas) {
        val d = resources.displayMetrics.density
        val s = cache ?: run {
            val n = 48
            val hl = pen.type == Stroke.TOOL_HL
            val w = (if (hl) pen.width * 0.5f else pen.width * 1.1f).coerceIn(1f, maxW) * d
            val pad = 7 * d + w / 4
            val pts = FloatArray(3 * n)
            for (i in 0 until n) {
                val t = i / (n - 1f)
                pts[3 * i] = pad + t * (width - 2 * pad)
                pts[3 * i + 1] = height / 2f - sin(t * 2 * PI).toFloat() * (if (hl) 0f else height * 0.2f)
                pts[3 * i + 2] = 0.25f + 0.75f * sin(t * PI).toFloat()
            }
            Stroke(pen.type, pen.color, w, pts, if (hl) 0.55f else 1f).also { cache = it }
        }
        Ink.draw(c, s)
    }
}

/** 색 고르기: 진하기·밝기 네모 + 색상 띠 + 색 번호 입력 */
@SuppressLint("ViewConstructor")
private class HsvBox(ctx: Context, val hsv: FloatArray, private val changed: () -> Unit) : View(ctx) {
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val gap = Ui.dp(ctx, 14f); private val barH = Ui.dp(ctx, 30f); private val m = Ui.dp(ctx, 13f)   // 손잡이 동그라미(반지름 12)가 끝에서도 안 잘리게
    private var onBar = false
    private fun boxH() = height - gap - barH - m
    override fun onDraw(c: Canvas) {
        val l = m; val r = width - m; val b = boxH()
        p.shader = LinearGradient(l, 0f, r, 0f, Color.WHITE, Color.HSVToColor(floatArrayOf(hsv[0], 1f, 1f)), Shader.TileMode.CLAMP)
        c.drawRect(l, m, r, b, p)
        p.shader = LinearGradient(0f, m, 0f, b, Color.TRANSPARENT, Color.BLACK, Shader.TileMode.CLAMP)
        c.drawRect(l, m, r, b, p)
        val y0 = b + gap; val y1 = y0 + barH
        p.shader = LinearGradient(l, 0f, r, 0f, IntArray(13) { Color.HSVToColor(floatArrayOf(it * 30f % 360f, 1f, 1f)) }, null, Shader.TileMode.CLAMP)
        c.drawRect(l, y0, r, y1, p)
        p.shader = null
        fun mark(x: Float, y: Float, col: Int) {
            val d = Ui.dp(context, 1f)
            p.color = col; c.drawCircle(x, y, 10 * d, p)
            ring.color = Color.WHITE; ring.strokeWidth = 3 * d; c.drawCircle(x, y, 10 * d, ring)
            ring.color = 0xFF1A1A1A.toInt(); ring.strokeWidth = d; c.drawCircle(x, y, 11.5f * d, ring)
        }
        mark(l + hsv[1] * (r - l), m + (1 - hsv[2]) * (b - m), Color.HSVToColor(hsv))
        mark(l + hsv[0] / 360f * (r - l), (y0 + y1) / 2, Color.HSVToColor(floatArrayOf(hsv[0], 1f, 1f)))
    }
    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        val b = boxH()
        if (e.actionMasked == MotionEvent.ACTION_DOWN) { onBar = e.y > b + gap / 2; parent?.requestDisallowInterceptTouchEvent(true) }
        val x = ((e.x - m) / (width - 2 * m)).coerceIn(0f, 1f)
        if (onBar) hsv[0] = (x * 360f).coerceAtMost(359.9f)
        else { hsv[1] = x; hsv[2] = 1 - ((e.y - m) / (b - m)).coerceIn(0f, 1f) }
        invalidate(); changed()
        return true
    }
}

object ColorPicker {
    /** [extra]가 있으면 '쓰기' 옆에 단추를 하나 더 둔다(팔레트에 넣기 등) */
    fun show(a: Activity, start: Int, title: String = "색 만들기", ok: String = "쓰기", extra: Pair<String, (Int) -> Unit>? = null, done: (Int) -> Unit) {
        val dlg = android.app.Dialog(a, R.style.Scanote_Sheet)
        val hsv = FloatArray(3); Color.colorToHSV(start, hsv)
        var color = start or 0xFF000000.toInt()
        val box = Ui.col(a).apply { val p = Ui.dpi(a, 20); setPadding(p, Ui.dpi(a, 18), p, Ui.dpi(a, 18)) }
        box.addView(Ui.text(a, title, 18f, bold = true).apply { setPadding(Ui.dpi(a, 10), 0, 0, Ui.dpi(a, 6)) })
        val old = View(a).apply { setBackgroundColor(color) }
        val now = View(a).apply { setBackgroundColor(color) }
        var typing = false
        val code = EditText(a).apply {
            setText(PenStore.hex(color)); textSize = 16f; setTextColor(Ui.ON); setHintTextColor(Ui.DIM)
            hint = "#1A4FD6 또는 26, 79, 214"
            contentDescription = "색 번호"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            isSingleLine = true
            backgroundTintList = android.content.res.ColorStateList.valueOf(Ui.DIM)
        }
        val hs = HsvBox(a, hsv) {
            color = Color.HSVToColor(hsv); now.setBackgroundColor(color)
            typing = true; code.setText(PenStore.hex(color)); code.error = null; typing = false
        }
        code.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, af: Int) {}
            override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) {}
            override fun afterTextChanged(s: android.text.Editable?) {
                if (typing) return
                val v = PenStore.parse(s.toString()) ?: return
                color = v; now.setBackgroundColor(v); Color.colorToHSV(v, hsv); hs.invalidate()
            }
        })
        box.addView(hs, LinearLayout.LayoutParams(-1, Ui.dpi(a, 250)))
        val row = Ui.row(a).apply { setPadding(Ui.dpi(a, 10), Ui.dpi(a, 8), Ui.dpi(a, 10), Ui.dpi(a, 8)) }
        row.addView(old, LinearLayout.LayoutParams(Ui.dpi(a, 34), Ui.dpi(a, 40)))
        row.addView(now, LinearLayout.LayoutParams(Ui.dpi(a, 58), Ui.dpi(a, 40)).apply { marginEnd = Ui.dpi(a, 14) })
        row.addView(code, Ui.lp(0, -2, 1f))
        box.addView(row, Ui.lp(-1, -2))
        val btns = Ui.row(a, Gravity.END or Gravity.CENTER_VERTICAL).apply { setPadding(0, Ui.dpi(a, 6), Ui.dpi(a, 6), 0) }
        fun use(f: (Int) -> Unit) {
            if (PenStore.parse(code.text.toString()) == null) { code.error = "#1A4FD6이나 26, 79, 214처럼 적어 주세요"; return }
            dlg.dismiss(); f(color)
        }
        btns.addView(Ui.button(a, "취소", 2) { dlg.dismiss() })
        extra?.let { (label, f) -> btns.addView(Ui.button(a, label, 1) { use(f) }, Ui.lp().apply { marginEnd = Ui.dpi(a, 8) }) }
        btns.addView(Ui.button(a, ok, 0) { use(done) })
        box.addView(btns, Ui.lp(-1, -2))
        dlg.setContentView(android.widget.ScrollView(a).apply {
            background = Ui.FoldBox(Ui.SURFACE, Ui.dp(a, 26f), Ui.FOLD); isVerticalScrollBarEnabled = false; addView(box)
        })
        dlg.window?.apply {
            setGravity(Gravity.CENTER)
            val wide = a.resources.configuration.screenWidthDp
            setLayout(Ui.dpi(a, minOf(420, wide - 24)), ViewGroup.LayoutParams.WRAP_CONTENT)
            setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE or android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_HIDDEN)
        }
        dlg.show()
    }
}

/** 펜 상자: 즐겨찾기 · 종류 · 굵기 · 팔레트 */
object PenBox {
    /** 한 줄에 여덟 칸씩 팔레트. 색을 길게 누르면 바꾸거나 뺀다. 맨 끝 +는 색 만들기 */
    fun palette(a: Activity, hl: Boolean, cur: Int?, changed: () -> Unit, pick: (Int) -> Unit): View {
        val col = Ui.col(a)
        val list = PenStore.palette(a, hl)
        val cells = ArrayList<View>()
        for ((i, c) in list.withIndex()) cells += Ui.swatch(a, c, cur != null && (c or 0xFF000000.toInt()) == (cur or 0xFF000000.toInt())) { pick(c) }.apply {
            setOnLongClickListener {
                Ui.sheet(a, PenStore.hex(c), listOf(
                    Triple(R.drawable.ic_palette, "다른 색으로 바꾸기") {
                        ColorPicker.show(a, c, "팔레트 색 바꾸기", "바꾸기") { v ->
                            val l = PenStore.palette(a, hl); if (i < l.size) { l[i] = v; PenStore.savePalette(a, hl, l) }; changed() } },
                    Triple(R.drawable.ic_arrow_upward, "맨 앞으로") {
                        val l = PenStore.palette(a, hl); if (i < l.size) { l.add(0, l.removeAt(i)); PenStore.savePalette(a, hl, l) }; changed() },
                    Triple(R.drawable.ic_refresh, "팔레트를 처음 색으로") { PenStore.resetPalette(a, hl); changed() },
                    Triple(R.drawable.ic_delete, "팔레트에서 빼기") {
                        val l = PenStore.palette(a, hl); if (i < l.size && l.size > 1) { l.removeAt(i); PenStore.savePalette(a, hl, l) }; changed() }))
                true
            }
        }
        cells += Ui.icon(a, R.drawable.ic_add, "색 만들기") {
            ColorPicker.show(a, cur ?: Color.BLACK, extra = "팔레트에 넣기" to { v: Int ->
                val l = PenStore.palette(a, hl); if (v !in l) l.add(v); PenStore.savePalette(a, hl, l); pick(v); changed()
            }) { v -> pick(v); changed() }
        }.apply { background = Ui.round(Ui.SURFACE2, Ui.dp(a, 12f)) }
        for (chunk in cells.chunked(8)) {
            val r = Ui.row(a)
            for (v in chunk) r.addView(v, LinearLayout.LayoutParams(Ui.dpi(a, 32), Ui.dpi(a, 32)).apply { val q = Ui.dpi(a, 3); setMargins(q, q, q, q) })
            col.addView(r)
        }
        return col
    }

    private fun head(a: Activity, s: String, right: String = "") = Ui.row(a).apply {
        setPadding(Ui.dpi(a, 3), Ui.dpi(a, 10), Ui.dpi(a, 3), Ui.dpi(a, 3))
        addView(Ui.text(a, s, 13f, bold = true), Ui.lp(0, -2, 1f))
        if (right.isNotEmpty()) addView(Ui.text(a, right, 11f, Ui.DIM))
    }

    private fun wLabel(w: Float) = "굵기 ${"%.1f".format(w)}"

    /** [get]은 지금 펜, [set]은 고른 펜(종류가 형광펜이면 도구도 바뀐다). */
    fun show(a: Activity, anchor: View, get: () -> Pen, set: (Pen) -> Unit) {
        val box = Ui.col(a).apply { val p = Ui.dpi(a, 4); setPadding(p, 0, p, p) }
        var pw: android.widget.PopupWindow? = null
        fun build() {
            box.removeAllViews()
            val pen = get()
            val hl = pen.type == Stroke.TOOL_HL
            val w304 = Ui.dpi(a, 304)     // 색 여덟 칸의 너비에 맞춘다(좁은 폰에서도 들어간다)
            fun change(p: Pen) { set(p); build(); pw?.let { Ui.fitPopup(it, anchor) } }

            // 즐겨찾기
            val fav = PenStore.favorites(a)
            box.addView(head(a, "즐겨찾기", if (fav.isEmpty()) "+를 누르면 지금 펜을 넣어요" else "길게 누르면 빼요"), LinearLayout.LayoutParams(w304, -2))
            val fr = Ui.row(a)
            for ((i, f) in fav.withIndex()) fr.addView(Ui.press(PenSample(a, f, 10f)).apply {
                background = Ui.FoldBox(if (f == pen) Ui.DIM_ACCENT else Ui.SURFACE2, Ui.dp(a, 7f))
                contentDescription = "즐겨찾기 ${i + 1}: ${PenStore.name(f.type)} ${PenStore.hex(f.color)}"
                setOnClickListener { set(f); pw?.dismiss() }
                setOnLongClickListener {
                    val l = PenStore.favorites(a); if (i < l.size) { l.removeAt(i); PenStore.saveFavorites(a, l) }
                    Ui.toast(a, "즐겨찾기에서 뺐어요"); change(get()); true
                }
            }, LinearLayout.LayoutParams(Ui.dpi(a, 54), Ui.dpi(a, 40)).apply { marginEnd = Ui.dpi(a, 6) })
            fr.addView(Ui.icon(a, R.drawable.ic_add, "지금 펜을 즐겨찾기에 넣기", 40) {
                val l = PenStore.favorites(a)
                if (get() in l) Ui.toast(a, "이미 들어 있는 펜이에요") else { l.add(get()); PenStore.saveFavorites(a, l); change(get()) }
            }.apply { background = Ui.round(Ui.SURFACE2, Ui.dp(a, 12f)) })
            box.addView(HorizontalScrollView(a).apply { isHorizontalScrollBarEnabled = false; addView(fr) }, LinearLayout.LayoutParams(w304, -2))

            // 종류
            if (!hl) {
                box.addView(head(a, "종류"), LinearLayout.LayoutParams(w304, -2))
                for (chunk in PenStore.TYPES.chunked(3)) {
                    val r = Ui.row(a)
                    for ((t, name) in chunk) {
                        val on = t == pen.type
                        val cell = Ui.press(Ui.col(a)).apply {
                            gravity = Gravity.CENTER
                            background = Ui.FoldBox(if (on) Ui.DIM_ACCENT else Ui.SURFACE2, Ui.dp(a, 8f))
                            addView(PenSample(a, Pen(t, if (pen.color or 0xFF000000.toInt() == -1) Ui.DIM else pen.color, PenStore.width(a, t)), 8f), LinearLayout.LayoutParams(-1, Ui.dpi(a, 26)))
                            addView(Ui.text(a, name, 12f, bold = on).apply { gravity = Gravity.CENTER; setPadding(0, 0, 0, Ui.dpi(a, 4)) })
                            contentDescription = name; isSelected = on
                            setOnClickListener { change(Pen(t, get().color, PenStore.width(a, t))) }
                        }
                        r.addView(cell, LinearLayout.LayoutParams(0, -2, 1f).apply { val q = Ui.dpi(a, 2); setMargins(q, q, q, q) })
                    }
                    box.addView(r, LinearLayout.LayoutParams(w304, -2))
                }
            }

            // 굵기: 보기 + 끌기
            val minW = if (hl) 8f else 0.8f
            val maxW = if (hl) 80f else 24f
            val hd = head(a, "굵기", wLabel(pen.width).removePrefix("굵기 "))
            box.addView(hd, LinearLayout.LayoutParams(w304, -2))
            val sample = PenSample(a, pen, 26f)
            box.addView(sample, LinearLayout.LayoutParams(w304, Ui.dpi(a, 38)))
            box.addView(android.widget.SeekBar(a).apply {
                max = 200
                // 가는 쪽을 더 촘촘히(제곱)
                progress = (kotlin.math.sqrt(((pen.width - minW) / (maxW - minW)).coerceIn(0f, 1f)) * 200).toInt()
                contentDescription = "굵기"
                progressTintList = android.content.res.ColorStateList.valueOf(Ui.ACCENT); thumbTintList = progressTintList
                setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(s: android.widget.SeekBar?, v: Int, fromUser: Boolean) {
                        if (!fromUser) return
                        val k = v / 200f
                        val p = get().copy(width = minW + (maxW - minW) * k * k)
                        set(p); sample.show(p)
                        (hd.getChildAt(1) as android.widget.TextView).text = "%.1f".format(p.width)
                    }
                    override fun onStartTrackingTouch(s: android.widget.SeekBar?) {}
                    override fun onStopTrackingTouch(s: android.widget.SeekBar?) {}
                })
            }, LinearLayout.LayoutParams(w304, -2))

            // 색
            box.addView(head(a, "색", "길게 누르면 바꾸거나 빼요"), LinearLayout.LayoutParams(w304, -2))
            box.addView(palette(a, hl, pen.color, { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }) { c -> change(get().copy(color = c)) })
        }
        build()
        pw = Ui.popup(anchor, box)
    }
}
