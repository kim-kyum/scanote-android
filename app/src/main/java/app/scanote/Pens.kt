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
import app.scanote.Ui.say

/** 펜 한 자루: 종류(Stroke.TOOL_*)·색·굵기 */
data class Pen(val type: String, val color: Int, val width: Float)

/** 펜 즐겨찾기·팔레트·종류마다의 굵기를 기기에 남긴다(문서와 따로, 앱 전체에서 하나). */
object PenStore {
    val TYPES = listOf(Stroke.TOOL_PEN to "만년필", Stroke.TOOL_BALL to "볼펜", Stroke.TOOL_PENCIL to "연필",
        Stroke.TOOL_BRUSH to "붓", Stroke.TOOL_CALLI to "납작펜", Stroke.TOOL_DASH to "점선")
    fun name(t: String) = if (t == Stroke.TOOL_HL) "형광펜" else TYPES.firstOrNull { it.first == t }?.second ?: "펜"

    private fun prefs(c: Context) = c.getSharedPreferences("pens", Context.MODE_PRIVATE)

    /** 팔레트 한 벌: 이름과 색 열 개. 개수는 늘 같고 색만 바꾼다(사용자: "한 팔레트 안에 있는 색의 개수는 고정하고 거기서 수정") */
    class Palette(var name: String, val colors: MutableList<Int>)
    const val SIZE = 10

    private fun pal(name: String, vararg c: Long) = Palette(name, c.map { (0xFF000000L or it).toInt() }.toMutableList())

    /** 처음부터 들어 있는 팔레트 */
    fun builtin(hl: Boolean): MutableList<Palette> = if (hl) mutableListOf(
        pal("기본", 0xFFD400, 0xFF922B, 0xFFA8A8, 0xFF6FB5, 0xD0BFFF, 0x8CE99A, 0x63E6BE, 0x66D9E8, 0x74C0FC, 0xCED4DA),
    ) else mutableListOf(
        pal("기본", 0x000000, 0x868E96, 0xD62828, 0xE8590C, 0xF5B800, 0x2B8A3E, 0x1C9CD8, 0x1A4FD6, 0x7048E8, 0x8B5A2B),
        pal("파스텔", 0x495057, 0xADB5BD, 0xFF8787, 0xFFA94D, 0xFFD43B, 0x8CE99A, 0x63E6BE, 0x74C0FC, 0xB197FC, 0xF783AC),
    )

    /** 1059까지 들어 있던 여덟 색짜리들. 손대지 않은 것은 새것으로 갈고, 고쳐 쓴 것만 이어 쓴다 */
    private val old = listOf(
        pal("기본", 0xFFD400, 0xFF922B, 0xFF6FB5, 0x8CE99A, 0x66D9E8, 0x74C0FC, 0xD0BFFF, 0xCED4DA),
        pal("연한 색", 0xFFE066, 0xFFC078, 0xFFA8A8, 0xFFA8D8, 0xB2F24B, 0x63E6BE, 0x91A7FF, 0xD9C7A3),
        pal("기본", 0x000000, 0x868E96, 0xD62828, 0xE8590C, 0xF5B800, 0x2B8A3E, 0x1A4FD6, 0x7048E8),
        pal("진한 색", 0x495057, 0x5C3A1E, 0x8C1C13, 0x1B5E20, 0x0C8599, 0x1B2A6B, 0x3B2E8C, 0x9C36B5),
        pal("밝은 색", 0xFF6B6B, 0xFF922B, 0xA0C334, 0x69B34C, 0x20C997, 0x1C9CD8, 0x4C8DFF, 0xE64980),
        pal("연한 색", 0xF783AC, 0xC49A6C, 0x66D9E8, 0xB197FC, 0xE599F7, 0xCED4DA, 0xFFFFFF, 0x8B5A2B))

    /** 1056까지 한 벌에 들어 있던 색들: 이것 말고 직접 넣은 색만 이어 쓴다 */
    private val before = pal("", 0x000000, 0x495057, 0x868E96, 0xCED4DA, 0xFFFFFF, 0x5C3A1E, 0x8B5A2B, 0xC49A6C, 0x8C1C13, 0xD62828, 0xFF6B6B, 0xE64980, 0xF783AC, 0xE8590C, 0xFF922B, 0xF5B800, 0x1B5E20, 0x2B8A3E, 0x69B34C, 0xA0C334, 0x0C8599, 0x20C997, 0x66D9E8, 0x1C9CD8, 0x1B2A6B, 0x1A4FD6, 0x4C8DFF, 0x3B2E8C, 0x7048E8, 0xB197FC, 0x9C36B5, 0xE599F7).colors.toSet()

    /** 색을 열 개씩으로: 넘치면 다음 팔레트로 나누고, 모자라면 기본 색으로 채운다 */
    private fun fit(p: Palette, hl: Boolean): List<Palette> = p.colors.distinct().ifEmpty { listOf(Color.BLACK) }.chunked(SIZE).mapIndexed { k, c ->
        Palette(if (k == 0) p.name else "${p.name} ${k + 1}", (c + builtin(hl)[0].colors.filter { it !in c }).take(SIZE).toMutableList())
    }

    private fun read(s: String?): MutableList<Palette>? = try {
        s?.let { JSONArray(it) }?.let { a -> MutableList(a.length()) { i -> a.getJSONObject(i).let { o ->
            Palette(o.getString("n"), o.getJSONArray("c").let { q -> MutableList(q.length()) { q.getInt(it) } }) } } }?.ifEmpty { null }
    } catch (_: Exception) { null }

    fun palettes(c: Context, hl: Boolean): MutableList<Palette> {
        read(prefs(c).getString(if (hl) "tenHl" else "ten", null))?.let { l -> if (l.all { it.colors.size == SIZE }) return l }
        val mine = ArrayList<Palette>()
        prefs(c).getString(if (hl) "palHl" else "pal", null)?.let { s ->      // 1056까지 쓰던 한 벌짜리
            try {
                val own = JSONArray(s).let { a -> List(a.length()) { a.getInt(it) } }.filter { it !in before && builtin(hl).none { b -> it in b.colors } && old.none { b -> it in b.colors } }
                if (own.isNotEmpty()) mine += Palette("내 팔레트", own.toMutableList())
            } catch (_: Exception) {}
        }
        read(prefs(c).getString(if (hl) "setsHl" else "sets", null))?.let { l ->
            mine.clear(); mine += l.filter { p -> old.none { it.name == p.name && it.colors == p.colors } }
        }
        val l = builtin(hl)
        for (p in mine.flatMap { fit(it, hl) }) l += Palette(if (l.any { it.name == p.name }) "내 " + p.name else p.name, p.colors)
        savePalettes(c, hl, l); setActive(c, hl, 0)
        return l
    }
    fun active(c: Context, hl: Boolean) = palettes(c, hl).size.let { n -> prefs(c).getInt(if (hl) "onHl" else "on", 0).coerceIn(0, n - 1) }
    fun setActive(c: Context, hl: Boolean, i: Int) = prefs(c).edit().putInt(if (hl) "onHl" else "on", i).apply()
    fun savePalettes(c: Context, hl: Boolean, l: List<Palette>) = prefs(c).edit().putString(if (hl) "tenHl" else "ten", JSONArray().apply {
        for (p in l) put(JSONObject().put("n", p.name).put("c", JSONArray(p.colors)))
    }.toString()).apply()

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
        if (Ui.NIGHT) {      // 펜은 흰 종이에 쓰는 것: 어두운 화면에서도 종이 위에 그은 모습으로 보인다
            val m = 5 * d
            c.drawRoundRect(m, m, width - m, height - m, 8 * d, 8 * d, android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFF1EEE7.toInt() })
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
            background = Ui.round(Ui.SURFACE, Ui.dp(a, 28f)); isVerticalScrollBarEnabled = false; addView(box)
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
    /** 색을 고치는 중인가: 켜면 색을 눌렀을 때 고르는 대신 다른 색으로 바꾼다 */
    private var editing = false

    /** 색 열 개(다섯씩 두 줄). 연필을 누르거나 색을 길게 누르면 그 자리의 색을 바꾼다 */
    fun palette(a: Activity, hl: Boolean, cur: Int?, changed: () -> Unit, pick: (Int) -> Unit): View {
        val col = Ui.col(a)
        val all = PenStore.palettes(a, hl)
        val on = PenStore.active(a, hl)
        val top = Ui.row(a)
        top.addView(Ui.press(Ui.row(a, Gravity.CENTER)).apply {
            background = Ui.round(Ui.SURFACE2, Ui.dp(a, 12f))
            addView(Ui.text(a, all[on].name, 14f, bold = true).apply { isSingleLine = true; ellipsize = android.text.TextUtils.TruncateAt.END })
            addView(android.widget.ImageView(a).apply { setImageResource(R.drawable.ic_expand_more); imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON) },
                LinearLayout.LayoutParams(Ui.dpi(a, 18), Ui.dpi(a, 18)).apply { marginStart = Ui.dpi(a, 4) })
            contentDescription = "팔레트 ${all[on].name}, 다른 팔레트 고르기"
            setOnClickListener { menu(a, hl, changed) }
        }, LinearLayout.LayoutParams(Ui.dpi(a, 204), Ui.dpi(a, 40)).apply { val q = Ui.dpi(a, 2); setMargins(q, q, q, q) })
        top.addView(Ui.button(a, if (editing) "다 했어요" else "색 바꾸기", if (editing) 0 else 1) { editing = !editing; changed() },
            LinearLayout.LayoutParams(Ui.dpi(a, 92), Ui.dpi(a, 40)).apply { marginStart = Ui.dpi(a, 2) })
        col.addView(top)
        if (editing) col.addView(Ui.text(a, "바꿀 색을 누르세요", 13f, Ui.DIM).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 4), 0, 0) })
        fun swap(i: Int) = ColorPicker.show(a, all[on].colors[i], "색 바꾸기", "바꾸기") { v ->
            all[on].colors[i] = v; PenStore.savePalettes(a, hl, all); changed()
        }
        for (row in all[on].colors.withIndex().chunked(5)) {
            val r = Ui.row(a)
            for ((i, c) in row) r.addView(Ui.swatch(a, c, !editing && cur != null && (c or 0xFF000000.toInt()) == (cur or 0xFF000000.toInt())) {
                if (editing) swap(i) else pick(c)
            }.apply { setOnLongClickListener { swap(i); true } },
                LinearLayout.LayoutParams(Ui.dpi(a, 40), Ui.dpi(a, 40)).apply { val q = Ui.dpi(a, 10); setMargins(q, Ui.dpi(a, 5), q, Ui.dpi(a, 5)) })
            col.addView(r)
        }
        return col
    }

    private fun askName(a: Activity, title: String, start: String, ok: String, done: (String) -> Unit) {
        val e = EditText(a).apply { setText(start); hint = "팔레트 이름"; isSingleLine = true; setSelectAllOnFocus(true); selectAll() }
        android.app.AlertDialog.Builder(a).setTitle(title).setView(android.widget.FrameLayout(a).apply {
            val q = Ui.dpi(a, 20); setPadding(q, q / 4, q, 0); addView(e)
        }).setPositiveButton(ok) { _, _ -> done(e.text.toString().trim().ifEmpty { start }) }.setNegativeButton("취소", null).show()
    }

    /** 팔레트 고르기·만들기·이름 바꾸기·지우기 */
    private fun menu(a: Activity, hl: Boolean, changed: () -> Unit) {
        val all = PenStore.palettes(a, hl)
        val on = PenStore.active(a, hl)
        val items = all.withIndex().map { (i, p) ->
            Triple(if (i == on) R.drawable.ic_check else R.drawable.ic_palette, p.name) { editing = false; PenStore.setActive(a, hl, i); changed() }
        }.toMutableList()
        items += Triple(R.drawable.ic_add, "새 팔레트") {
            askName(a, "새 팔레트", generateSequence(1) { it + 1 }.map { if (it == 1) "내 팔레트" else "내 팔레트 $it" }.first { n -> all.none { it.name == n } }, "만들기") { n ->      // 지금 팔레트의 색으로 시작해 바꿔 나간다
                all.add(PenStore.Palette(n, all[on].colors.toMutableList()))
                PenStore.savePalettes(a, hl, all); PenStore.setActive(a, hl, all.size - 1); editing = true; changed()
            }
        }
        items += Triple(R.drawable.ic_edit, "이름 바꾸기") {
            askName(a, "팔레트 이름", all[on].name, "바꾸기") { n -> all[on].name = n; PenStore.savePalettes(a, hl, all); changed() }
        }
        if (all.size > 1) items += Triple(R.drawable.ic_delete, "'${all[on].name}' 지우기") {
            android.app.AlertDialog.Builder(a).say("'${all[on].name}' 팔레트를 지울까요? 이미 쓴 필기는 그대로 있어요.")
                .setPositiveButton("지우기") { _, _ ->
                    editing = false
                    all.removeAt(on); PenStore.savePalettes(a, hl, all); PenStore.setActive(a, hl, on.coerceAtMost(all.size - 1)); changed()
                }.setNegativeButton("취소", null).show()
        }
        Ui.sheet(a, "팔레트", items)
    }

    private fun head(a: Activity, s: String, right: String = "") = Ui.row(a).apply {
        setPadding(Ui.dpi(a, 3), Ui.dpi(a, 10), Ui.dpi(a, 3), Ui.dpi(a, 3))
        addView(Ui.text(a, s, 13f, bold = true), Ui.lp(0, -2, 1f))
        if (right.isNotEmpty()) addView(Ui.text(a, right, 11f, Ui.DIM))
    }

    private fun wLabel(w: Float) = "굵기 ${"%.1f".format(w)}"

    /** [get]은 지금 펜, [set]은 고른 펜(종류가 형광펜이면 도구도 바뀐다). */
    fun show(a: Activity, anchor: View, get: () -> Pen, set: (Pen) -> Unit) {
        editing = false
        val box = Ui.col(a).apply { val p = Ui.dpi(a, 4); setPadding(p, 0, p, p) }
        var pw: android.widget.PopupWindow? = null
        fun build() {
            box.removeAllViews()
            val pen = get()
            val hl = pen.type == Stroke.TOOL_HL
            val w304 = Ui.dpi(a, 304)     // 색 다섯 칸의 너비에 맞춘다(좁은 폰에서도 들어간다)
            fun change(p: Pen) { set(p); build(); pw?.let { Ui.fitPopup(it, anchor) } }

            // 즐겨찾기
            val fav = PenStore.favorites(a)
            box.addView(head(a, "즐겨찾기", if (fav.isEmpty()) "+를 누르면 지금 펜을 넣어요" else "길게 누르면 빼요"), LinearLayout.LayoutParams(w304, -2))
            val fr = Ui.row(a)
            for ((i, f) in fav.withIndex()) fr.addView(Ui.press(PenSample(a, f, 10f)).apply {
                background = Ui.round(if (f == pen) Ui.KEY_PALE else Ui.SURFACE2, Ui.dp(a, 12f))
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
                            background = Ui.round(if (on) Ui.KEY_PALE else Ui.SURFACE2, Ui.dp(a, 12f))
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
            box.addView(head(a, "색"), LinearLayout.LayoutParams(w304, -2))
            box.addView(palette(a, hl, pen.color, { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }) { c -> change(get().copy(color = c)) })
        }
        build()
        pw = Ui.popup(anchor, box)
    }
}
