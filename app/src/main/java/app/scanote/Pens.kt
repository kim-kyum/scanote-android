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

    /** 팔레트 한 벌: 이름과 색 열 칸까지. 빈 칸에는 색을 더 넣을 수 있다(1066). [first]는 '처음으로'가 되돌릴 이름과 색, [mine]은 직접 만든 것 */
    class Palette(var name: String, val colors: MutableList<Int>, val first: Pair<String, List<Int>> = name to colors.toList(), val mine: Boolean = true)
    const val SIZE = 10      // 한눈에 보이는 칸(2×5). 팔레트에는 더 넣을 수 있고 아래로 밀어 본다
    const val MAX = 60

    private fun pal(name: String, vararg c: Long) = Palette(name, c.map { (0xFF000000L or it).toInt() }.toMutableList(), mine = false)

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
            val name = o.getString("n"); val c = o.getJSONArray("c").let { q -> MutableList(q.length()) { q.getInt(it) } }
            val b = (builtin(true) + builtin(false)).firstOrNull { it.name == name && (it.colors.toSet() intersect c.toSet()).size >= 5 }      // 1065까지는 처음 색을 적어 두지 않았다
            Palette(name, c, o.optJSONArray("c0")?.let { q -> o.optString("n0", name) to List(q.length()) { q.getInt(it) } } ?: b?.let { it.name to it.colors.toList() } ?: (name to c.toList()),
                if (o.has("mine")) o.getBoolean("mine") else b == null) } } }?.ifEmpty { null }
    } catch (_: Exception) { null }

    fun palettes(c: Context, hl: Boolean): MutableList<Palette> {
        read(prefs(c).getString(if (hl) "tenHl" else "ten", null))?.let { l -> return l }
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
    /** 저절로 쌓이는 '최근 사용' 팔레트의 번호 */
    const val RECENT = -1
    fun recent(c: Context, hl: Boolean): List<Int> = try { JSONArray(prefs(c).getString(if (hl) "recentHl" else "recent", "[]")).let { a -> List(a.length()) { a.getInt(it) } } } catch (_: Exception) { emptyList() }
    /** 고른 색을 맨 앞에. 이미 있으면 자리를 그대로 둔다(누를 때마다 뒤섞이지 않게) */
    fun used(c: Context, hl: Boolean, v0: Int) {
        val v = v0 or 0xFF000000.toInt(); val l = recent(c, hl)
        if (v !in l) prefs(c).edit().putString(if (hl) "recentHl" else "recent", JSONArray((listOf(v) + l).take(SIZE)).toString()).apply()
    }
    /** 색 고르는 칸을 네모로(아니면 동그라미) */
    fun square(c: Context) = prefs(c).getBoolean("square", false)
    fun setSquare(c: Context, v: Boolean) = prefs(c).edit().putBoolean("square", v).apply()

    /** 점선 펜의 모양 */
    val DASHES = listOf("dot" to "점선", "dash" to "파선", "dashdot" to "점파선")
    fun dash(c: Context) = prefs(c).getString("dash", "dot")!!
    fun setDash(c: Context, v: String) = prefs(c).edit().putString("dash", v).apply()

    /** 색 고르는 창을 색상환으로(아니면 네모 판) */
    fun wheel(c: Context) = prefs(c).getBoolean("wheel", false)
    fun setWheel(c: Context, v: Boolean) = prefs(c).edit().putBoolean("wheel", v).apply()

    // ───────────── 펜 조합(1066 사용자): 펜마다의 색·굵기와 쓸 팔레트를 한 벌로 묶어 이름을 붙인다 ─────────────

    val ALL = TYPES.map { it.first } + Stroke.TOOL_HL

    class Combo(var name: String, val pens: MutableMap<String, Pen>, var pal: String, var palHl: String, val first: JSONObject?) {
        fun json(): JSONObject = JSONObject().put("n", name).put("p", pal).put("ph", palHl).put("pens", JSONArray().apply { for (q in pens.values) put(JSONObject().put("t", q.type).put("c", q.color).put("w", q.width.toDouble())) })
    }
    private fun combo(o: JSONObject): Combo {
        val m = LinkedHashMap<String, Pen>()
        o.getJSONArray("pens").let { a -> for (i in 0 until a.length()) a.getJSONObject(i).let { m[it.getString("t")] = Pen(it.getString("t"), it.getInt("c"), it.getDouble("w").toFloat()) } }
        return Combo(o.getString("n"), m, o.optString("p"), o.optString("ph"), o.optJSONObject("first"))
    }
    private fun made(c: Context, name: String, pal: String, vararg rgb: Long): Combo {
        val m = LinkedHashMap<String, Pen>()
        for ((k, t) in ALL.withIndex()) m[t] = Pen(t, (0xFF000000L or rgb[k]).toInt(), baseWidth(t))
        return Combo(name, m, pal, "기본", null).let { Combo(it.name, it.pens, it.pal, it.palHl, it.json()) }
    }
    fun combos(c: Context): MutableList<Combo> {
        try { prefs(c).getString("combos", null)?.let { JSONArray(it) }?.let { a -> if (a.length() > 0) return MutableList(a.length()) { combo(a.getJSONObject(it)) } } } catch (_: Exception) {}
        // 처음 열 때: 기본 조합을 쥔다
        val l = mutableListOf(made(c, "기본", "기본", 0x1A4FD6, 0x000000, 0xD62828, 0x8B5A2B, 0x1C9CD8, 0x868E96, 0xFFD400),      // 사용자가 정한 기본 조합
            made(c, "오답", "기본", 0xD62828, 0xD62828, 0x868E96, 0xE8590C, 0x1A4FD6, 0xD62828, 0xFF6FB5),
            made(c, "꾸미기", "파스텔", 0xF783AC, 0x495057, 0xADB5BD, 0xB197FC, 0x63E6BE, 0x74C0FC, 0x8CE99A))
        for (x in l[0].pens.values) saveColor(c, x.type, x.color)
        prefs(c).edit().putInt("combo", 0).commit()
        saveCombos(c, l)
        return l
    }
    fun saveCombos(c: Context, l: List<Combo>) = prefs(c).edit().putString("combos", JSONArray().apply { for (q in l) put(q.json().apply { q.first?.let { put("first", it) } }) }.toString()).apply()
    fun comboAt(c: Context) = prefs(c).getInt("combo", 0).coerceIn(0, combos(c).size - 1)

    private fun palName(c: Context, hl: Boolean) = palettes(c, hl).getOrNull(active(c, hl))?.name ?: ""
    /** 지금 쥔 펜들로 만든 한 벌 */
    private fun now(c: Context, name: String, first: JSONObject?) = Combo(name, ALL.associateWith { t -> Pen(t, color(c, t, if (t == Stroke.TOOL_HL) 0xFFFFD400.toInt() else Color.BLACK), width(c, t)) }.toMutableMap(), palName(c, false), palName(c, true), first)
    /** 지금 펜들의 색·굵기·팔레트를 쓰고 있는 조합에 적어 둔다 */
    fun keepCombo(c: Context) { val l = combos(c); val k = comboAt(c); l[k] = now(c, l[k].name, l[k].first); saveCombos(c, l) }
    /** 조합으로 바꿔 쥔다 */
    fun useCombo(c: Context, k: Int) {
        val q = combos(c).getOrNull(k) ?: return
        for (x in q.pens.values) { saveColor(c, x.type, x.color); saveWidth(c, x.type, x.width) }
        for (hl in listOf(false, true)) palettes(c, hl).indexOfFirst { it.name == if (hl) q.palHl else q.pal }.let { if (it >= 0) setActive(c, hl, it) }
        prefs(c).edit().putInt("combo", k).apply()
    }
    fun newCombo(c: Context, name: String) { keepCombo(c); val l = combos(c); l += now(c, name, null).let { Combo(it.name, it.pens, it.pal, it.palHl, it.json()) }; saveCombos(c, l); prefs(c).edit().putInt("combo", l.size - 1).apply() }
    fun resetCombo(c: Context, k: Int) { val l = combos(c); val f = l[k].first ?: return; l[k] = combo(f).let { Combo(it.name, it.pens, it.pal, it.palHl, f) }; saveCombos(c, l); if (k == comboAt(c)) useCombo(c, k) }
    fun dropCombo(c: Context, k: Int) {
        val l = combos(c); if (l.size < 2 || k !in l.indices) return
        val on = comboAt(c); l.removeAt(k); saveCombos(c, l)
        if (k == on) useCombo(c, minOf(k, l.size - 1)) else if (k < on) prefs(c).edit().putInt("combo", on - 1).apply()
    }
    fun renameCombo(c: Context, k: Int, name: String) { val l = combos(c); l[k].name = name; saveCombos(c, l) }

    fun active(c: Context, hl: Boolean) = palettes(c, hl).size.let { n -> prefs(c).getInt(if (hl) "onHl" else "on", 0).coerceIn(RECENT, n - 1) }
    fun setActive(c: Context, hl: Boolean, i: Int) = prefs(c).edit().putInt(if (hl) "onHl" else "on", i).apply()
    fun savePalettes(c: Context, hl: Boolean, l: List<Palette>) = prefs(c).edit().putString(if (hl) "tenHl" else "ten", JSONArray().apply {
        for (p in l) put(JSONObject().put("n", p.name).put("c", JSONArray(p.colors)).put("n0", p.first.first).put("c0", JSONArray(p.first.second)).put("mine", p.mine))
    }.toString()).apply()

    fun favorites(c: Context): MutableList<Pen> = try {
        val a = JSONArray(prefs(c).getString("fav", "[]"))
        MutableList(a.length()) { a.getJSONObject(it).let { o -> Pen(o.getString("t"), o.getInt("c"), o.getDouble("w").toFloat()) } }
    } catch (e: Exception) { mutableListOf() }
    fun saveFavorites(c: Context, l: List<Pen>) = prefs(c).edit().putString("fav", JSONArray().apply {
        for (p in l) put(JSONObject().put("t", p.type).put("c", p.color).put("w", p.width.toDouble()))
    }.toString()).apply()

    /** 종류마다 굵기를 따로 기억한다(붓은 굵게, 볼펜은 가늘게) */
    private fun baseWidth(type: String) = when (type) {
        Stroke.TOOL_BRUSH -> 9f; Stroke.TOOL_CALLI -> 7f; Stroke.TOOL_PENCIL -> 3.5f; Stroke.TOOL_BALL -> 2.5f; Stroke.TOOL_HL -> 28f; else -> 3f }
    fun width(c: Context, type: String) = prefs(c).getFloat("w_$type", baseWidth(type))
    /** 색도 종류마다 따로(1066 사용자: "펜마다 색 다르게 정할 수 있게"). 아직 고른 적 없는 펜은 [now] */
    fun color(c: Context, type: String, now: Int) = prefs(c).getInt("c_$type", now)
    fun saveColor(c: Context, type: String, v: Int) = prefs(c).edit().putInt("c_$type", v).apply()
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
class PenSample(ctx: Context, var pen: Pen, private val maxW: Float = 14f, private val dash: String? = null) : View(ctx) {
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
            Stroke(pen.type, pen.color, w, pts, if (hl) 0.55f else 1f, x = if (pen.type == Stroke.TOOL_DASH) dash ?: PenStore.dash(context) else "").also { cache = it }
        }
        if (Ui.NIGHT) {      // 펜은 흰 종이에 쓰는 것: 어두운 화면에서도 종이 위에 그은 모습으로 보인다
            val m = 5 * d
            c.drawRoundRect(m, m, width - m, height - m, 8 * d, 8 * d, android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFF1EEE7.toInt() })
        }
        Ink.draw(c, s)
    }
}

/** 색 고르는 판(1066 2판). 네모 판: 진하기×밝기 + 세로 색 띠. 색상환: 색×진하기 + 세로 밝기 띠, 둘레의 색 고리를 누르면 그 색으로 간다 */
@SuppressLint("ViewConstructor")
private class ColorBoard(ctx: Context, val hsv: FloatArray, private val first: Int, private val changed: () -> Unit) : View(ctx) {
    var wheel = PenStore.wheel(ctx)
        set(v) { field = v; invalidate() }
    private val p = Paint(Paint.ANTI_ALIAS_FLAG)
    private val d = Ui.dp(ctx, 1f)
    private val area = android.graphics.RectF()
    private val bar = android.graphics.RectF()
    private val seg = android.graphics.Path()
    private var part = 0           // 1 판, 2 띠, 3 고리
    init { background = Ui.Snip(Ui.SURFACE2, 18 * d, 14 * d); contentDescription = "색 고르는 판" }

    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) {
        val m = 12 * d
        bar.set(w - m - 32 * d, m, w - m, h - m)
        area.set(m, m, bar.left - 12 * d, h - m)
    }
    private fun ro() = minOf(area.width(), area.height()) / 2
    private fun ri() = ro() - 20 * d

    private fun frame(c: Canvas, f: (Float) -> Unit) {     // 흰 테두리와 가는 바깥 선
        p.shader = null; p.style = Paint.Style.STROKE
        p.color = 0x221A1A1A; p.strokeWidth = d; f(2.6f * d)
        p.color = if (Ui.NIGHT) 0xFF4A4742.toInt() else Color.WHITE; p.strokeWidth = 3 * d; f(0.8f * d)
        p.style = Paint.Style.FILL
    }

    override fun onDraw(c: Canvas) {
        val hue = Color.HSVToColor(floatArrayOf(hsv[0], 1f, 1f))
        val r = 11 * d
        p.style = Paint.Style.FILL
        if (!wheel) {
            p.shader = LinearGradient(area.left, 0f, area.right, 0f, Color.WHITE, hue, Shader.TileMode.CLAMP); c.drawRoundRect(area, r, r, p)
            p.shader = LinearGradient(0f, area.top, 0f, area.bottom, Color.TRANSPARENT, Color.BLACK, Shader.TileMode.CLAMP); c.drawRoundRect(area, r, r, p)
            frame(c) { g -> c.drawRoundRect(area.left - g, area.top - g, area.right + g, area.bottom + g, r + g, r + g, p) }
            p.shader = LinearGradient(0f, bar.top, 0f, bar.bottom, IntArray(13) { Color.HSVToColor(floatArrayOf(it * 30f % 360f, 1f, 1f)) }, null, Shader.TileMode.CLAMP)
        } else {
            val x = area.centerX(); val y = area.centerY(); val a = ro(); val b = ri()
            p.shader = null
            for (k in 0 until 36) {
                p.color = Color.HSVToColor(floatArrayOf(k * 10f, if (k % 2 == 1) 0.9f else 0.72f, if (k % 2 == 1) 0.96f else 1f))
                seg.rewind()
                seg.arcTo(x - a, y - a, x + a, y + a, k * 10f, 9f, true); seg.arcTo(x - a + 13 * d, y - a + 13 * d, x + a - 13 * d, y + a - 13 * d, k * 10f + 9f, -9f, false); seg.close()
                c.drawPath(seg, p)
            }
            p.shader = android.graphics.SweepGradient(x, y, IntArray(13) { Color.HSVToColor(floatArrayOf(it * 30f % 360f, 1f, 1f)) }, null); c.drawCircle(x, y, b, p)
            p.shader = android.graphics.RadialGradient(x, y, b, Color.WHITE, 0x00FFFFFF, Shader.TileMode.CLAMP); c.drawCircle(x, y, b, p)
            frame(c) { g -> c.drawCircle(x, y, b + g, p) }
            for ((k, v) in corners().withIndex()) {        // 귀퉁이: 흰색·회색·검정, 그리고 처음 색
                val (cx, cy) = corner(k)
                p.color = v; c.drawCircle(cx, cy, 10 * d, p); frame(c) { g -> c.drawCircle(cx, cy, 10 * d + g, p) }
            }
            p.shader = LinearGradient(0f, bar.top, 0f, bar.bottom, Color.HSVToColor(floatArrayOf(hsv[0], hsv[1], 1f)), Color.BLACK, Shader.TileMode.CLAMP)
        }
        c.drawRoundRect(bar, r, r, p)
        frame(c) { g -> c.drawRoundRect(bar.left - g, bar.top - g, bar.right + g, bar.bottom + g, r + g, r + g, p) }
        fun mark(x: Float, y: Float, col: Int) {
            p.style = Paint.Style.FILL; p.color = col; c.drawCircle(x, y, 10 * d, p)
            p.style = Paint.Style.STROKE; p.color = Color.WHITE; p.strokeWidth = 3 * d; c.drawCircle(x, y, 10 * d, p)
            p.color = 0xFF1A1A1A.toInt(); p.strokeWidth = d; c.drawCircle(x, y, 11.5f * d, p); p.style = Paint.Style.FILL
        }
        fun inX(v: Float) = v.coerceIn(area.left + 9 * d, area.right - 9 * d)
        fun inY(v: Float) = v.coerceIn(area.top + 9 * d, area.bottom - 9 * d)
        if (!wheel) {
            mark(inX(area.left + hsv[1] * area.width()), inY(area.top + (1 - hsv[2]) * area.height()), Color.HSVToColor(hsv))
            mark(bar.centerX(), inY(bar.top + hsv[0] / 360f * bar.height()), hue)
        } else {
            val t = Math.toRadians(hsv[0].toDouble()); val q = hsv[1] * (ri() - 6 * d)
            mark(area.centerX() + (q * kotlin.math.cos(t)).toFloat(), area.centerY() + (q * sin(t)).toFloat(), Color.HSVToColor(floatArrayOf(hsv[0], hsv[1], 1f)))
            mark(bar.centerX(), inY(bar.top + (1 - hsv[2]) * bar.height()), Color.HSVToColor(hsv))
        }
    }
    private fun corners() = intArrayOf(Color.WHITE, 0xFF868E96.toInt(), Color.BLACK, first or 0xFF000000.toInt())
    private fun corner(k: Int) = (if (k % 2 == 0) area.left + 10 * d else area.right - 10 * d) to (if (k < 2) area.top + 10 * d else area.bottom - 10 * d)

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        val dx = e.x - area.centerX(); val dy = e.y - area.centerY(); val far = kotlin.math.hypot(dx, dy)
        if (e.actionMasked == MotionEvent.ACTION_DOWN) {
            parent?.requestDisallowInterceptTouchEvent(true)
            part = if (e.x > bar.left - 6 * d) 2 else if (!wheel) 1 else {
                val k = (0..3).firstOrNull { corner(it).let { (x, y) -> kotlin.math.hypot(e.x - x, e.y - y) < 20 * d } && far > ro() }
                if (k != null) { Color.colorToHSV(corners()[k], hsv); invalidate(); changed(); part = 0; return true }
                if (far > ri() + 2 * d) 3 else 1
            }
        }
        val v = ((e.y - bar.top) / bar.height()).coerceIn(0f, 1f)
        val ang = ((Math.toDegrees(kotlin.math.atan2(dy, dx).toDouble()) + 360) % 360).toFloat()
        when {
            part == 0 -> return true
            part == 2 -> if (wheel) hsv[2] = 1 - v else hsv[0] = (v * 360f).coerceAtMost(359.9f)
            part == 3 -> { hsv[0] = (Math.round(ang / 10f) * 10 % 360).toFloat(); if (hsv[1] < 0.3f) hsv[1] = 0.9f; if (hsv[2] < 0.3f) hsv[2] = 0.9f }
            wheel -> { hsv[0] = ang.coerceAtMost(359.9f); hsv[1] = (far / (ri() - 6 * d)).coerceIn(0f, 1f) }
            else -> { hsv[1] = ((e.x - area.left) / area.width()).coerceIn(0f, 1f); hsv[2] = 1 - ((e.y - area.top) / area.height()).coerceIn(0f, 1f) }
        }
        invalidate(); changed()
        return true
    }
}

/** 이어 붙은 색 일곱 칸: 가운데가 지금 색. 누르면 그 색으로 */
private class StepBar(ctx: Context, var pick: (Int) -> Unit) : View(ctx) {
    private var l = IntArray(7)
    private val p = Paint(Paint.ANTI_ALIAS_FLAG); private val clip = android.graphics.Path(); private val d = Ui.dp(ctx, 1f)
    fun show(c: IntArray) { l = c; invalidate() }
    override fun onDraw(c: Canvas) {
        val w = width / 7f; val m = 5 * d
        clip.rewind(); clip.addRoundRect(0f, m, width.toFloat(), height - m, 11 * d, 11 * d, android.graphics.Path.Direction.CW)
        c.save(); c.clipPath(clip)
        for (k in 0..6) { p.color = l[k]; c.drawRect(k * w - 0.5f, m, (k + 1) * w + 0.5f, height - m, p) }
        c.restore()
        p.color = Ui.SURFACE; c.drawRoundRect(3 * w - 3 * d, 0f, 4 * w + 3 * d, height.toFloat(), 11 * d, 11 * d, p)
        p.color = l[3]; c.drawRoundRect(3 * w, 3 * d, 4 * w, height - 3 * d, 9 * d, 9 * d, p)
    }
    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (e.actionMasked == MotionEvent.ACTION_UP) { val k = (e.x / (width / 7f)).toInt(); if (k in 0..6 && k != 3) pick(l[k]) }
        return true
    }
}

object ColorPicker {
    /** [extra]가 있으면 '쓰기' 옆에 단추를 하나 더 둔다. [type]은 쓴 모습을 보여 줄 펜 */
    fun show(a: Activity, start: Int, title: String = "색 만들기", ok: String = "쓰기", extra: Pair<String, (Int) -> Unit>? = null, type: String = Stroke.TOOL_PEN, done: (Int) -> Unit) {
        val dlg = android.app.Dialog(a, R.style.Scanote_Sheet)
        val hsv = FloatArray(3); Color.colorToHSV(start, hsv)
        var color = start or 0xFF000000.toInt()
        val hl = type == Stroke.TOOL_HL
        val box = Ui.col(a).apply { val p = Ui.dpi(a, 16); setPadding(p, Ui.dpi(a, 14), p, p) }
        val pen = PenView(a, type, color).apply { hold(true, move = false) }
        val line = PenSample(a, Pen(type, color, PenStore.width(a, type).coerceAtLeast(if (hl) 20f else 4f)), 26f)
        val light = StepBar(a) { }; val near = StepBar(a) { }
        val code = EditText(a)
        var typing = false
        lateinit var board: ColorBoard
        fun steps() {
            val (h, s, v) = Triple(hsv[0], hsv[1], hsv[2])
            val lo = maxOf(v * 0.3f, 0.06f)
            light.show(IntArray(7) { k -> if (k == 3) color else if (k < 3) { val t = (3 - k) / 3f; Color.HSVToColor(floatArrayOf(h, s * (1 - 0.8f * t), v + (1 - v) * t)) } else Color.HSVToColor(floatArrayOf(h, s, v + (lo - v) * (k - 3) / 3f)) })
            near.show(IntArray(7) { k -> if (k == 3) color else Color.HSVToColor(floatArrayOf((h + (k - 3) * 17f + 360f) % 360f, maxOf(s, 0.15f), v)) })
        }
        fun fresh(from: Boolean) {      // from: 번호를 직접 적는 중이면 글자는 건드리지 않는다
            pen.show(type, color); line.show(line.pen.copy(color = color)); steps()
            if (!from) { typing = true; code.setText(PenStore.hex(color)); code.error = null; typing = false }
        }
        fun to(c: Int) { color = c or 0xFF000000.toInt(); Color.colorToHSV(color, hsv); board.invalidate(); fresh(false) }
        board = ColorBoard(a, hsv, start) { color = Color.HSVToColor(hsv); fresh(false) }
        light.pick = ::to; near.pick = ::to

        val kinds = Ui.Seg(a, listOf(R.drawable.ic_square to "", R.drawable.ic_circle to ""), 14f, 38, true) { i -> PenStore.setWheel(a, i == 1); board.wheel = i == 1 }
        kinds.icon(0, R.drawable.ic_square, "네모 판"); kinds.icon(1, R.drawable.ic_circle, "색상환"); kinds.background = Ui.round(Ui.SURFACE2, Ui.dp(a, 12f))
        kinds.set(if (board.wheel) 1 else 0)
        box.addView(Ui.row(a).apply { addView(Ui.text(a, title, 18f, bold = true).apply { setPadding(Ui.dpi(a, 4), 0, 0, 0) }, Ui.lp(0, -2, 1f)); addView(kinds) }, Ui.lp(-1, -2))
        box.addView(board, LinearLayout.LayoutParams(-1, Ui.dpi(a, 262)).apply { topMargin = Ui.dpi(a, 12) })
        box.addView(Ui.row(a).apply {
            background = Ui.Snip(0xFFF4F2ED.toInt(), Ui.dp(a, 12f), Ui.dp(a, 11f))      // 종이에 쓴 모습: 밤에도 밝다
            addView(pen, LinearLayout.LayoutParams(Ui.dpi(a, 62), -1)); addView(line, LinearLayout.LayoutParams(0, -1, 1f))
        }, LinearLayout.LayoutParams(-1, Ui.dpi(a, 70)).apply { topMargin = Ui.dpi(a, 12) })
        box.addView(light, LinearLayout.LayoutParams(-1, Ui.dpi(a, 46)).apply { topMargin = Ui.dpi(a, 8) })
        box.addView(near, LinearLayout.LayoutParams(-1, Ui.dpi(a, 46)).apply { topMargin = Ui.dpi(a, 2) })
        val rc = PenStore.recent(a, hl).take(7)
        if (rc.isNotEmpty()) box.addView(Ui.row(a).apply {
            for (k in 0..6) addView(rc.getOrNull(k)?.let { c -> PenBox.cell(a, c).apply { contentDescription = "최근 색 ${k + 1}"; setOnClickListener { to(c) } } } ?: View(a), LinearLayout.LayoutParams(0, Ui.dpi(a, 44), 1f))
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = Ui.dpi(a, 4) })

        code.apply {
            textSize = 15f; setTextColor(Ui.ON); setHintTextColor(Ui.DIM); hint = "#1A4FD6"; contentDescription = "색 번호"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS; isSingleLine = true
            background = Ui.round(Ui.BG, Ui.dp(a, 12f)); setPadding(Ui.dpi(a, 14), 0, Ui.dpi(a, 14), 0)
        }
        code.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, af: Int) {}
            override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) {}
            override fun afterTextChanged(s: android.text.Editable?) {
                if (typing) return
                val v = PenStore.parse(s.toString()) ?: return
                color = v; Color.colorToHSV(v, hsv); board.invalidate(); fresh(true)
            }
        })
        fun use(f: (Int) -> Unit) {
            if (PenStore.parse(code.text.toString()) == null) { code.error = "#1A4FD6이나 26, 79, 214처럼 적어 주세요"; return }
            dlg.dismiss(); f(color)
        }
        box.addView(Ui.row(a).apply {
            addView(code, LinearLayout.LayoutParams(0, Ui.dpi(a, 44), 1f))
            addView(Ui.button(a, "취소", 2) { dlg.dismiss() })
            extra?.let { (label, f) -> addView(Ui.button(a, label, 1) { use(f) }, Ui.lp().apply { marginEnd = Ui.dpi(a, 8) }) }
            addView(Ui.button(a, ok, 0) { use(done) }, LinearLayout.LayoutParams(-2, Ui.dpi(a, 44)))
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = Ui.dpi(a, 10) })
        fresh(false)
        dlg.setContentView(android.widget.ScrollView(a).apply {
            background = Ui.round(Ui.SURFACE, Ui.dp(a, 26f)); isVerticalScrollBarEnabled = false; addView(box)
        })
        dlg.window?.apply {
            setGravity(Gravity.CENTER)
            setLayout(Ui.dpi(a, minOf(380, a.resources.configuration.screenWidthDp - 24)), ViewGroup.LayoutParams.WRAP_CONTENT)
            setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE or android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_HIDDEN)
        }
        dlg.show()
    }
}

/** 펜 상자: 즐겨찾기 · 종류 · 굵기 · 팔레트 */
object PenBox {
    /** 색을 고치는 중인가: 켜면 색을 눌렀을 때 고르는 대신 다른 색으로 바꾼다 */
    private var editing = false
    private var whole = false         // 모든 팔레트 보기
    private var sets = false          // 펜 조합 고르기
    private var fixing = false        // 펜 조합을 고치는 중
    private var slid = 0              // 팔레트를 아래로 민 만큼
    private var lastBox = Stroke.TOOL_PEN      // 색 고르는 창에 보일 펜

    fun cell(a: Activity, c: Int, on: Boolean = false): View = Cell(a, c, on, false, false, PenStore.square(a))

    /** 모든 팔레트를 한 줄씩. 색을 누르면 그 색을 쥐고, 이름을 누르면 그 팔레트로 간다 */
    private fun wholeView(a: Activity, hl: Boolean, cur: Int?, changed: () -> Unit, pick: (Int) -> Unit): View {
        val col = Ui.col(a); val w = Ui.dpi(a, 304)
        col.addView(Ui.row(a).apply {
            addView(Ui.text(a, "모든 팔레트", 15f, bold = true).apply { setPadding(Ui.dpi(a, 6), 0, 0, 0) }, Ui.lp(0, -2, 1f))
            addView(Ui.icon(a, R.drawable.ic_close, "닫기", 40) { whole = false; changed() })
        }, LinearLayout.LayoutParams(w, -2))
        val all = PenStore.palettes(a, hl); val on = PenStore.active(a, hl)
        for (k in -1 until all.size) {
            val cs = if (k < 0) PenStore.recent(a, hl) else all[k].colors
            if (k < 0 && cs.isEmpty()) continue
            fun go() { PenStore.setActive(a, hl, k); whole = false }
            col.addView(Ui.press(Ui.col(a)).apply {
                background = Ui.round(if (k == on) Ui.KEY_PALE else Color.TRANSPARENT, Ui.dp(a, 14f))
                setPadding(Ui.dpi(a, 4), Ui.dpi(a, 6), Ui.dpi(a, 4), Ui.dpi(a, 4))
                addView(Ui.text(a, if (k < 0) "최근 사용" else all[k].name, 13f, bold = true).apply { setPadding(Ui.dpi(a, 4), 0, 0, 0) })
                for (row in 0..(cs.size - 1).coerceAtLeast(0) / 10) addView(Ui.row(a).apply {
                    for (i in 10 * row..10 * row + 9) addView(cs.getOrNull(i)?.let { c -> Cell(a, c, cur != null && (c or 0xFF000000.toInt()) == (cur or 0xFF000000.toInt()), false, false, PenStore.square(a), 12f).apply {
                        contentDescription = "${i + 1}번째 색"; setOnClickListener { go(); pick(c); changed() } } } ?: View(a), LinearLayout.LayoutParams(0, Ui.dpi(a, 38), 1f))
                }, LinearLayout.LayoutParams(-1, -2))
                setOnClickListener { go(); changed() }
            }, LinearLayout.LayoutParams(w, -2).apply { topMargin = Ui.dpi(a, 2) })
        }
        col.addView(Ui.button(a, "새 팔레트", 1) { fresh(a, hl, cur) { whole = false; changed() } }, LinearLayout.LayoutParams(w, Ui.dpi(a, 42)).apply { topMargin = Ui.dpi(a, 8) })
        return col
    }

    private fun fresh(a: Activity, hl: Boolean, cur: Int?, changed: () -> Unit) {
        val all = PenStore.palettes(a, hl)
        val n0 = generateSequence(1) { it + 1 }.map { if (it == 1) "내 팔레트" else "내 팔레트 $it" }.first { n -> all.none { it.name == n } }
        askName(a, "새 팔레트", n0, "만들기") { n ->      // 지금 색 하나로 시작해 채워 나간다
            all.add(PenStore.Palette(n, mutableListOf((cur ?: all[0].colors[0]) or 0xFF000000.toInt())))
            PenStore.savePalettes(a, hl, all); PenStore.setActive(a, hl, all.size - 1); editing = true; changed()
        }
    }

    /** 펜 조합 고르기: 한 벌에 펜 일곱 자루. 누르면 그 벌로 바꿔 쥔다 */
    private fun setsView(a: Activity, done: () -> Unit, changed: () -> Unit): View {
        val col = Ui.col(a); val w = Ui.dpi(a, 304)
        PenStore.keepCombo(a)
        val l = PenStore.combos(a); val on = PenStore.comboAt(a)
        col.addView(Ui.row(a).apply {
            addView(Ui.text(a, "펜 조합", 15f, bold = true).apply { setPadding(Ui.dpi(a, 6), 0, 0, 0) }, Ui.lp(0, -2, 1f))
            addView(Ui.icon(a, R.drawable.ic_close, "닫기", 40) { sets = false; fixing = false; changed() })
        }, LinearLayout.LayoutParams(w, -2))
        val rows = Ui.col(a).apply { val q = Ui.dpi(a, 6); setPadding(q, q, q, q) }
        for ((k, q) in l.withIndex()) rows.addView(Ui.press(Ui.col(a)).apply {
            background = Ui.round(if (k == on) Ui.KEY_PALE else Color.TRANSPARENT, Ui.dp(a, 12f))
            setPadding(Ui.dpi(a, 8), Ui.dpi(a, if (fixing) 2 else 6), Ui.dpi(a, if (fixing) 0 else 8), 0)
            addView(Ui.row(a).apply {
                addView(Ui.press(Ui.text(a, q.name, 15f, bold = true)).apply {
                    isSingleLine = true; ellipsize = android.text.TextUtils.TruncateAt.END; gravity = Gravity.CENTER_VERTICAL
                    if (fixing) { contentDescription = "조합 ${q.name}, 누르면 이름 바꾸기"; setOnClickListener { askName(a, "조합 이름", q.name, "바꾸기") { n -> PenStore.renameCombo(a, k, n); changed() } } } else isClickable = false
                }, LinearLayout.LayoutParams(0, if (fixing) Ui.dpi(a, 36) else -2, 1f))
                if (!fixing) addView(Ui.text(a, q.pal, 13f, Ui.DIM)) else {
                    addView(Ui.icon(a, R.drawable.ic_refresh, "${q.name} 처음으로", 36) { android.app.AlertDialog.Builder(a).say("'${q.name}' 조합의 이름과 펜을 처음으로 되돌릴까요?").setPositiveButton("되돌리기") { _, _ -> PenStore.resetCombo(a, k); if (k == on) done() else changed() }.setNegativeButton("취소", null).show() })
                    if (l.size > 1) addView(Ui.press(MinusView(a)).apply { contentDescription = "${q.name} 지우기"; setOnClickListener {
                        android.app.AlertDialog.Builder(a).say("'${q.name}' 조합을 지울까요? 이미 쓴 필기는 그대로 있어요.").setPositiveButton("지우기") { _, _ -> PenStore.dropCombo(a, k); if (k == on) done() else changed() }.setNegativeButton("취소", null).show() } }, LinearLayout.LayoutParams(Ui.dpi(a, 36), Ui.dpi(a, 36)))
                }
            }, LinearLayout.LayoutParams(-1, -2))
            addView(Ui.row(a).apply {
                for (t in PenStore.ALL) addView(PenView(a, t, q.pens[t]?.color ?: Color.BLACK).apply { hold(true, move = false) }, LinearLayout.LayoutParams(0, Ui.dpi(a, 44), 1f))
            }, LinearLayout.LayoutParams(-1, -2))
            contentDescription = "조합 ${q.name}"; isSelected = k == on
            if (!fixing) setOnClickListener { PenStore.useCombo(a, k); sets = false; done() }
        }, LinearLayout.LayoutParams(-1, -2).apply { if (k > 0) topMargin = Ui.dpi(a, 4) })
        if (fixing) rows.addView(Ui.icon(a, R.drawable.ic_add, "새 조합") { askName(a, "새 조합", generateSequence(l.size + 1) { it + 1 }.map { "조합 $it" }.first { n -> l.none { it.name == n } }, "만들기") { n -> PenStore.newCombo(a, n); done() } }.apply {
            background = Ui.round(Color.TRANSPARENT, Ui.dp(a, 12f), Ui.LINE, Ui.dpi(a, 1)) }, LinearLayout.LayoutParams(-1, Ui.dpi(a, 44)).apply { topMargin = Ui.dpi(a, 6) })
        col.addView(Ui.row(a).apply {
            background = Ui.Snip(Ui.BG, Ui.dp(a, 12f), Ui.dp(a, 11f)); clipToOutline = true
            addView(rows, LinearLayout.LayoutParams(0, -2, 1f))
            addView(tab(a, fixing, "조합 수정") { fixing = !fixing; changed() }, LinearLayout.LayoutParams(Ui.dpi(a, 46), -1))
        }, LinearLayout.LayoutParams(w, -2).apply { topMargin = Ui.dpi(a, 4) })
        return col
    }

    /** 상자 오른쪽의 수정 탭: 연필을 누르면 고치고 체크를 누르면 끝낸다 */
    private fun tab(a: Activity, on: Boolean, name: String, f: () -> Unit) = Ui.icon(a, if (on) R.drawable.ic_check else R.drawable.ic_edit, if (on) "수정 끝내기" else name) { f() }.apply {
        background = Ui.Snip(if (on) Ui.ACCENT else Ui.SURFACE2, Ui.dp(a, 12f), Ui.dp(a, 11f))
        imageTintList = android.content.res.ColorStateList.valueOf(if (on) Ui.ON_ACCENT else Ui.ON)
    }

    /** 색 한 칸. 고치는 중이면 귀퉁이에 빼기 표시가 붙는다. 색 이름이나 번호는 쓰지 않는다(사용자) */
    private class Cell(ctx: Context, val c: Int?, val on: Boolean, val cut: Boolean, val plus: Boolean, val square: Boolean, val rad: Float = 17f) : View(ctx) {
        private val p = Paint(Paint.ANTI_ALIAS_FLAG)
        override fun onDraw(cv: Canvas) {
            val d = Ui.dp(context, 1f); val x = width / 2f; val y = height / 2f; val r = rad * d
            fun box(q: Float) { if (square) cv.drawRoundRect(x - q, y - q, x + q, y + q, r * 0.47f + (q - r), r * 0.47f + (q - r), p) else cv.drawCircle(x, y, q, p) }
            p.style = Paint.Style.FILL; p.pathEffect = null
            if (c != null) {
                p.color = c or 0xFF000000.toInt(); box(r)
                p.style = Paint.Style.STROKE
                p.color = Ui.LINE; p.strokeWidth = d; box(r - d / 2)
                if (on) { p.color = Ui.KEY; p.strokeWidth = 2.5f * d; box(r + (if (rad < 15f) 2.5f else 4f) * d) }
                if (cut) {
                    val cx = x + r * 0.82f; val cy = y - r * 0.82f
                    p.style = Paint.Style.FILL; p.color = Ui.LINE; cv.drawCircle(cx, cy + d, 9.5f * d, p); p.color = Ui.SURFACE; cv.drawCircle(cx, cy, 9 * d, p)
                    p.style = Paint.Style.STROKE; p.color = Ui.DANGER; p.strokeWidth = 2.2f * d; p.strokeCap = Paint.Cap.ROUND; cv.drawLine(cx - 4 * d, cy, cx + 4 * d, cy, p)
                }
            } else {
                p.style = Paint.Style.STROKE; p.color = Ui.DIM_ACCENT; p.strokeWidth = 1.4f * d; p.pathEffect = android.graphics.DashPathEffect(floatArrayOf(4 * d, 3.5f * d), 0f); box(r - d)
                p.pathEffect = null
                if (plus) { p.color = Ui.DIM; p.strokeWidth = 2 * d; p.strokeCap = Paint.Cap.ROUND; cv.drawLine(x - 5 * d, y, x + 5 * d, y, p); cv.drawLine(x, y - 5 * d, x, y + 5 * d, p) }
            }
        }
    }

    /** 상자 안에서 위아래로 미는 칸. 바깥이 먼저 가로채지 않게 한다 */
    private class Slide(ctx: Context) : android.widget.ScrollView(ctx) {
        init { isVerticalScrollBarEnabled = true; isScrollbarFadingEnabled = false; overScrollMode = OVER_SCROLL_NEVER; isVerticalFadingEdgeEnabled = true; setFadingEdgeLength(Ui.dpi(ctx, 14)) }
        override fun dispatchTouchEvent(e: android.view.MotionEvent): Boolean { if (e.actionMasked == android.view.MotionEvent.ACTION_DOWN) parent?.requestDisallowInterceptTouchEvent(true); return super.dispatchTouchEvent(e) }
    }

    /** 색 상자(1066 사용자 설계): ‹ 이름 › 아래에 두 줄 다섯 칸, 오른쪽에 수정 탭. 이름을 누르면 이름을 바꾸고,
     *  수정하는 동안에는 눌러서 빼고 빈 칸의 +로 넣는다. 맨 앞 팔레트는 저절로 쌓이는 '최근 사용' */
    fun palette(a: Activity, hl: Boolean, cur: Int?, changed: () -> Unit, pick: (Int) -> Unit): View {
        if (whole) return wholeView(a, hl, cur, changed, pick)
        val col = Ui.col(a)
        val all = PenStore.palettes(a, hl)
        val on = PenStore.active(a, hl)
        val own = all.getOrNull(on)
        if (own == null) editing = false
        val colors = own?.colors ?: PenStore.recent(a, hl)
        fun save() { PenStore.savePalettes(a, hl, all); changed() }
        fun go(d: Int) { editing = false; slid = 0; PenStore.setActive(a, hl, (on + 1 + d + all.size + 1) % (all.size + 1) - 1); changed() }
        val w = Ui.dpi(a, 304)
        col.addView(Ui.row(a).apply {
            addView(Ui.icon(a, R.drawable.ic_chevron_left, "앞 팔레트", 40) { go(-1) })
            addView(Ui.press(Ui.text(a, own?.name ?: "최근 사용", 15f, bold = true)).apply {
                gravity = Gravity.CENTER; isSingleLine = true; ellipsize = android.text.TextUtils.TruncateAt.END
                if (own != null) { contentDescription = "팔레트 ${own.name}, 누르면 이름 바꾸기"
                    setOnClickListener { askName(a, "팔레트 이름", own.name, "바꾸기") { n -> own.name = n; save() } } }
            }, LinearLayout.LayoutParams(0, Ui.dpi(a, 40), 1f))
            addView(Ui.icon(a, R.drawable.ic_chevron_right, "다음 팔레트", 40) { go(1) })
            addView(Ui.icon(a, R.drawable.ic_grid, "모든 팔레트 보기", 40) { editing = false; whole = true; changed() }.apply { background = Ui.round(Ui.SURFACE2, Ui.dp(a, 12f)) })
        }, LinearLayout.LayoutParams(w, -2))
        val grid = Ui.col(a).apply { val q = Ui.dpi(a, 5); setPadding(q, q, q, q) }
        val n = (colors.size + (if (editing) 1 else 0) + 4) / 5
        for (row in 0 until maxOf(2, n)) {
            val r = Ui.row(a)
            for (k in 0..4) {
                val i = 5 * row + k; val c = colors.getOrNull(i)
                r.addView(Cell(a, c, !editing && c != null && cur != null && (c or 0xFF000000.toInt()) == (cur or 0xFF000000.toInt()), editing, editing && i == colors.size, PenStore.square(a)).apply {
                    contentDescription = if (c != null) (if (editing) "${i + 1}번째 색 빼기" else "${i + 1}번째 색") else if (editing && i == colors.size) "색 넣기" else "빈 칸"
                    if (c != null) {
                        setOnClickListener { if (!editing) pick(c) else if (colors.size < 2) Ui.toast(a, "색이 하나는 있어야 해요") else { own!!.colors.removeAt(i); save() } }
                        if (own != null) setOnLongClickListener { ColorPicker.show(a, c, "색 바꾸기", "바꾸기", type = if (hl) Stroke.TOOL_HL else lastBox) { v -> own.colors[i] = v; save() }; true }
                    } else if (editing && i <= colors.size) setOnClickListener { ColorPicker.show(a, cur ?: colors.last(), "색 넣기", "넣기", type = if (hl) Stroke.TOOL_HL else lastBox) { v ->
                        if (v in own!!.colors) Ui.toast(a, "이미 들어 있는 색이에요") else if (own.colors.size >= PenStore.MAX) Ui.toast(a, "한 팔레트에는 ${PenStore.MAX}개까지 넣을 수 있어요") else { own.colors.add(v); slid = Int.MAX_VALUE; save() } } }
                }, LinearLayout.LayoutParams(0, Ui.dpi(a, 48), 1f))
            }
            grid.addView(r, LinearLayout.LayoutParams(-1, -2))
        }
        col.addView(Ui.row(a).apply {
            background = Ui.Snip(Ui.BG, Ui.dp(a, 12f), Ui.dp(a, 11f)); clipToOutline = true
            if (n <= 2) addView(grid, LinearLayout.LayoutParams(0, -2, 1f)) else addView(Slide(a).apply {
                addView(grid); val at = slid
                post { scrollTo(0, if (at == Int.MAX_VALUE) grid.height else at); setOnScrollChangeListener { _, _, y, _, _ -> slid = y } }
            }, LinearLayout.LayoutParams(0, Ui.dpi(a, 2 * 48 + 10 + 12), 1f))      // 셋째 줄이 살짝 보여 더 있는 것을 알린다
            if (own != null) addView(tab(a, editing, "팔레트 수정") { editing = !editing; changed() }, LinearLayout.LayoutParams(Ui.dpi(a, 46), -1))
        }, LinearLayout.LayoutParams(w, -2))
        if (editing && own != null) col.addView(Ui.row(a).apply {
            fun b(t: String, k: Int, f: () -> Unit) = addView(Ui.button(a, t, k) { f() }, LinearLayout.LayoutParams(0, Ui.dpi(a, 42), 1f).apply { if (childCount > 0) marginStart = Ui.dpi(a, 8) })
            b("처음으로", 1) {
                android.app.AlertDialog.Builder(a).say("이름과 색을 처음으로 되돌릴까요?").setPositiveButton("되돌리기") { _, _ ->
                    own.name = own.first.first; own.colors.clear(); own.colors.addAll(own.first.second); save()
                }.setNegativeButton("취소", null).show()
            }
            b("새 팔레트", 1) { fresh(a, hl, cur, changed) }
            if (own.mine) b("지우기", 1) {
                android.app.AlertDialog.Builder(a).say("'${own.name}' 팔레트를 지울까요? 이미 쓴 필기는 그대로 있어요.").setPositiveButton("지우기") { _, _ ->
                    editing = false; all.removeAt(on); PenStore.savePalettes(a, hl, all); PenStore.setActive(a, hl, (on - 1).coerceAtLeast(0)); changed()
                }.setNegativeButton("취소", null).show()
            }
        }, LinearLayout.LayoutParams(w, -2).apply { topMargin = Ui.dpi(a, 10) })
        return col
    }

    private fun askName(a: Activity, title: String, start: String, ok: String, done: (String) -> Unit) = Ui.askName(a, title, start, title, ok) { done(it.ifEmpty { start }) }

    /** 필기 설정: 색 고르는 칸을 동그라미로 할지 네모로 할지 눈으로 보고 고른다 */
    fun shapeChoice(a: Activity): View {
        val row = Ui.row(a)
        fun build() {
            row.removeAllViews()
            for (sq in listOf(false, true)) row.addView(Ui.press(Ui.row(a, Gravity.CENTER)).apply {
                val now = PenStore.square(a) == sq
                background = Ui.round(if (now) Ui.KEY_PALE else Ui.SURFACE2, Ui.dp(a, 12f), if (now) Ui.KEY else 0, if (now) Ui.dpi(a, 2) else 0)
                contentDescription = if (sq) "네모" else "동그라미"; isSelected = now
                for (k in listOf(7, 2, 4)) addView(Cell(a, PenStore.builtin(false)[0].colors[k], false, false, false, sq), LinearLayout.LayoutParams(Ui.dpi(a, 42), Ui.dpi(a, 48)))
                setOnClickListener { PenStore.setSquare(a, sq); build() }
            }, LinearLayout.LayoutParams(0, -2, 1f).apply { if (sq) marginStart = Ui.dpi(a, 10) })
        }
        build()
        return row
    }

    private fun head(a: Activity, s: String, right: String = "") = Ui.row(a).apply {
        setPadding(Ui.dpi(a, 3), Ui.dpi(a, 10), Ui.dpi(a, 3), Ui.dpi(a, 3))
        addView(Ui.text(a, s, 13f, bold = true), Ui.lp(0, -2, 1f))
        if (right.isNotEmpty()) addView(Ui.text(a, right, 11f, Ui.DIM))
    }

    private fun wLabel(w: Float) = "굵기 ${"%.1f".format(w)}"

    /** [get]은 지금 펜, [set]은 고른 펜(종류가 형광펜이면 도구도 바뀐다). */
    fun show(a: Activity, anchor: View, get: () -> Pen, set: (Pen) -> Unit, swapped: () -> Unit = {}) {
        editing = false; whole = false; sets = false; fixing = false; slid = 0
        val box = Ui.col(a).apply { val p = Ui.dpi(a, 4); setPadding(p, 0, p, p) }
        var pw: android.widget.PopupWindow? = null
        fun build() {
            box.removeAllViews()
            val pen = get()
            val hl = pen.type == Stroke.TOOL_HL
            val w304 = Ui.dpi(a, 304)     // 색 다섯 칸의 너비에 맞춘다(좁은 폰에서도 들어간다)
            lastBox = if (hl) lastBox else pen.type
            fun again() { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }
            fun change(p: Pen) { set(p); again() }
            if (sets) {
                box.addView(setsView(a, { get().type.let { t -> change(Pen(t, PenStore.color(a, t, get().color), PenStore.width(a, t))) }; swapped() }, ::again))
                return
            }
            if (whole) { box.addView(palette(a, hl, pen.color, ::again) { c -> PenStore.used(a, hl, c); set(get().copy(color = c)) }); return }
            box.addView(Ui.press(Ui.row(a)).apply {       // 지금 쓰는 조합
                background = Ui.round(Ui.SURFACE2, Ui.dp(a, 12f)); setPadding(Ui.dpi(a, 14), 0, Ui.dpi(a, 8), 0)
                addView(Ui.text(a, PenStore.combos(a)[PenStore.comboAt(a)].name, 14f, bold = true).apply { isSingleLine = true; ellipsize = android.text.TextUtils.TruncateAt.END }, Ui.lp(0, -2, 1f))
                addView(Ui.text(a, "펜 조합", 13f, Ui.DIM))
                addView(android.widget.ImageView(a).apply { setImageResource(R.drawable.ic_chevron_right); imageTintList = android.content.res.ColorStateList.valueOf(Ui.DIM) }, LinearLayout.LayoutParams(Ui.dpi(a, 20), Ui.dpi(a, 20)))
                contentDescription = "펜 조합 바꾸기"
                setOnClickListener { sets = true; again() }
            }, LinearLayout.LayoutParams(w304, Ui.dpi(a, 42)).apply { topMargin = Ui.dpi(a, 4) })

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
            run {
                box.addView(View(a), LinearLayout.LayoutParams(1, Ui.dpi(a, 8)))
                for (chunk in (PenStore.ALL.map { it to PenStore.name(it) }).chunked(4)) {
                    val r = Ui.row(a)
                    for ((t, name) in chunk) {
                        val on = t == pen.type
                        val own = if (on) pen.color else PenStore.color(a, t, pen.color)
                        val cell = Ui.press(Ui.col(a)).apply {
                            gravity = Gravity.CENTER
                            background = Ui.Snip(if (on) Ui.KEY_PALE else Ui.BG, Ui.dp(a, 12f), Ui.dp(a, 10f))
                            addView(PenView(a, t, own).apply { hold(on, move = false) }, LinearLayout.LayoutParams(-1, Ui.dpi(a, 62)))
                            addView(Ui.text(a, name, 12f, bold = on).apply { gravity = Gravity.CENTER; setPadding(0, Ui.dpi(a, 3), 0, Ui.dpi(a, 5)) })
                            contentDescription = name; isSelected = on
                            setOnClickListener { change(Pen(t, PenStore.color(a, t, get().color), PenStore.width(a, t))) }
                        }
                        r.addView(cell, LinearLayout.LayoutParams(0, -2, 1f).apply { val q = Ui.dpi(a, 2); setMargins(q, q, q, q) })
                    }
                    repeat(4 - chunk.size) { r.addView(View(a), LinearLayout.LayoutParams(0, 1, 1f).apply { val q = Ui.dpi(a, 2); setMargins(q, q, q, q) }) }
                    box.addView(r, LinearLayout.LayoutParams(w304, -2))
                }
            }

            // 점선 펜: 점선·파선·점파선
            if (pen.type == Stroke.TOOL_DASH) box.addView(Ui.row(a).apply {
                for ((k, name) in PenStore.DASHES) addView(Ui.press(Ui.col(a)).apply {
                    val on = k == PenStore.dash(a)
                    background = Ui.round(if (on) Ui.KEY_PALE else Ui.SURFACE2, Ui.dp(a, 12f)); contentDescription = name; isSelected = on
                    addView(PenSample(a, Pen(Stroke.TOOL_DASH, pen.color, 3f), 8f, k), LinearLayout.LayoutParams(-1, Ui.dpi(a, 26)))
                    addView(Ui.text(a, name, 12f, bold = on).apply { gravity = Gravity.CENTER; setPadding(0, 0, 0, Ui.dpi(a, 5)) })
                    setOnClickListener { PenStore.setDash(a, k); change(get()) }
                }, LinearLayout.LayoutParams(0, -2, 1f).apply { val q = Ui.dpi(a, 2); setMargins(q, Ui.dpi(a, 6), q, q) })
            }, LinearLayout.LayoutParams(w304, -2))

            // 굵기: 보기 + 끌기
            val minW = if (hl) 8f else 0.8f
            val maxW = if (hl) 80f else 24f
            val tp = a.getSharedPreferences("tools", Context.MODE_PRIVATE); val lk = if (hl) "lineHl" else "line"; val line = tp.getBoolean(lk, false)
            val hd = head(a, "굵기", wLabel(pen.width).removePrefix("굵기 "))      // 오른쪽에 직선 설정(곧게 긋기, 각도 맞춤)
            (hd.getChildAt(0).layoutParams as LinearLayout.LayoutParams).apply { width = -2; weight = 0f; marginEnd = Ui.dpi(a, 8) }
            hd.addView(View(a), LinearLayout.LayoutParams(0, 1, 1f))
            fun sw(t: String, key: String, def: Boolean) = hd.addView(Ui.chip(a, t, tp.getBoolean(key, def)) { tp.edit().putBoolean(key, !tp.getBoolean(key, def)).apply(); change(get()) }, Ui.lp().apply { marginStart = Ui.dpi(a, 6) })
            if (line) sw("각도 맞춤", "snap", true)
            sw("곧게 긋기", lk, false)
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
            box.addView(palette(a, hl, pen.color, { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }) { c -> PenStore.used(a, hl, c); change(get().copy(color = c)) }, LinearLayout.LayoutParams(w304, -2).apply { topMargin = Ui.dpi(a, 6) })
        }
        build()
        pw = Ui.popup(anchor, box)
    }
}
