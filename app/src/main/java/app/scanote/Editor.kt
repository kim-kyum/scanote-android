package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.graphics.Color
import android.graphics.RectF
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * 재구성 결과 고치기: 글자는 한 글자·낱말·줄 단위로, 도형·그림은 하나씩(또는 묶음째) 골라
 * 글 고치기·지우기·색·글꼴·크기·옮기기를 한다.
 *
 * 고친 내용은 쪽 폴더의 edits.json에 작업 목록으로 쌓이고, 파이썬(edit.apply_edits)이 원본 요소에 처음부터 다시 적용해
 * result.svg·page.pdf·elements.json을 새로 만든다(되돌리기 = 목록에서 마지막 작업 빼기).
 */
class Editor(private val a: Activity, private val pageView: PageView, private val bar: LinearLayout,
             private val onBusy: (String?) -> Unit) {
    enum class Unit_ { CHAR, WORD, LINE, BLOCK }

    private var doc: Doc? = null
    private var page: Page? = null
    private var items: List<JSONObject> = emptyList()
    private var blocks: List<JSONObject> = emptyList()
    private var lastTap = floatArrayOf(0f, 0f)
    private val edits = mutableListOf<JSONObject>()
    private val redo = mutableListOf<JSONObject>()
    private var busy = false

    // 고른 것
    private var sel: JSONObject? = null
    private var ra = 0
    private var rb = 0
    var unit = Unit_.BLOCK   // 처음에는 글상자째 고른다(낱말·줄·글자로 좁힐 수 있다)
    var groupMode = true     // 그림은 채우기·테두리·이름표까지 통째로 고른다(조각만 고를 수도 있다)
    private var objs: List<JSONObject> = emptyList()
    private var placing = false                  // 다음에 누르는 곳에 글을 넣는다

    private fun editsFile() = page?.let { p -> doc?.let { File(p.dir(it), "edits.json") } }
    private fun indexFile() = page?.let { p -> doc?.let { File(p.dir(it), "elements.json") } }

    val active get() = page != null && items.isNotEmpty()

    init { pageView.maskProvider = { selectionMask() } }

    /** 보이는 쪽이 바뀔 때 */
    fun setPage(d: Doc, p: Page?) {
        if (pe != null) finishPara(true)   // 고치던 문단은 저장하고 넘어간다
        doc = d
        page = if (p != null && p.done) p else null
        edits.clear(); redo.clear()
        editsFile()?.takeIf { it.exists() }?.let { f ->
            try {
                val arr = JSONArray(f.readText())
                for (i in 0 until arr.length()) edits.add(arr.getJSONObject(i))
            } catch (_: Exception) {
            }
        }
        loadIndex()
        clear()
    }

    private fun loadIndex() {
        try {
            val o = JSONObject(indexFile()!!.readText())
            val arr = o.getJSONArray("items")
            items = List(arr.length()) { arr.getJSONObject(it) }
            val bl = o.optJSONArray("blocks") ?: JSONArray()
            blocks = List(bl.length()) { bl.getJSONObject(it) }
            val pa = o.optJSONArray("paras")
            paras = if (pa == null) emptyList() else List(pa.length()) { pa.getJSONObject(it) }
            hasParas = pa != null
            fun list(k: String) = o.optJSONArray(k)?.let { l -> List(l.length()) { l.getJSONObject(it) } }
            hasLines = o.has("lines") || o.has("lines_error")
            lines = list("lines") ?: emptyList()
            cells = list("cells") ?: emptyList()
            objs = list("objs") ?: emptyList()
            fonts = o.optJSONObject("fonts") ?: JSONObject()
            loadIdmap(o.optJSONObject("idmap"))
        } catch (_: Exception) {
            items = emptyList(); blocks = emptyList(); paras = emptyList(); hasParas = false
            lines = emptyList(); cells = emptyList(); objs = emptyList(); hasLines = false
            idm = null
        }
    }

    // ───────────── 요소 지도(엔진의 idmap.bin): 픽셀마다 맨 위에 그려진 요소 ─────────────
    // 누른 곳에 실제로 그려진 요소를 고르고(큰 상자가 그 안의 작은 요소를 가리지 않게),
    // 끌 때는 고른 요소의 픽셀만 떠서 옮긴다(파란 상자 안의 다른 요소는 제자리에).
    private var idm: ShortArray? = null
    private var idW = 0
    private var idH = 0
    private var idS = 1f
    private var idIds: List<String> = emptyList()
    private val idIndex = HashMap<String, Int>()

    private fun loadIdmap(info: JSONObject?) {
        idm = null; idIds = emptyList(); idIndex.clear()
        if (info == null) return
        val f = File(indexFile()!!.parentFile, "idmap.bin")
        if (!f.exists()) return
        try {
            val w = info.getInt("w"); val h = info.getInt("h")
            val raw = java.util.zip.InflaterInputStream(f.inputStream()).use { it.readBytes() }
            if (raw.size < w * h * 2) return
            val bb = java.nio.ByteBuffer.wrap(raw).order(java.nio.ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            val arr = ShortArray(w * h); bb.get(arr)
            val ids = info.getJSONArray("ids")
            idIds = List(ids.length()) { ids.getString(it) }
            for ((k, s) in idIds.withIndex()) idIndex[s] = k + 1
            idW = w; idH = h; idS = info.optDouble("s", 1.0).toFloat(); idm = arr
        } catch (_: Throwable) {
            idm = null
        }
    }

    /** (x, y) 둘레 r(쪽 좌표) 안에서 실제로 그려진 요소 중 가장 가까운 것(같은 거리면 작은 것) */
    private fun pixelHit(x: Float, y: Float): JSONObject? {
        val m = idm ?: return null
        val r = (Ui.dp(a, 10f) / pageView.viewScale()).coerceIn(3f, 40f)
        val cx = x * idS; val cy = y * idS; val rr = r * idS
        val x0 = (cx - rr).toInt().coerceAtLeast(0); val x1 = (cx + rr).toInt().coerceAtMost(idW - 1)
        val y0 = (cy - rr).toInt().coerceAtLeast(0); val y1 = (cy + rr).toInt().coerceAtMost(idH - 1)
        var best = -1; var bestD = Float.MAX_VALUE; var bestA = Float.MAX_VALUE
        for (yy in y0..y1) for (xx in x0..x1) {
            val v = m[yy * idW + xx].toInt() and 0xFFFF
            if (v == 0) continue
            val d = (xx + 0.5f - cx) * (xx + 0.5f - cx) + (yy + 0.5f - cy) * (yy + 0.5f - cy)
            if (d > rr * rr) continue
            val it = item(idIds[v - 1]) ?: continue
            val b = arr4(it, "bbox") ?: continue
            val area = (b[2] - b[0]) * (b[3] - b[1])
            if (d < bestD - 0.5f || (d < bestD + 0.5f && area < bestA)) { best = v; bestD = d; bestA = area }
        }
        return if (best > 0) item(idIds[best - 1]) else null
    }

    /** 끌기용: 고른 것의 픽셀만 칠한 ALPHA_8 그림과 그 자리(쪽 좌표). 지도가 없으면 null(상자째 옮겨 그린다) */
    fun selectionMask(): Pair<android.graphics.Bitmap, RectF>? {
        val m = idm ?: return null
        val s = sel ?: return null
        val want = HashSet<Int>()
        val mem = if (s.has("members")) members(s) else listOf(s)
        for (e in mem) {
            (idIndex[e.getString("id")] ?: idIndex[e.optString("parent")])?.let { want += it }
            if (e.optBoolean("group")) for (it in items) if (it.optString("parent") == e.getString("id")) idIndex[it.getString("id")]?.let { k -> want += k }
        }
        if (want.isEmpty()) return null
        var xr: FloatArray? = null   // 글자 범위만 고른 때: 그 글자들의 가로 범위
        if (isText() && !wholeLine()) {
            val ch = s.getJSONArray("chars")
            xr = floatArrayOf(ch.getJSONArray(ra).optDouble(0).toFloat() - 1f, ch.getJSONArray(rb - 1).optDouble(1).toFloat() + 1f)
        }
        var bx0 = idW; var by0 = idH; var bx1 = -1; var by1 = -1
        val xa = xr?.let { (it[0] * idS).toInt() } ?: 0
        val xb = xr?.let { (it[1] * idS).toInt() + 1 } ?: idW
        for (yy in 0 until idH) {
            val row = yy * idW
            for (xx in xa.coerceAtLeast(0) until xb.coerceAtMost(idW)) {
                val v = m[row + xx].toInt() and 0xFFFF
                if (v != 0 && v in want) {
                    if (xx < bx0) bx0 = xx; if (xx > bx1) bx1 = xx
                    if (yy < by0) by0 = yy; if (yy > by1) by1 = yy
                }
            }
        }
        if (bx1 < 0) return null
        bx0 = (bx0 - 1).coerceAtLeast(0); by0 = (by0 - 1).coerceAtLeast(0)
        bx1 = (bx1 + 1).coerceAtMost(idW - 1); by1 = (by1 + 1).coerceAtMost(idH - 1)
        val w = bx1 - bx0 + 1; val h = by1 - by0 + 1
        val bmp = android.graphics.Bitmap.createBitmap(w, h, android.graphics.Bitmap.Config.ALPHA_8)
        val stride = bmp.rowBytes
        val px = ByteArray(stride * h)
        for (yy in by0..by1) for (xx in bx0..bx1) {
            if (xx < xa || xx >= xb) continue
            val v = m[yy * idW + xx].toInt() and 0xFFFF
            if (v == 0 || v !in want) continue
            // 한 칸 둘레까지(글자 가장자리의 흐린 픽셀도 함께 옮기도록)
            for (dy in -1..1) for (dx in -1..1) {
                val qx = xx + dx - bx0; val qy = yy + dy - by0
                if (qx !in 0 until w || qy !in 0 until h) continue
                // 둘레가 다른 요소(글자 등)의 자리면 건드리지 않는다: 글자 뒤의 작은 조각을 끌 때 글자까지 떠서 옮겨졌다(1051)
                val o = m[(yy + dy) * idW + xx + dx].toInt() and 0xFFFF
                if (o == 0 || o in want) px[qy * stride + qx] = 0xFF.toByte()
            }
        }
        bmp.copyPixelsFromBuffer(java.nio.ByteBuffer.wrap(px))
        return bmp to RectF(bx0 / idS, by0 / idS, (bx1 + 1) / idS, (by1 + 1) / idS)
    }

    // ───────────── 글 고치기(워드처럼) ─────────────
    // 글자를 톡 누르면 그 줄 자리에 같은 글꼴·크기의 글 칸이 열리고, 누른 글자 옆에 커서가 놓인다(op=line).
    // 표에서는 칸 하나가 글 칸이 된다. 빈 칸에도 칠 수 있다(op=cell). '문단째'를 누르면 문단 전체를 연다(op=para).
    // 다른 줄·칸을 누르면 지금 것을 저장하고 그리로 옮겨 간다. 옮기기·글꼴·색은 길게 누르거나 '고르기'로.
    private var lines: List<JSONObject> = emptyList()
    private var cells: List<JSONObject> = emptyList()
    private var fonts = JSONObject()
    private var hasLines = false
    private var peMode = "para"             // para, line, cell
    private var peTarget = JSONObject()     // 고치는 줄이나 칸
    private var afterCommit: (() -> Unit)? = null

    private fun lineOf(id: String) = lines.firstOrNull { l ->
        val ids = l.optJSONArray("ids") ?: return@firstOrNull false
        (0 until ids.length()).any { ids.getString(it) == id }
    }

    private fun cellAt(x: Float, y: Float) = cells.filter { c ->
        val b = arr4(c, "box") ?: return@filter false
        x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]
    }.minByOrNull { arr4(it, "box")!!.let { b -> (b[2] - b[0]) * (b[3] - b[1]) } }

    /** 줄·칸의 글에서 조각 t의 (쪽 좌표) x에 놓일 커서 자리 */
    private fun cursorIn(o: JSONObject, t: JSONObject, x: Float): Int {
        val ch = t.optJSONArray("chars") ?: return 0
        var k = charAt(t, x)
        ch.optJSONArray(k)?.let { if (x > (it.optDouble(0) + it.optDouble(1)) / 2) k++ }
        val rs = o.optJSONArray("runs") ?: return k
        for (i in 0 until rs.length()) {
            val r = rs.getJSONArray(i)
            if (r.getString(2) != t.optString("id")) continue
            val n = r.getInt(1) - r.getInt(0)
            if (k <= n) return r.getInt(0) + k
            k -= n
        }
        return o.optString("text").length
    }

    /** 톡: 글자나 표의 칸이면 그 자리에 커서를 놓고 고치기 시작, 다른 것이면 고르기 */
    fun touch(x: Float, y: Float) {
        if (!active) return
        if (placing) { placing = false; askInsert(x, y); return }
        if (!hasLines) { if (textAt(x, y) != null) refreshThen { if (hasLines) touch(x, y) } else tap(x, y); return }
        lastTap = floatArrayOf(x, y)
        val ph = pixelHit(x, y)
        val c = cellAt(x, y)
        if (c != null && !c.optBoolean("math")) {
            // 칸 안의 그림·수식을 눌렀으면 그것을 고른다. 표의 줄이나 칸을 칠한 색은 칸을 누른 것으로 본다
            val b = arr4(c, "box")!!
            val other = ph != null && ph.optString("kind") != "text" && ph.optString("kind") != "unread" &&
                ph.optString("id") != c.optString("table") && ph.optString("parent") != c.optString("table") &&
                arr4(ph, "bbox")!!.let { (it[2] - it[0]) * (it[3] - it[1]) < 0.6f * (b[2] - b[0]) * (b[3] - b[1]) }
            if (!other) {
                val t = textAt(x, y)?.takeIf { t -> c.optJSONArray("ids")?.let { a -> (0 until a.length()).any { a.getString(it) == t.optString("id") } } == true }
                val at = if (t != null) cursorIn(c, t, x) else c.optString("text").length
                switchTo("cell", c, at)
                return
            }
        }
        val t = if (ph != null && ph.optString("kind") != "text") null else textAt(x, y) ?: ph
        val l = t?.let { lineOf(it.optString("id")) }
        if (t != null && l != null) { switchTo("line", l, cursorIn(l, t, x)); return }
        if (pe != null) { finishPara(true); return }   // 빈 곳을 누르면 저장하고 닫는다
        tap(x, y)
    }

    /** 길게 누르기: 고치지 않고 고른다(옮기기·글꼴·색·지우기) */
    fun hold(x: Float, y: Float) {
        if (pe != null) thenDo { tap(x, y) } else tap(x, y)
    }

    /** 고치던 글을 저장하고, 쪽이 새로 그려진 다음 f를 한다 */
    private fun thenDo(f: () -> Unit) {
        val n = seq
        finishPara(true)
        if (seq != n) afterCommit = f else f()
    }

    private fun switchTo(mode: String, o: JSONObject, at: Int) {
        val op = pendingOp()
        val dirty = previewApplied
        openBox(mode, o, o.optString("text"), at, at)
        if (op != null || dirty) commit(op)
    }

    private fun nextCell() {
        val b = arr4(peTarget, "box") ?: return
        val same = cells.filter { it.optString("table") == peTarget.optString("table") && !it.optBoolean("math") }
            .sortedWith(compareBy({ Math.round(arr4(it, "box")!![1] / maxOf(6f, 0.3f * (b[3] - b[1]))) }, { arr4(it, "box")!![0] }))
        val i = same.indexOfFirst { it.optInt("k") == peTarget.optInt("k") }
        val c = same.getOrNull(i + 1) ?: run { finishPara(true); return }
        switchTo("cell", c, c.optString("text").length)
        arr4(c, "box")?.let { pageView.reveal(RectF(it[0], it[1], it[2], it[3])) }
    }

    /** 지금 글 칸의 내용을 저장할 작업(바뀐 것이 없으면 null) */
    private fun pendingOp(): JSONObject? {
        val txt = (pe ?: return null).text.toString().replace("\r", "")
        return if (txt == peOrig) null else opFor(txt)
    }

    private fun opFor(txt: String): JSONObject = when (peMode) {
        "line" -> JSONObject().put("op", "line").put("ids", peTarget.getJSONArray("ids")).put("text", txt).put("right", peTarget.optDouble("right"))
        "cell" -> JSONObject().put("op", "cell").put("table", peTarget.optString("table")).put("cell", peTarget.optInt("k")).put("text", txt)
        else -> JSONObject().put("op", "para").put("ids", paraIds(peParas)).put("text", txt)
    }

    /** 굵은 낱말·색 글씨를 글 칸 안에서도 그대로 보이게 하는 글자 모양 */
    private class RunSpan(val tf: android.graphics.Typeface, val ratio: Float, val col: Int) : android.text.style.MetricAffectingSpan() {
        override fun updateMeasureState(p: android.text.TextPaint) { p.typeface = tf; p.textSize = p.textSize * ratio }
        override fun updateDrawState(p: android.text.TextPaint) { updateMeasureState(p); p.color = col }
    }

    private fun colorOf(o: JSONObject?) = try { Color.parseColor(o!!.optString("color", "#000000")) } catch (_: Exception) { Color.BLACK }

    private fun styled(text: String, runs: JSONArray?, base: Double): CharSequence {
        val s = android.text.SpannableStringBuilder(text)
        if (runs == null || runs.length() < 2) return s
        for (i in 0 until runs.length()) {
            val r = runs.getJSONArray(i)
            val t = item(r.getString(2)) ?: continue
            val a0 = r.getInt(0).coerceIn(0, s.length); val b0 = r.getInt(1).coerceIn(a0, s.length)
            if (b0 > a0) s.setSpan(RunSpan(faceFor(fonts.optJSONObject(t.optString("font")) ?: t), (t.optDouble("size", base) / base).toFloat(), colorOf(t)),
                a0, b0, if (a0 == 0) android.text.Spanned.SPAN_INCLUSIVE_INCLUSIVE else android.text.Spanned.SPAN_EXCLUSIVE_INCLUSIVE)
        }
        return s
    }

    /** 줄 하나나 표의 칸 하나에 글 칸을 연다. 이미 열려 있으면 자판은 그대로 두고 옮겨 간다 */
    private fun openBox(mode: String, o: JSONObject, text: String, selA: Int, selB: Int) {
        val host = pageView.parent as? android.widget.FrameLayout ?: return
        val old = pe
        pageView.removeCallbacks(previewRun)
        previewApplied = false; previewDirty = false
        pe = null
        clear()
        peMode = mode; peTarget = o; peOrig = text; peParas = emptyList()
        val first = item(if (mode == "cell") o.optString("look") else o.optString("id"))
        val size = o.optDouble("size")
        val b = if (mode == "cell") arr4(o, "box")!! else floatArrayOf(o.optDouble("x").toFloat(), o.optDouble("top").toFloat(), o.optDouble("x1").toFloat(), o.optDouble("bottom").toFloat())
        val paper = pageView.paperAt(RectF(b[0], b[1], b[2], b[3]))
        val e = EditText(a).apply {
            background = Ui.FoldBox(paper, 0f, 0, 0xFF3B82F6.toInt(), Ui.dp(a, 1.4f))
            setTextColor(colorOf(if (mode == "cell") o else first))
            includeFontPadding = false
            if (android.os.Build.VERSION.SDK_INT >= 28) isFallbackLineSpacing = false
            setPadding(0, 0, 0, 0)
            minWidth = 0; minimumWidth = 0
            typeface = faceFor(fonts.optJSONObject((if (mode == "cell") o else first)?.optString("font") ?: "") ?: first ?: o)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            setHorizontallyScrolling(mode == "line")
            gravity = if (mode == "line") Gravity.TOP or Gravity.START else
                (if (o.optString("valign") == "top") Gravity.TOP else Gravity.CENTER_VERTICAL) or when (o.optString("align")) {
                    "left" -> Gravity.START; "right" -> Gravity.END; else -> Gravity.CENTER_HORIZONTAL }
            setText(styled(text, o.optJSONArray("runs"), size))
            contentDescription = if (mode == "cell") "표의 칸" else "글 줄"
            setOnKeyListener { _, code, ev ->   // 자판을 붙여 쓸 때: 탭 = 다음 칸
                if (code == android.view.KeyEvent.KEYCODE_TAB && mode == "cell") { if (ev.action == android.view.KeyEvent.ACTION_DOWN) nextCell(); true } else false
            }
            addTextChangedListener(object : android.text.TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, af: Int) {}
                override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) {}
                override fun afterTextChanged(s: android.text.Editable) { schedulePreview() }
            })
        }
        pe = e
        host.addView(e, android.widget.FrameLayout.LayoutParams(android.widget.FrameLayout.LayoutParams.WRAP_CONTENT, android.widget.FrameLayout.LayoutParams.WRAP_CONTENT))
        layoutPara()
        pageView.onViewChanged = { layoutPara() }
        val n = e.text.length
        e.setSelection(selA.coerceIn(0, n), selB.coerceIn(0, n))
        e.requestFocus()
        if (old != null) host.removeView(old)
        e.post {
            (a.getSystemService(android.content.Context.INPUT_METHOD_SERVICE) as android.view.inputmethod.InputMethodManager)
                .showSoftInput(e, android.view.inputmethod.InputMethodManager.SHOW_IMPLICIT)
        }
        buildBar()
    }

    private fun layoutBox(e: EditText) {
        val o = peTarget
        val k = pageView.viewScale()
        val size = o.optDouble("size").toFloat() * k
        e.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, size)
        val lp = e.layoutParams as android.widget.FrameLayout.LayoutParams
        if (peMode == "cell") {
            val b = arr4(o, "box")!!
            val v = pageView.pageToView(RectF(b[0] + 1, b[1] + 1, b[2] - 1, b[3] - 1))
            val fm = e.paint.fontMetrics
            e.setLineSpacing(maxOf(0f, o.optDouble("pitch", 1.35).toFloat() * size - (fm.descent - fm.ascent)), 1f)
            val pad = (minOf(maxOf(3f, 0.3f * size / k), 0.12f * (b[2] - b[0])) * k).toInt()
            val left = if (o.optString("align") == "left") maxOf(pad, (o.optDouble("left") * k).toInt()).coerceAtMost((0.3f * v.width()).toInt()) else pad
            e.setPadding(left, 0, pad, 0)
            lp.width = v.width().toInt().coerceAtLeast(Ui.dpi(a, 24))
            lp.leftMargin = v.left.toInt(); lp.topMargin = v.top.toInt()
            e.minHeight = v.height().toInt()
        } else {
            val v = pageView.pageToView(RectF(o.optDouble("x").toFloat(), o.optDouble("top").toFloat(), o.optDouble("x1").toFloat(), o.optDouble("bottom").toFloat()))
            // 쪽에 그려진 너비와 똑같아지게 글자 사이를 조금 맞춘다(띄어쓰기가 넓은 줄)
            if (peOrig.length > 1) {
                e.letterSpacing = 0f
                val w = android.text.Layout.getDesiredWidth(styled(peOrig, o.optJSONArray("runs"), o.optDouble("size")), e.paint)
                e.letterSpacing = ((v.width() - w) / (peOrig.length * size)).coerceIn(-0.06f, 0.12f)
            }
            var asc = -e.paint.fontMetrics.ascent
            for (sp in e.text.getSpans(0, e.text.length, RunSpan::class.java)) {
                val p = android.text.TextPaint(e.paint); sp.updateMeasureState(p)
                asc = maxOf(asc, -p.fontMetrics.ascent)
            }
            val y = pageView.pageToView(RectF(0f, 0f, 0f, o.optDouble("baseline").toFloat())).bottom
            e.minWidth = v.width().toInt() + Ui.dpi(a, 3)
            lp.leftMargin = v.left.toInt()
            lp.topMargin = (y - asc).toInt()
        }
        e.layoutParams = lp
    }

    /** 앞의 고치기가 저장돼 쪽이 새로 만들어졌다: 지금 고치는 줄·칸의 새 자리를 찾는다 */
    private fun relocate() {
        if (pe == null || peMode == "para") return
        val o = if (peMode == "cell") cells.firstOrNull { it.optString("table") == peTarget.optString("table") && it.optInt("k") == peTarget.optInt("k") }
            else peTarget.optJSONArray("ids")?.optString(0)?.let { lineOf(it) }
        if (o != null && o.optString("text") == peOrig) { peTarget = o; layoutPara() }
        else if (pe?.text.toString() == peOrig) closePara()
    }

    private var paras: List<JSONObject> = emptyList()
    private var hasParas = false
    private var pe: EditText? = null
    private var peParas: List<JSONObject> = emptyList()
    private var peOrig = ""
    private val faceCache = HashMap<String, android.graphics.Typeface>()
    val editingText get() = pe != null

    private fun paraOfLine(id: String) = paras.firstOrNull { p ->
        val ids = p.optJSONArray("ids") ?: return@firstOrNull false
        (0 until ids.length()).any { ids.getString(it) == id }
    }

    /** 문단 글 안에서 줄 id의 k번째 글자가 몇 번째 글자인지(줄은 띄어쓰기 하나로 이어진다) */
    private fun offsetIn(p: JSONObject, lineId: String, k: Int): Int {
        val ids = p.optJSONArray("ids") ?: return 0
        var off = 0
        for (i in 0 until ids.length()) {
            val id = ids.getString(i)
            if (id == lineId) return (off + k).coerceAtMost(p.optString("text").length)
            off += (item(id)?.optString("text")?.length ?: 0) + 1
        }
        return 0
    }

    /** 쪽 좌표 (x, y)를 두 번 톡: 글자 줄이면 그 문단을 그 자리 커서로 연다 */
    fun editAt(x: Float, y: Float) {
        if (!active) return
        if (pe != null) return   // 첫 번째 톡에 이미 커서가 놓였다
        val t = textAt(x, y) ?: run {
            if (pixelHit(x, y) == null && cellAt(x, y) == null) askInsert(x, y) else tap(x, y)   // 빈 곳을 두 번 톡: 글 넣기
            return
        }
        withParas {
            val p = paraOfLine(t.getString("id")) ?: run { ra = 0; rb = t.optString("text").length; select(t); editText(); return@withParas }
            val c = offsetIn(p, t.getString("id"), charAt(t, x))
            openParas(listOf(p), c, c)
        }
    }

    /** 고른 것(글자 범위·줄·글상자)을 문단 고치기로 연다. 문단 정보가 없으면 예전 대화 상자로. */
    private fun editParaForSel() {
        val s = sel ?: return
        withParas {
            when {
                s.optString("kind") == "block" || s.optString("kind") == "frame" -> {
                    val bid = if (s.optString("kind") == "block") s.getString("id")
                        else blocks.firstOrNull { it.optString("frame") == s.getString("id") }?.optString("id")
                    val ps = paras.filter { it.optString("block") == bid }
                    if (ps.isEmpty()) editBlockText() else openParas(ps, 0, 0)
                }
                isText() -> {
                    val id = s.getString("id")
                    val p = paraOfLine(id) ?: run { editText(); return@withParas }
                    openParas(listOf(p), offsetIn(p, id, ra), offsetIn(p, id, rb))
                }
            }
        }
    }

    private fun refreshThen(f: () -> Unit) {
        val d = doc ?: return
        val p = page ?: return
        if (busy) return
        val list = JSONArray().apply { edits.forEach { put(it) } }
        busy = true
        onBusy("문단 정보를 만드는 중…")
        Engine.background({ Pipeline.applyEdits(a, p.dir(d), list) }) { r ->
            busy = false
            onBusy(null)
            if (page !== p) return@background
            loadIndex()
            pageView.reload()
            if (hasParas) f() else Ui.toast(a, "문단 정보를 만들지 못했어요: " + r.optString("error"))
        }
    }

    /** 이 쪽의 elements.json에 문단 정보가 없으면(이 기능 전에 만든 쪽) 한 번 다시 만들고 나서 한다 */
    private fun withParas(f: () -> Unit) {
        if (hasParas) { f(); return }
        refreshThen(f)
    }

    private fun openParas(ps: List<JSONObject>, selA: Int, selB: Int) {
        val host = pageView.parent as? android.widget.FrameLayout ?: return
        closePara()
        clear()
        peMode = "para"
        peParas = ps
        peOrig = ps.joinToString("\n") { it.optString("text") }
        val p0 = ps[0]
        val runs = JSONArray()   // 문단 여럿이면 글자 자리를 이어서
        var off = 0
        for (p in ps) {
            p.optJSONArray("runs")?.let { r -> for (i in 0 until r.length()) r.getJSONArray(i).let { q -> runs.put(JSONArray().put(q.getInt(0) + off).put(q.getInt(1) + off).put(q.getString(2))) } }
            off += p.optString("text").length + 1
        }
        val e = EditText(a).apply {
            setText(styled(peOrig, runs, p0.optDouble("size")))
            background = Ui.FoldBox(Color.WHITE, 0f, 0, 0x991A1A1A.toInt(), Ui.dp(a, 1.4f))
            setTextColor(try { Color.parseColor(p0.optString("color", "#000000")) } catch (_: Exception) { Color.BLACK })
            includeFontPadding = false
            setPadding(0, 0, 0, 0)
            gravity = Gravity.TOP or Gravity.START
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            setHorizontallyScrolling(false)
            typeface = faceFor(p0)
            addTextChangedListener(object : android.text.TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, af: Int) {}
                override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) {}
                override fun afterTextChanged(s: android.text.Editable) { applyIndent(s); schedulePreview() }
            })
        }
        pe = e
        host.addView(e, android.widget.FrameLayout.LayoutParams(10, android.widget.FrameLayout.LayoutParams.WRAP_CONTENT))
        layoutPara()
        pageView.onViewChanged = { layoutPara() }
        applyIndent(e.text)
        val n = e.text.length
        e.setSelection(selA.coerceIn(0, n), selB.coerceIn(0, n))
        e.requestFocus()
        e.post {
            (a.getSystemService(android.content.Context.INPUT_METHOD_SERVICE) as android.view.inputmethod.InputMethodManager)
                .showSoftInput(e, android.view.inputmethod.InputMethodManager.SHOW_IMPLICIT)
        }
        buildBar()
    }

    /** 첫 줄 들여쓰기·내어쓰기: 모든 문단의 첫 줄은 x_first, 나머지 줄은 x_rest에서 시작 */
    private fun applyIndent(s: android.text.Editable) {
        val p0 = peParas.firstOrNull() ?: return
        for (sp in s.getSpans(0, s.length, android.text.style.LeadingMarginSpan.Standard::class.java)) s.removeSpan(sp)
        val k = pageView.viewScale()
        val xf = p0.optDouble("x_first").toFloat(); val xr = p0.optDouble("x_rest").toFloat()
        val x0 = minOf(xf, xr)
        s.setSpan(android.text.style.LeadingMarginSpan.Standard(((xf - x0) * k).toInt(), ((xr - x0) * k).toInt()),
            0, s.length, android.text.Spanned.SPAN_INCLUSIVE_INCLUSIVE)
    }

    private fun faceFor(p: JSONObject): android.graphics.Typeface {
        val path = p.optString("font_path", "")
        val w = p.optInt("weight", 400); val ital = p.optBoolean("italic")
        val key = "$path|$w|$ital"
        faceCache[key]?.let { return it }
        val tf = try {
            val f = File(path)
            if (path.isEmpty() || !f.exists()) throw IllegalStateException()
            if (android.os.Build.VERSION.SDK_INT >= 26) {
                val b = android.graphics.Typeface.Builder(f).setTtcIndex(p.optInt("font_index", 0)).setWeight(w).setItalic(ital)
                if ((p.optJSONArray("font_var")?.length() ?: 0) > 0) b.setFontVariationSettings("'wght' $w")
                b.build()
            } else android.graphics.Typeface.createFromFile(f)
        } catch (_: Exception) {
            val fam = p.optString("family").lowercase()
            val base = if ("serif" in fam && "sans" !in fam || "명조" in fam || "바탕" in fam) android.graphics.Typeface.SERIF
                else android.graphics.Typeface.SANS_SERIF
            android.graphics.Typeface.create(base, if (w >= 600) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        }
        faceCache[key] = tf
        return tf
    }

    /** 글 칸을 문단 자리에 맞춘다(확대·이동 때마다) */
    private fun layoutPara() {
        val e = pe ?: return
        e.post { placeBar() }
        if (peMode != "para") { layoutBox(e); return }
        val p0 = peParas.firstOrNull() ?: return
        val k = pageView.viewScale()
        val xf = p0.optDouble("x_first").toFloat(); val xr = p0.optDouble("x_rest").toFloat()
        val x0 = minOf(xf, xr)
        val right = p0.optDouble("right").toFloat()
        val size = p0.optDouble("size").toFloat()
        e.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, size * k)
        val fm = e.paint.fontMetrics
        val pitch = p0.optDouble("pitch").toFloat() * k
        e.setLineSpacing(maxOf(0f, pitch - (fm.descent - fm.ascent)), 1f)
        // 아래 끝: 고칠 문단들 가운데 가장 아래(옛 글이 비치지 않게 적어도 그만큼은 덮는다)
        var bottom = 0f
        for (p in peParas) p.optJSONArray("bbox")?.let { bottom = maxOf(bottom, it.optDouble(3).toFloat()) }
        val tl = pageView.pageToView(RectF(x0, p0.optDouble("baseline").toFloat(), right + size * 0.4f, bottom))
        val lp = e.layoutParams as android.widget.FrameLayout.LayoutParams
        lp.width = tl.width().toInt().coerceAtLeast(Ui.dpi(a, 40))
        lp.leftMargin = tl.left.toInt()
        lp.topMargin = (tl.top + fm.ascent).toInt()
        e.minHeight = (tl.bottom - lp.topMargin).toInt()
        e.layoutParams = lp
        applyIndent(e.text)
    }

    // ── 치는 대로 바로 보기: 치다가 0.7초 멈추면 지금 글을 뒤에서 적용해 쪽을 다시 그린다(줄이 늘면 아래 내용이 밀리는 것까지).
    //    되돌리기 목록에는 넣지 않는다 — '완료'를 누르면 한 작업으로 들어가고, '취소'면 원래대로 다시 그린다.
    private var previewing = false
    private var previewDirty = false
    private var previewApplied = false
    private val previewRun = Runnable { runPreview() }

    private fun schedulePreview() {
        pageView.removeCallbacks(previewRun)
        pageView.postDelayed(previewRun, 700)
    }

    private fun paraIds(ps: List<JSONObject>) = JSONArray().also { ids ->
        for (p in ps) p.optJSONArray("ids")?.let { for (i in 0 until it.length()) ids.put(it.getString(i)) }
    }

    private fun runPreview() {
        val e = pe ?: return
        val d = doc ?: return
        val p = page ?: return
        if (busy) { schedulePreview(); return }
        if (previewing) { previewDirty = true; return }
        val txt = e.text.toString().replace("\r", "")
        if (txt == peOrig && !previewApplied) return
        val list = JSONArray().apply {
            edits.forEach { put(it) }
            if (txt != peOrig) put(opFor(txt))
        }
        previewing = true
        previewApplied = txt != peOrig
        val my = seq
        Engine.background({ Pipeline.applyEdits(a, p.dir(d), list) }) { _ ->
            previewing = false
            if (page !== p || my != seq) return@background   // 그 사이 확정된 작업이 있으면 그쪽 그림이 맞다
            if (pe != null) pageView.reload()
            if (previewDirty && pe != null) { previewDirty = false; schedulePreview() }
        }
    }

    /** 화면 아래쪽 줄을 고치면 자판이 화면째 밀어 올려 맨 위의 막대(완료·취소)가 안 보인다 → 그럴 때만 막대를 고치는 줄 바로 위로 */
    private fun placeBar() {
        val host = pageView.parent as? View ?: return
        var v: View = bar
        while (v.parent !== host) v = v.parent as? View ?: return
        val e = pe
        v.translationY = if (e == null || e.top < 0.5f * host.height) 0f else maxOf(0f, (e.top - v.height - Ui.dp(a, 10f)) - v.top)
    }

    private fun closePara() {
        pageView.removeCallbacks(previewRun)
        val e = pe ?: return
        (a.getSystemService(android.content.Context.INPUT_METHOD_SERVICE) as android.view.inputmethod.InputMethodManager)
            .hideSoftInputFromWindow(e.windowToken, 0)
        (e.parent as? android.view.ViewGroup)?.removeView(e)
        pe = null
        placeBar()
        pageView.onViewChanged = null
    }

    /** 문단 고치기 끝: apply면 바뀐 글을 엔진에 보낸다 */
    fun finishPara(apply: Boolean) {
        val e = pe ?: return
        val txt = e.text.toString().replace("\r", "")
        val op = if (apply && txt != peOrig) opFor(txt) else null
        val shown = previewApplied
        previewApplied = false; previewDirty = false
        closePara()
        buildBar()
        if (op == null) {
            if (shown) commit(null)   // 미리 보여 준 것을 걷어 내고 원래대로
            return
        }
        commit(op)
    }

    private fun item(id: String) = items.firstOrNull { it.optString("id") == id }
    private fun block(id: String) = blocks.firstOrNull { it.optString("id") == id }

    /** 글상자(줄 묶음) 고르기: kind=block, members=그 줄들 */
    private fun blockSel(b: JSONObject): JSONObject = JSONObject().put("kind", "block").put("id", b.getString("id"))
        .put("members", b.getJSONArray("members")).put("bbox", b.getJSONArray("bbox")).put("frame", b.optString("frame", ""))

    /** 테두리 상자째 고르기: 상자 + 그 안의 글상자들 */
    private fun frameSel(frameId: String): JSONObject? {
        val f = item(frameId) ?: return null
        val mem = JSONArray().put(frameId)
        val fb = arr4(f, "bbox")!!
        val r = RectF(fb[0], fb[1], fb[2], fb[3])
        for (b in blocks) if (b.optString("frame") == frameId) {
            val m = b.getJSONArray("members")
            for (k in 0 until m.length()) mem.put(m.getString(k))
            val bb = arr4(b, "bbox")!!
            r.union(bb[0], bb[1]); r.union(bb[2], bb[3])
        }
        return JSONObject().put("kind", "frame").put("id", frameId).put("members", mem)
            .put("bbox", JSONArray().put(r.left).put(r.top).put(r.right).put(r.bottom))
    }

    /** 그림째: 겹쳐 놓인 도형들과 그 안의 글자. 없으면 채우기와 테두리 짝 */
    private fun objSel(id: String): JSONObject? = objs.firstOrNull { it.optString("id") == id }?.let {
        JSONObject().put("kind", "obj").put("id", id).put("members", it.getJSONArray("members")).put("bbox", it.getJSONArray("bbox"))
    }

    private fun mateSel(s: JSONObject): JSONObject? {
        val m = s.optJSONArray("mates") ?: return null
        val r = RectF()
        for (k in 0 until m.length()) item(m.getString(k))?.let { q -> arr4(q, "bbox")!!.let { b -> r.union(RectF(b[0], b[1], b[2], b[3])) } }
        return JSONObject().put("kind", "mates").put("id", s.getString("id")).put("members", m)
            .put("bbox", JSONArray().put(r.left).put(r.top).put(r.right).put(r.bottom))
    }

    /** 누른 도형 → 실제로 고를 것 */
    private fun whole(s: JSONObject): JSONObject {
        if (s.optString("kind") == "text" || s.has("members")) return s
        if (!groupMode) return mateSel(s) ?: s
        return objSel(s.optString("obj")) ?: parentOf(s) ?: mateSel(s) ?: s
    }

    private fun members(s: JSONObject): List<JSONObject> {
        val m = s.optJSONArray("members") ?: return listOf(s)
        return (0 until m.length()).mapNotNull { item(m.getString(it)) }
    }

    private fun isGroupSel() = sel?.has("members") == true
    private fun isDrawing() = sel?.optString("kind").let { it == "obj" || it == "mates" }

    fun canUndo() = edits.isNotEmpty() && !busy
    fun canRedo() = redo.isNotEmpty() && !busy

    fun undo() {
        if (pe != null) { finishPara(false); return }   // 문단 고치는 중이면 되돌리기 = 그 고치기 취소
        if (!canUndo()) return
        redo.add(edits.removeAt(edits.size - 1))
        commit(null)
    }

    fun redo() {
        if (!canRedo()) return
        edits.add(redo.removeAt(redo.size - 1))
        commit(null)
    }

    // ───────────── 고르기 ─────────────

    fun selected() = sel != null

    fun clear() {
        sel = null
        pageView.marks = emptyList()
        pageView.marksMovable = false
        buildBar()
    }

    private fun arr4(o: JSONObject, k: String): FloatArray? = o.optJSONArray(k)?.let { b ->
        FloatArray(b.length()) { b.optDouble(it).toFloat() }
    }

    private fun charAt(it: JSONObject, x: Float): Int {
        val ch = it.optJSONArray("chars") ?: return 0
        for (k in 0 until ch.length()) if (x < ch.getJSONArray(k).optDouble(1)) return k
        return (ch.length() - 1).coerceAtLeast(0)
    }

    private fun textAt(x: Float, y: Float): JSONObject? {
        val pad = 4f
        return items.filter { it.optString("kind") == "text" }.firstOrNull {
            val b = arr4(it, "bbox") ?: return@firstOrNull false
            x >= b[0] - pad && x <= b[2] + pad && y >= it.optDouble("top").toFloat() - pad && y <= it.optDouble("bottom").toFloat() + pad
        }
    }

    private fun shapeAt(x: Float, y: Float): JSONObject? {
        val pad = 6f
        val hits = items.filter {
            val k = it.optString("kind")
            if (k == "text") return@filter false
            val b = arr4(it, "bbox") ?: return@filter false
            x >= b[0] - pad && x <= b[2] + pad && y >= b[1] - pad && y <= b[3] + pad
        }
        val pool = if (groupMode) hits.filter { it.optString("kind") != "part" }
        else hits.filter { it.optString("kind") == "part" }.ifEmpty { hits }
        return pool.minByOrNull { o -> arr4(o, "bbox")!!.let { (it[2] - it[0]) * (it[3] - it[1]) } }
    }

    fun tap(x: Float, y: Float) {
        if (!active) return
        lastTap = floatArrayOf(x, y)
        // 먼저 누른 곳 둘레에 실제로 그려진 요소(요소 지도). 아무것도 없으면 상자 범위로 찾는다
        val ph = pixelHit(x, y)
        val t = if (ph != null) ph.takeIf { it.optString("kind") == "text" } else textAt(x, y)
        val phShape = ph?.takeIf { it.optString("kind") != "text" }?.let { s ->
            if (groupMode && s.optString("kind") == "part") parentOf(s) ?: s else s
        }
        val shapeHit = { if (ph != null) phShape else shapeAt(x, y) }
        if (unit == Unit_.BLOCK) {
            // 글상자째: 글자 줄이나 읽지 못한 줄을 누르면 그 줄이 든 글상자, 테두리 상자 안의 빈 곳을 누르면 테두리째
            val hit = t ?: shapeHit()?.let { s -> if (s.optString("kind") == "part") parentOf(s) ?: s else s }
            val bid = hit?.optString("block", "") ?: ""
            if (bid.isNotEmpty()) block(bid)?.let { ra = 0; rb = 0; select(blockSel(it)); return }
            val fo = hit?.optJSONArray("frame_of")
            if (hit != null && fo != null && fo.length() > 0) frameSel(hit.getString("id"))?.let { ra = 0; rb = 0; select(it); return }
        }
        if (t != null) {
            val n = t.optString("text").length
            val k = charAt(t, x)
            when (unit) {
                Unit_.CHAR -> { ra = k; rb = k + 1 }
                Unit_.LINE, Unit_.BLOCK -> { ra = 0; rb = n }
                Unit_.WORD -> {
                    val s = t.optString("text")
                    var i = k; var j = k + 1
                    if (s.getOrNull(k) == ' ') { ra = k; rb = k + 1 } else {
                        while (i > 0 && s[i - 1] != ' ') i--
                        while (j < n && s[j] != ' ') j++
                        ra = i; rb = j
                    }
                }
            }
            select(t)
            return
        }
        val s = shapeHit()
        if (s == null) clear() else { ra = 0; rb = 0; select(whole(s)) }
    }

    /** '글 넣기': 다음에 누르는 곳에 글 칸을 연다 */
    fun placeText() {
        if (!active) return
        if (pe != null) finishPara(true)
        clear(); placing = true
        Ui.toast(a, "글을 넣을 곳을 눌러 주세요")
    }

    private fun askInsert(x: Float, y: Float) {
        val e = EditText(a).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            minLines = 1; maxLines = 8; gravity = Gravity.TOP or Gravity.START
        }
        val d = AlertDialog.Builder(a).setTitle("글 넣기").setView(pad(e))
            .setPositiveButton("넣기") { _, _ ->
                val t = e.text.toString().trim('\n', ' ')
                if (t.isNotEmpty()) commit(JSONObject().put("op", "insert").put("x", x.toDouble()).put("y", y.toDouble()).put("text", t))
            }.setNegativeButton("취소", null).create()
        d.window?.setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE)
        d.show(); e.requestFocus()
    }

    private fun duplicate() {
        val s = sel ?: return
        val ids = JSONArray(); for (m in members(s)) ids.put(m.getString("id"))
        val step = 24.0
        commit(JSONObject().put("op", "dup").put("ids", ids).put("dx", step).put("dy", step))
    }

    fun drag(x0: Float, y0: Float, x1: Float, y1: Float) {
        if (!active) return
        val t = textAt(x0, y0) ?: return
        if (unit == Unit_.BLOCK) unit = Unit_.WORD  // 펜으로 끌어 고르는 것은 글자 범위
        val k0 = charAt(t, x0)
        val k1 = charAt(t, x1)
        ra = minOf(k0, k1); rb = maxOf(k0, k1) + 1
        select(t)
    }

    private fun select(it: JSONObject) {
        sel = it
        val rects = mutableListOf<RectF>()
        if (it.optString("kind") == "text") {
            val ch = it.getJSONArray("chars")
            val n = ch.length()
            if (n == 0) return
            ra = ra.coerceIn(0, n - 1); rb = rb.coerceIn(ra + 1, n)
            rects += RectF(ch.getJSONArray(ra).optDouble(0).toFloat(), it.optDouble("top").toFloat(),
                ch.getJSONArray(rb - 1).optDouble(1).toFloat(), it.optDouble("bottom").toFloat())
        } else if (it.has("members")) {
            val b = arr4(it, "bbox")!!
            rects += RectF(b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4)
        } else {
            val b = arr4(it, "bbox")!!
            rects += RectF(b[0], b[1], b[2], b[3])
        }
        pageView.marks = rects
        pageView.marksMovable = true
        buildBar()
    }

    private fun isText() = sel?.optString("kind") == "text"
    private fun wholeLine() = isText() && ra == 0 && rb == sel!!.optString("text").length

    /** 고른 것을 가리키는 작업 머리 {"id", "range"?} */
    private fun target(op: String): JSONObject {
        val o = JSONObject().put("op", op).put("id", sel!!.getString("id"))
        if (isText() && !wholeLine()) o.put("range", JSONArray().put(ra).put(rb))
        return o
    }

    /** 글상자·테두리째 고른 때: 묶음의 요소마다 같은 작업을 하는 '여러 작업 한 번에'(되돌리기도 한 번에) */
    private fun groupOp(op: String, only: (JSONObject) -> Boolean, fill: (JSONObject) -> Unit): JSONObject {
        val s = sel!!
        val ops = JSONArray()
        for (m in members(s)) if (only(m)) {
            val o = JSONObject().put("op", op).put("id", m.getString("id"))
            fill(o)
            ops.put(o)
        }
        return JSONObject().put("op", "multi").put("ops", ops).put("sel", s.optString("kind") + ":" + s.getString("id"))
    }

    private fun act(op: String, only: (JSONObject) -> Boolean = { true }, fill: (JSONObject) -> Unit = {}) {
        if (sel == null) return
        commit(if (isGroupSel()) groupOp(op, only, fill) else target(op).also(fill))
    }

    private fun scaleBy(f: Double) {
        val b = arr4(sel ?: return, "bbox") ?: return
        act("scale") { o ->
            o.put("factor", f)
            if (isGroupSel()) o.put("cx", ((b[0] + b[2]) / 2).toDouble()).put("cy", ((b[1] + b[3]) / 2).toDouble())
        }
    }

    /** 손잡이로 크기 바꾸기: (ax, ay)는 제자리 */
    fun scaled(k: Float, ax: Float, ay: Float) {
        if (sel == null) return
        reselectAfterDrag = null
        act("scale") { it.put("factor", k.toDouble()).put("cx", ax.toDouble()).put("cy", ay.toDouble()) }
    }

    // ───────────── 작업 ─────────────

    fun moved(dx: Float, dy: Float) {
        if (sel == null) return
        if (dx == 0f && dy == 0f) {   // 끌다 말았다: 미뤄 둔 다시 고르기만
            reselectAfterDrag?.invoke(); reselectAfterDrag = null
            return
        }
        reselectAfterDrag = null   // 이번 옮기기 작업이 끝나면 어차피 다시 고른다
        act("move") { it.put("dx", dx.toDouble()).put("dy", dy.toDouble()) }
    }

    // 작업은 들어오는 즉시 목록·파일에 적고(쪽을 넘겨도 잃지 않게), 적용은 가장 나중 목록만(runQueued).
    // 화면 갱신(고르기 다시 하기 등)은 가장 나중 작업이 끝났을 때만.
    private var seq = 0

    private fun commit(op: JSONObject?) {
        val d = doc ?: return
        val p = page ?: return
        if (op != null) { edits.add(op); redo.clear() }
        val keepId = when {
            op == null -> null
            op.optString("op") == "dup" -> "dup:"
            op.optString("op") == "insert" -> "new:"
            op.optString("op") == "multi" -> op.optString("sel").takeIf { it.isNotEmpty() && op.optJSONArray("ops")?.optJSONObject(0)?.optString("op") != "delete" }
            op.optString("op") == "delete" || op.optString("op") == "totext" -> null
            op.optString("op") == "text" -> op.optString("id")
            op.has("range") -> op.getString("id") + ":" + op.getJSONArray("range").getInt(0)
            else -> op.optString("id")
        }
        val list = JSONArray().apply { edits.forEach { put(it) } }
        try { editsFile()!!.writeText(list.toString(1)) } catch (_: Exception) {}
        val my = ++seq
        busy = true
        // 옮기기는 놓은 자리에 그림이 이미 보이므로(PageView가 새 그림이 올 때까지 붙잡아 둔다) '고치는 중'을 띄우지 않고 조용히 저장한다
        val quiet = op != null && (op.optString("op") == "move" ||
            (op.optString("op") == "multi" && op.optJSONArray("ops")?.optJSONObject(0)?.optString("op") == "move"))
        if (!quiet && pe == null) onBusy("고치는 중…")   // 다음 줄로 커서를 옮긴 채 저장할 때는 조용히
        // 엔진은 늘 작업 목록 전체를 처음부터 적용한다 → 앞 작업이 도는 동안 들어온 것은 가장 나중 목록 하나만 돌리면 된다
        // (전에는 끌 때마다 한 번씩 줄을 서서, 연달아 옮기면 몇 초씩 밀렸다)
        queued = Job(p.dir(d), p, list, keepId, my, op != null)
        if (!running) runQueued()
    }

    private class Job(val dir: java.io.File, val page: Page, val list: JSONArray, val keepId: String?, val seq: Int, val hasOp: Boolean)
    private var queued: Job? = null
    private var running = false
    /** 옮기는 중(손가락이 아직 화면에)에 끝난 작업의 '다시 고르기' — 놓은 뒤에 한다 */
    private var reselectAfterDrag: (() -> Unit)? = null

    private fun runQueued() {
        val j = queued ?: return
        queued = null
        running = true
        Engine.background({ Pipeline.applyEdits(a, j.dir, j.list) }) { r ->
            running = false
            if (queued != null) { runQueued(); return@background }   // 더 새 목록이 있다 — 이 결과는 건너뛴다
            busy = false
            onBusy(null)
            if (page !== j.page) return@background
            if (!r.optBoolean("ok")) {
                Ui.toast(a, "고치지 못했어요: " + r.optString("error"))
            } else if ((r.optJSONArray("failed")?.length() ?: 0) > 0 && j.hasOp) {
                Ui.toast(a, "이 작업은 적용되지 않았어요")
            }
            if (j.seq != seq) return@background
            loadIndex()
            pageView.reload()
            if (pe != null) { relocate(); return@background }
            afterCommit?.let { afterCommit = null; it(); return@background }
            val keepId = j.keepId
            val reselect = {
                if (keepId == "dup:" || keepId == "new:") {   // 방금 만든 것
                    val rx = Regex(if (keepId == "dup:") "d(\\d+)n1" else "n(\\d+)\\.1")
                    val q = items.mapNotNull { rx.matchEntire(it.optString("id"))?.let { r -> r.groupValues[1].toInt() to it } }.maxByOrNull { it.first }?.second
                    if (q != null) { if (q.optString("kind") == "text") { ra = 0; rb = q.optString("text").length }; select(whole(q)) } else clear()
                } else if (keepId != null && (keepId.startsWith("obj:") || keepId.startsWith("mates:"))) {
                    val id = keepId.substringAfter(":")
                    val g = objSel(id) ?: item(id)?.let { whole(it) }
                    if (g != null) select(g) else clear()
                } else if (keepId != null && (keepId.startsWith("block:") || keepId.startsWith("frame:"))) {
                    val id = keepId.substringAfter(":")
                    val g = if (keepId.startsWith("block:")) block(id)?.let { blockSel(it) } else frameSel(id)
                    if (g != null) select(g) else clear()
                } else {
                    val again = keepId?.let { id -> items.firstOrNull { it.optString("id") == id } }
                    if (again != null) {
                        if (again.optString("kind") == "text") { ra = 0; rb = again.optString("text").length }
                        select(whole(again))
                    } else clear()
                }
            }
            // 다음 끌기를 하는 중에 고른 표시를 바꾸면 손가락과 상자가 어긋난다(끈 것보다 훨씬 많이 움직이던 원인)
            if (pageView.isDragging()) reselectAfterDrag = reselect else { reselectAfterDrag = null; reselect() }
        }
    }

    // ───────────── 막대 ─────────────

    private fun buildBar() {
        bar.removeAllViews()
        if (pe != null) {   // 글 고치는 중
            bar.visibility = View.VISIBLE
            fun chip(t: String, on: Boolean, f: () -> Unit) = bar.addView(Ui.chip(a, t, on) { f() }, Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
            chip("완료", true) { finishPara(true) }
            if (peMode == "cell") chip("다음 칸", false) { nextCell() }
            if (peMode == "line") {
                val id = peTarget.optString("id")
                if ((paraOfLine(id)?.optInt("lines") ?: 1) > 1) chip("문단째", false) {
                    thenDo { paraOfLine(id)?.let { p -> openParas(listOf(p), p.optString("text").length, p.optString("text").length) } }
                }
            }
            if (peMode != "para") chip("고르기", false) { val q = lastTap; thenDo { tap(q[0], q[1]) } }
            chip("취소", false) { finishPara(false) }
            return
        }
        val s = sel
        if (s == null) {
            bar.visibility = View.GONE
            return
        }
        bar.visibility = View.VISIBLE
        val kind = s.optString("kind")
        val label = when (kind) {
            "block" -> "글상자 (${members(s).size}줄)"
            "frame" -> "테두리 상자째"
            "text" -> "“" + s.optString("text").substring(ra, rb).take(24) + "”"
            "math" -> "수식"
            "unread" -> "읽지 못한 글자"
            "hand" -> "빈칸 손글씨"
            "image" -> "사진"
            "obj" -> "그림"
            "mates" -> "도형"
            "part" -> "조각"
            else -> if (s.optBoolean("group")) "그림 묶음" else "도형"
        }
        val nar = a.resources.configuration.screenWidthDp < 600
        // 좁은 화면의 그림: '그림째·조각' 칩이 이름을 겸하고, 크기는 손잡이로 바꾼다(단추가 한 줄에 다 들어오게)
        val slim = nar && kind !in listOf("text", "block", "frame", "unread", "hand", "math")
        if (!slim) bar.addView(Ui.text(a, label, 14f, Ui.ON, bold = true).apply {
            maxWidth = Ui.dpi(a, if (nar) 110 else 200); isSingleLine = true
            ellipsize = android.text.TextUtils.TruncateAt.END
            setPadding(Ui.dpi(a, 6), 0, Ui.dpi(a, 10), 0)
        })
        fun chip(t: String, on: Boolean, f: () -> Unit) =
            bar.addView(Ui.chip(a, t, on) { f() }, Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
        var divided = false
        // 아이콘 단추: 넓은 화면은 아이콘 아래에 짧은 이름(글 고치기·글꼴…), 좁은 화면은 아이콘만
        fun icon(res: Int, d: String, f: (View) -> Unit) {
            if (!divided) {   // 단위 칩과 할 일 단추 사이 가는 선
                divided = true
                bar.addView(View(a).apply { setBackgroundColor(Ui.LINE); alpha = 0.2f },
                    android.widget.LinearLayout.LayoutParams(Ui.dpi(a, 1), Ui.dpi(a, 34)).apply {
                        marginStart = Ui.dpi(a, 6); marginEnd = Ui.dpi(a, 4)
                    })
            }
            val short = when {
                d.startsWith("읽지 못한") || d == "글자로 바꾸기" -> "글자로"
                else -> d.substringBefore("(").trim()
            }
            bar.addView(if (nar || res == R.drawable.ic_close) Ui.icon(a, res, d, 40, f)
                else Ui.labeled(a, res, short, d, danger = res == R.drawable.ic_delete, onClick = f))
        }
        val inBlock = kind == "block" || kind == "frame" || s.optString("block", "").isNotEmpty()
        if (kind == "text" || kind == "block" || kind == "frame") {
            chip("글자", unit == Unit_.CHAR) { unit = Unit_.CHAR; reselect() }
            chip("낱말", unit == Unit_.WORD) { unit = Unit_.WORD; reselect() }
            chip("줄", unit == Unit_.LINE) { unit = Unit_.LINE; reselect() }
            objSel(s.optString("in_obj"))?.let { o -> chip("그림째", false) { ra = 0; rb = 0; select(o) } }
            if (inBlock) chip("글상자", unit == Unit_.BLOCK && kind == "block") { unit = Unit_.BLOCK; reselectBlock() }
            val fr = if (kind == "block") s.optString("frame", "") else s.optString("block", "").let { b -> block(b)?.optString("frame", "") ?: "" }
            if (fr.isNotEmpty() || kind == "frame") chip("테두리째", kind == "frame") {
                unit = Unit_.BLOCK
                (if (kind == "frame") null else frameSel(fr))?.let { ra = 0; rb = 0; select(it) }
            }
            icon(R.drawable.ic_edit, "글 고치기(문단째, 워드처럼)") { editParaForSel() }
            icon(R.drawable.ic_font_download, "글꼴") { pickFont() }
            icon(R.drawable.ic_palette, "색") { pickColor(it) }
            icon(R.drawable.ic_text_increase, "크게") { scaleBy(1.1) }
            icon(R.drawable.ic_text_decrease, "작게") { scaleBy(1 / 1.1) }
            if (isGroupSel() && members(s).any { it.optString("kind") == "unread" })
                icon(R.drawable.ic_text_fields, "읽지 못한 줄을 글자로") { blockToText() }
            if (kind == "text" && s.optJSONArray("context")?.length() ?: 0 > 0) icon(R.drawable.ic_spellcheck, "문맥 검사") { contextFor(s) }
        } else {
            if (inBlock) chip("글상자", false) { unit = Unit_.BLOCK; reselectBlock() }
            chip("그림째", groupMode) {
                groupMode = true; ra = 0; rb = 0
                val one = if (s.has("members")) members(s).firstOrNull { it.optString("kind") != "text" } ?: s else s
                select(whole(one))
            }
            chip("조각", !groupMode) { groupMode = false; ra = 0; rb = 0; val q = lastTap; tap(q[0], q[1]) }
            if (kind == "math") icon(R.drawable.ic_function, "수식 고치기") { editLatex() }
            if (kind == "unread" || kind == "hand") icon(R.drawable.ic_text_fields, "글자로 바꾸기") { toText() }
            icon(R.drawable.ic_palette, "색") { pickColor(it) }
            if (!slim) {
                icon(R.drawable.ic_text_increase, "크게") { scaleBy(1.1) }
                icon(R.drawable.ic_text_decrease, "작게") { scaleBy(1 / 1.1) }
            }
        }
        icon(R.drawable.ic_content_copy, "복제") { duplicate() }
        icon(R.drawable.ic_delete, "지우기") { act("delete") }
        icon(R.drawable.ic_close, "고르기 해제") { clear() }
    }

    private fun parentOf(s: JSONObject): JSONObject? {
        val pid = s.optString("parent", "")
        return if (pid.isEmpty()) null else items.firstOrNull { it.optString("id") == pid }
    }

    private fun reselectBlock() {
        val s = sel ?: return
        val b = block(s.optString("block", "").ifEmpty { parentOf(s)?.optString("block", "") ?: "" }) ?: return
        ra = 0; rb = 0
        select(blockSel(b))
    }

    private fun reselect() {
        val s = sel ?: return
        if (s.optString("kind") != "text") { tap(lastTap[0], lastTap[1]); return }
        val mid = (ra + rb - 1) / 2
        val ch = s.getJSONArray("chars")
        val x = ((ch.getJSONArray(mid).optDouble(0) + ch.getJSONArray(mid).optDouble(1)) / 2).toFloat()
        tap(x, ((s.optDouble("top") + s.optDouble("bottom")) / 2).toFloat())
    }

    private fun editText() {
        val s = sel ?: return
        val old = s.optString("text").substring(ra, rb)
        val e = EditText(a).apply {
            setText(old); setSelection(0, old.length)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        }
        AlertDialog.Builder(a).setTitle("글 고치기").setView(pad(e))
            .setPositiveButton("확인") { _, _ ->
                val t = e.text.toString()
                if (t != old) commit(JSONObject().put("op", "text").put("id", s.getString("id"))
                    .put("range", JSONArray().put(ra).put(rb)).put("text", t))
            }.setNegativeButton("취소", null).show()
    }

    /** 글상자의 글을 한 번에 고친다: 줄마다 한 줄씩. 줄 수가 줄면 남는 줄은 지우고, 늘면 마지막 줄에 이어 붙인다. */
    private fun editBlockText() {
        val s = sel ?: return
        val lines = members(s).filter { it.optString("kind") == "text" }
            .sortedWith(compareBy({ Math.round(it.optDouble("baseline") / maxOf(8.0, it.optDouble("size") * 0.6)) }, { arr4(it, "bbox")!![0] }))
        if (lines.isEmpty()) { Ui.toast(a, "이 묶음에는 글자로 바꾼 줄이 없어요. '읽지 못한 줄을 글자로'를 먼저 쓰세요"); return }
        val old = lines.joinToString("\n") { it.optString("text") }
        val e = EditText(a).apply {
            setText(old)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            minLines = minOf(lines.size, 8); maxLines = 14
            gravity = Gravity.TOP or Gravity.START
        }
        AlertDialog.Builder(a).setTitle("글상자 고치기 (${lines.size}줄)").setView(pad(e))
            .setPositiveButton("확인") { _, _ ->
                val nw = e.text.toString().split("\n").toMutableList()
                if (nw.size > lines.size) {
                    val extra = nw.subList(lines.size - 1, nw.size).joinToString(" ")
                    while (nw.size > lines.size) nw.removeAt(nw.size - 1)
                    nw[lines.size - 1] = extra
                }
                val ops = JSONArray()
                for ((i, ln) in lines.withIndex()) {
                    val t = nw.getOrNull(i) ?: ""
                    if (t != ln.optString("text")) ops.put(JSONObject().put("op", "text").put("id", ln.getString("id")).put("text", t))
                }
                if (ops.length() > 0) commit(JSONObject().put("op", "multi").put("ops", ops).put("sel", s.optString("kind") + ":" + s.getString("id")))
            }.setNegativeButton("취소", null).show()
    }

    /** 글상자 안의 읽지 못한 줄(윤곽)을 같은 글상자의 다른 줄과 같은 글꼴·크기의 글자로 바꾼다. 줄마다 글을 확인·고쳐 넣는다. */
    private fun blockToText() {
        val s = sel ?: return
        val un = members(s).filter { it.optString("kind") == "unread" }.sortedBy { arr4(it, "bbox")!![1] }
        if (un.isEmpty()) return
        val texts = members(s).filter { it.optString("kind") == "text" }
        val rep = texts.groupBy { it.optString("family") + "|" + it.optInt("weight") }
            .maxByOrNull { (_, v) -> v.sumOf { it.optString("text").length } }?.value?.firstOrNull()
        val size = texts.filter { rep != null && it.optString("family") == rep.optString("family") }.map { it.optDouble("size") }.sorted()
            .let { if (it.isEmpty()) 0.0 else it[it.size / 2] }
        val col = Ui.col(a)
        val edits = un.map { u ->
            EditText(a).apply { setText(u.optString("ocr")); hint = "이 줄의 글" }.also { col.addView(it) }
        }
        col.addView(Ui.text(a, if (rep != null) "글꼴: ${rep.optString("font")} (글상자의 다른 줄과 같게)" else "글꼴: 기본 고딕", 12f, Ui.DIM))
        AlertDialog.Builder(a).setTitle("읽지 못한 줄을 글자로 (${un.size}줄)").setView(ScrollView(a).apply { addView(pad(col)) })
            .setPositiveButton("바꾸기") { _, _ ->
                val ops = JSONArray()
                for ((u, e) in un.zip(edits)) {
                    val t = e.text.toString().trim()
                    if (t.isEmpty()) continue
                    val o = JSONObject().put("op", "totext").put("id", u.getString("id")).put("text", t).put("kind", "serif")
                    if (rep != null) o.put("family", rep.optString("family")).put("weight", rep.optInt("weight", 400))
                    if (size > 0) o.put("size", size)
                    ops.put(o)
                }
                if (ops.length() > 0) commit(JSONObject().put("op", "multi").put("ops", ops).put("sel", s.optString("kind") + ":" + s.getString("id")))
            }.setNegativeButton("취소", null).show()
    }

    private fun editLatex() {
        val s = sel ?: return
        val e = EditText(a).apply { setText(s.optString("latex")); typeface = android.graphics.Typeface.MONOSPACE }
        AlertDialog.Builder(a).setTitle("수식 (LaTeX)").setView(pad(e))
            .setPositiveButton("확인") { _, _ -> commit(target("latex").put("latex", e.text.toString())) }
            .setNegativeButton("취소", null).show()
    }

    private fun toText() {
        val s = sel ?: return
        val e = EditText(a).apply { setText(s.optString("ocr")); hint = "이 자리에 넣을 글" }
        val kinds = listOf("sans" to "고딕", "serif" to "명조", "mono" to "고정폭")
        var kind = "sans"
        val row = Ui.row(a)
        val chips = kinds.map { (k, t) -> Ui.chip(a, t, k == kind) { } }
        chips.forEachIndexed { i, c ->
            c.setOnClickListener { kind = kinds[i].first; chips.forEachIndexed { j, cc -> Ui.setActive(cc, j == i) } }
            row.addView(c, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) })
        }
        val box = Ui.col(a).apply { addView(e); addView(row) }
        AlertDialog.Builder(a).setTitle("기본 글꼴의 글자로 바꾸기").setView(pad(box))
            .setPositiveButton("바꾸기") { _, _ ->
                val t = e.text.toString().trim()
                if (t.isNotEmpty()) commit(target("totext").put("text", t).put("kind", kind))
            }.setNegativeButton("취소", null).show()
    }

    private fun pickColor(anchor: View) {
        val s = sel ?: return
        // 도형은 채우기와 테두리를 따로 칠한다(테두리만 있던 도형도 안을 칠할 수 있다)
        val mem = members(s).flatMap { m -> if (m.optBoolean("group")) items.filter { it.optString("parent") == m.getString("id") } else listOf(m) }
        val fills = mem.filter { it.optString("role") == "fill" }
        val outs = mem.filter { it.optString("role") == "line" }
        val open = outs.filter { it.optBoolean("closed") }
        val names = listOf("fill" to "채우기", "line" to "테두리", "text" to "글자").filter { (r, _) ->
            if (r == "fill") fills.isNotEmpty() || open.isNotEmpty() else mem.any { it.optString("role") == r } }
        var part = if (s.optString("kind") == "block" || s.optString("kind") == "frame" || s.optString("kind") == "text") "" else names.firstOrNull()?.first ?: ""
        val rep = if (isGroupSel()) members(s).firstOrNull { it.optString("kind") == "text" } ?: members(s).firstOrNull() ?: s else s
        var cur = try { Color.parseColor(rep.optString("color", "#000000")) } catch (_: Exception) { Color.BLACK }
        fun now() = mem.firstOrNull { it.optString("role") == part }?.let { colorOf(it) }
        // 펜과 같은 팔레트(+로 색을 만들 수 있다)
        val row = android.widget.FrameLayout(a)
        var pw: android.widget.PopupWindow? = null
        fun build() {
            row.removeAllViews()
            if (part.isNotEmpty()) now()?.let { cur = it }
            val col = LinearLayout(a).apply { orientation = LinearLayout.VERTICAL }
            if (part.isNotEmpty() && names.size > 1) col.addView(LinearLayout(a).apply {
                for ((r, n) in names) addView(Ui.chip(a, n, r == part) { part = r; build() }, Ui.lp().apply { marginEnd = Ui.dpi(a, 4); bottomMargin = Ui.dpi(a, 6) })
            })
            row.addView(col)
            col.addView(PenBox.palette(a, false, cur, { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }) { c ->
                pw?.dismiss()
                val hex = String.format("#%06X", c and 0xFFFFFF)
                if (part.isNotEmpty()) {
                    val ops = JSONArray()
                    if (part == "fill" && fills.isEmpty()) for (m in open) ops.put(JSONObject().put("op", "fill").put("id", m.getString("id")).put("color", hex))
                    else for (m in mem) if (m.optString("role") == part) ops.put(JSONObject().put("op", "color").put("id", m.getString("id")).put("color", hex))
                    if (ops.length() > 0) { commit(JSONObject().put("op", "multi").put("ops", ops).put("sel", (if (s.has("members")) s.optString("kind") else "obj") + ":" + s.getString("id"))); return@palette }
                }
                // 테두리째 고른 때도 글자 색만 바꾼다(상자 선 색은 상자를 따로 골라 바꾼다)
                act("color", only = { m -> s.optString("kind") != "frame" || m.optString("kind") != "shape" }) {
                    it.put("color", String.format("#%06X", c and 0xFFFFFF))
                }
            })
        }
        build()
        pw = Ui.popup(anchor, row)
    }

    private var families: JSONArray? = null

    /** 글꼴 바꾸기: 글상자째면 그 안의 글자 줄 모두에 */
    private fun applyFont(o: JSONObject) = act("font", only = { it.optString("kind") == "text" }) { mergeInto(it, o) }

    private fun pickFont() {
        val s0 = sel ?: return
        val s = if (isGroupSel()) members(s0).firstOrNull { it.optString("kind") == "text" }
            ?: run { Ui.toast(a, "이 묶음에는 글자로 바꾼 줄이 없어요"); return } else s0
        val opts = mutableListOf<Pair<String, JSONObject>>()
        opts += "기본 고딕" to JSONObject().put("default", "sans")
        opts += "기본 명조" to JSONObject().put("default", "serif")
        opts += "기본 고정폭" to JSONObject().put("default", "mono")
        val alts = s.optJSONArray("alts")
        Engine.background({ families ?: Pipeline.fontFamilies(a).also { families = it } }) { fam ->
            val names = (0 until fam.length()).map { fam.getJSONArray(it) }
            if (alts != null) for (i in 0 until alts.length()) {
                val lab = alts.optString(i)
                val f = names.filter { lab.startsWith(it.getString(0)) }.maxByOrNull { it.getString(0).length } ?: continue
                val w = Regex("(Thin|ExtraLight|Light|Regular|Medium|SemiBold|Bold|ExtraBold|Black|Book|DemiLight|Heavy)").find(lab.removePrefix(f.getString(0)))?.value
                val weight = mapOf("Thin" to 100, "ExtraLight" to 200, "Light" to 300, "DemiLight" to 350, "Regular" to 400, "Book" to 400,
                    "Medium" to 500, "SemiBold" to 600, "Bold" to 700, "ExtraBold" to 800, "Black" to 900, "Heavy" to 900)[w] ?: 400
                opts += "비슷한 글꼴: $lab" to JSONObject().put("family", f.getString(0)).put("weight", weight)
            }
            opts += "모든 글꼴에서 고르기…" to JSONObject().put("all", true)
            Ui.choose(a, "글꼴 (지금: ${s.optString("font")})", opts.map { it.first }) { k ->
                val o = opts[k].second
                if (o.optBoolean("all")) pickFamily(names) else applyFont(o)
            }
        }
    }

    private fun pickFamily(names: List<JSONArray>) {
        if (names.isEmpty()) { Ui.toast(a, "글꼴 목록을 읽지 못했어요"); return }
        Ui.choose(a, "글꼴 모음", names.map { it.getString(0) }) { k ->
            val f = names[k]
            val ws = f.getJSONArray(1)
            if (ws.length() <= 1) applyFont(JSONObject().put("family", f.getString(0)).put("weight", ws.optInt(0, 400)))
            else Ui.choose(a, f.getString(0) + " 굵기", (0 until ws.length()).map { "${ws.getInt(it)}" }) { j ->
                applyFont(JSONObject().put("family", f.getString(0)).put("weight", ws.getInt(j)))
            }
        }
    }

    private fun mergeInto(o: JSONObject, extra: JSONObject): JSONObject {
        for (k in extra.keys()) o.put(k, extra.get(k))
        return o
    }

    private fun pad(v: View) = LinearLayout(a).apply {
        val p = Ui.dpi(a, 20)
        setPadding(p, Ui.dpi(a, 8), p, 0)
        addView(v, LinearLayout.LayoutParams(-1, -2))
    }

    // ───────────── 문맥 검사 ─────────────

    private fun contextFor(s: JSONObject) = showContext(listOf(s))

    /** 문맥 검사로 고친 낱말·확인이 필요한 낱말을 보여 주고, 눌러서 바꾸게 한다. */
    fun showContext(only: List<JSONObject>? = null) {
        if (!active) { Ui.toast(a, "변환이 끝난 쪽에서 쓸 수 있어요"); return }
        val list = (only ?: items.filter { it.optString("kind") == "text" }).flatMap { t ->
            val c = t.optJSONArray("context") ?: JSONArray()
            (0 until c.length()).map { t to c.getJSONObject(it) }
        }
        if (list.isEmpty()) { Ui.toast(a, "문맥 검사에서 걸린 낱말이 없어요"); return }
        val col = Ui.col(a).apply { setPadding(Ui.dpi(a, 16), Ui.dpi(a, 8), Ui.dpi(a, 16), Ui.dpi(a, 8)) }
        var dlg: AlertDialog? = null
        for ((t, c) in list) {
            val was = c.optString("was"); val now = if (c.isNull("now")) null else c.optString("now")
            val st = c.optInt("start"); val en = c.optInt("end")
            val line = t.optString("text")
            col.addView(Ui.text(a, if (now != null) "고침: $was → $now" else "확인 필요: $was", 15f, Ui.ON, bold = true)
                .apply { setPadding(0, Ui.dpi(a, 10), 0, 0) })
            col.addView(Ui.text(a, line.take(60), 12f, Ui.DIM))
            val row = Ui.row(a)
            val choices = (listOfNotNull(if (now != null) was else null) + (0 until (c.optJSONArray("options")?.length() ?: 0))
                .map { c.getJSONArray("options").getString(it) }).distinct().filter { it != line.substring(st, minOf(en, line.length)) }
            for (w in choices.take(5)) row.addView(Ui.chip(a, w, false) {
                dlg?.dismiss()
                commit(JSONObject().put("op", "text").put("id", t.getString("id"))
                    .put("range", JSONArray().put(st).put(minOf(en, line.length))).put("text", w))
            }, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) })
            row.addView(Ui.chip(a, "직접…", false) {
                dlg?.dismiss()
                sel = t; ra = st; rb = minOf(en, line.length).coerceAtLeast(st + 1); select(t); editText()
            })
            col.addView(android.widget.HorizontalScrollView(a).apply { addView(row) })
        }
        dlg = AlertDialog.Builder(a).setTitle("문맥 검사 (${list.size})").setView(ScrollView(a).apply { addView(col) })
            .setPositiveButton("닫기", null).show()
    }

    /** 쪽의 글을 위에서 아래로 모아 보여 주고 복사하게 한다. */
    fun showAllText() {
        if (!active) { Ui.toast(a, "변환이 끝난 쪽에서 쓸 수 있어요"); return }
        val lines = items.filter { it.optString("kind") == "text" }
            .sortedWith(compareBy({ Math.round(it.optDouble("baseline") / maxOf(8.0, it.optDouble("size") * 0.6)) }, { arr4(it, "bbox")!![0] }))
        val sb = StringBuilder()
        var lastY = Double.NaN
        for (t in lines) {
            val y = t.optDouble("baseline")
            if (!lastY.isNaN()) sb.append(if (Math.abs(y - lastY) < t.optDouble("size") * 0.5) "  " else "\n")
            sb.append(t.optString("text"))
            lastY = y
        }
        val txt = sb.toString()
        val tv = TextView(a).apply {
            text = txt; textSize = 14f; setTextColor(Ui.ON); setTextIsSelectable(true)
            setPadding(Ui.dpi(a, 16), Ui.dpi(a, 8), Ui.dpi(a, 16), 0); gravity = Gravity.START
        }
        AlertDialog.Builder(a).setTitle("이 쪽의 글 (${lines.size}줄)").setView(ScrollView(a).apply { addView(tv) })
            .setPositiveButton("복사") { _, _ ->
                a.getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("scan2svg", txt))
                Ui.toast(a, "복사했어요")
            }.setNegativeButton("닫기", null).show()
    }
}
