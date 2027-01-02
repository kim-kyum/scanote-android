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
    private var placing = false                  // 다음에 누르는 곳에 넣는다
    private var inside = ""                      // 한 번 더 눌러 안쪽으로 들어간 그림(묶음을 연 것처럼 조각과 글을 따로 고친다)
    private var inl = JSONObject()               // 글자처럼 놓인 그림·수식 "@id" → {bbox, up, w, ids}
    private var pageW = 1654f
    var pickImage: (() -> Unit)? = null          // 그림 고르기 화면 열기(DocActivity)

    /** 보기만: 고르고 복사하고 다시 찍을 수만 있다(1066) */
    var readOnly = false
    var canRetake: () -> Boolean = { false }
    var retake: ((RectF) -> Unit)? = null        // 고른 사진 요소를 가까이서 다시 찍기(쪽 좌표)

    /** 변환하지 못해 사진이나 윤곽으로 넣은 것인가. 내가 넣은 그림(n…)은 아니다 */
    private fun shootable(s: JSONObject) = canRetake() && members(s).any { it.optString("kind") in setOf("image", "unread", "hand") && !it.optString("id").matches(Regex("n\\d+\\..*")) }
    private fun shoot(s: JSONObject) {
        val u = RectF()
        for (m in members(s)) arr4(m, "bbox")?.let { u.union(RectF(it[0], it[1], it[2], it[3])) }
        if (u.isEmpty) arr4(s, "bbox")?.let { u.set(it[0], it[1], it[2], it[3]) }
        clear(); retake?.invoke(u)
    }

    private fun editsFile() = page?.let { p -> doc?.let { File(p.dir(it), "edits.json") } }
    private fun indexFile() = page?.let { p -> doc?.let { File(p.dir(it), "elements.json") } }

    val active get() = page != null && items.isNotEmpty() && pageView.mode == PageView.Mode.VECTOR

    init { pageView.maskProvider = { selectionMask() } }

    /** 보이는 쪽이 바뀔 때 */
    fun setPage(d: Doc, p: Page?) {
        if (pe != null) finishPara(true)   // 고치던 문단은 저장하고 넘어간다
        doc = d
        inside = ""
        page = if (p != null && p.done) p else null
        edits.clear(); redo.clear(); applied = null
        steps = if (page != null) Steps(a, page!!.dir(d)) else null
        editsFile()?.takeIf { it.exists() }?.let { f ->
            try {
                val arr = JSONArray(f.readText())
                for (i in 0 until arr.length()) edits.add(arr.getJSONObject(i))
            } catch (_: Exception) {
            }
        }
        openKey = JSONArray().apply { edits.forEach { put(it) } }.toString()
        loadIndex()
        clear()
    }

    private var steps: Steps? = null
    private var openKey = "[]"          // 쪽을 열었을 때의 작업 목록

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
            hasLines = (o.has("lines") || o.has("lines_error")) && o.optInt("ver") >= 63   // edit.INDEX
            lines = list("lines") ?: emptyList()
            cells = list("cells") ?: emptyList()
            objs = list("objs") ?: emptyList()
            fonts = o.optJSONObject("fonts") ?: JSONObject()
            inl = o.optJSONObject("inl") ?: JSONObject()
            pageW = o.optDouble("W", 1654.0).toFloat()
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
        val hit = if (best > 0) item(idIds[best - 1]) else null
        // 글줄 안을 눌렀는데 글자 사이의 빈틈이라 옆의 선이 잡힌 때: 선 바로 위가 아니면 글
        if (hit != null && hit.optString("kind") != "text" && Math.sqrt(bestD.toDouble()) / idS * pageView.viewScale() > Ui.dp(a, 3f)) textAt(x, y)?.let { return it }
        return hit
    }

    /** 요소 지도에서 고른 것(묶음이면 그 안의 것들)의 번호 */
    private fun pixelIds(s: JSONObject): Set<Int> {
        val want = HashSet<Int>()
        for (e in if (s.has("members")) members(s) else listOf(s)) {
            (idIndex[e.getString("id")] ?: idIndex[e.optString("parent")])?.let { want += it }
            if (e.optBoolean("group")) for (it in items) if (it.optString("parent") == e.getString("id")) idIndex[it.getString("id")]?.let { k -> want += k }
        }
        return want
    }

    /** 고른 그림·도형의 실제 모양을 두르는 선. 지도가 없으면 null */
    private fun outlineOf(s: JSONObject): android.graphics.Path? {
        val m = idm ?: return null
        val want = pixelIds(s)
        val b = arr4(s, "bbox") ?: return null
        if (want.isEmpty()) return null
        val pad = 18                                  // 틈을 메우는 폭(12칸)보다 넉넉히
        val x0 = (b[0] * idS).toInt() - pad; val y0 = (b[1] * idS).toInt() - pad
        val w = (b[2] * idS).toInt() + pad - x0 + 1; val h = (b[3] * idS).toInt() + pad - y0 + 1
        if (w <= 0 || h <= 0 || w.toLong() * h > 4_000_000) return null
        val on = BooleanArray(w * h)
        var any = false
        for (y in maxOf(0, y0) until minOf(idH, y0 + h)) for (x in maxOf(0, x0) until minOf(idW, x0 + w)) {
            // 둘레의 빈 칸에는 아무것도 놓지 않는다
            if (x - x0 < pad - 2 || y - y0 < pad - 2 || x - x0 > w - pad + 1 || y - y0 > h - pad + 1) continue
            if ((m[y * idW + x].toInt() and 0xFFFF).let { it != 0 && it in want }) { on[(y - y0) * w + x - x0] = true; any = true }
        }
        return if (any) Outline.trace(on, w, h, 12f, 3.5f, idS, x0 / idS, y0 / idS) else null
    }

    /** 끌기용: 고른 것의 픽셀만 칠한 ALPHA_8 그림과 그 자리(쪽 좌표). 지도가 없으면 null(상자째 옮겨 그린다) */
    fun selectionMask(): Pair<android.graphics.Bitmap, RectF>? {
        val m = idm ?: return null
        val s = sel ?: return null
        val want = pixelIds(s)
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
        if (readOnly) { tap(x, y); return }
        if (placing) { placing = false; insertSheet(x, y, null); return }
        if (pe == null && sel?.optString("kind") == "cells") cellAt(x, y)?.takeIf { it.optString("table") == sel!!.optString("id") }?.let { toggleCell(it); return }
        if (!hasLines) { if (textAt(x, y) != null || pixelHit(x, y) != null || shapeAt(x, y) != null) refreshThen { if (hasLines) touch(x, y) else tap(x, y) } else tap(x, y); return }
        lastTap = floatArrayOf(x, y)
        mathAt(x, y)?.let { tapMath(it); return }
        val ph = pixelHit(x, y)
        if (pe == null && ph?.optString("kind") == "math" && sel?.optString("id") == ph.optString("id")) { editLatex(); return }
        val c = cellAt(x, y)
        val shape = c != null && c.optString("kind") != "cell"
        // 그림은 묶음처럼: 처음 누르면 통째로, 한 번 더 누르면 안쪽(글이면 커서, 조각이면 그 조각)
        val oid = if (c != null && !shape) "" else (if (ph != null && ph.optString("kind") != "text") ph.optString("obj").ifEmpty { parentOf(ph)?.optString("obj") ?: "" } else (textAt(x, y) ?: ph)?.optString("in_obj")) ?: ""
        val g = if (oid.isEmpty() || !groupMode) null else objSel(oid)
        val solo = g != null && shape && c!!.optString("text").isNotEmpty() && members(g).count { it.optString("kind") != "text" } <= 2   // 글이 든 상자 하나뿐: 1×1 표
        if (g != null && !solo && inside != oid) {
            if (pe == null && sel?.optString("kind") == "obj" && sel?.optString("id") == oid) inside = oid
            else { inside = ""; ra = 0; rb = 0; if (pe != null) thenDo { objSel(oid)?.let { select(it) } } else select(g); return }
        } else if (g == null) inside = ""
        if (shape && c!!.optString("text").isEmpty() && inside.isEmpty()) {   // 빈 도형: 고른 다음 한 번 더 누르면 안에 글을 쓴다
            val on = pe == null && sel?.let { s -> s.optString("id") == c.optString("table") || members(s).any { it.optString("id") == c.optString("table") } } == true
            if (!on) { if (pe != null) thenDo { tap(x, y) } else tap(x, y); return }
        }
        if (c != null && !c.optBoolean("math") && !c.optBoolean("flow")) {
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
        if (readOnly) { tap(x, y); return }
        val f = {
            val c = cellAt(x, y)
            if (c != null && c.optString("kind") == "cell") selectCells(c.optString("table"), listOf(c.optInt("k"))) else tap(x, y)
        }
        if (pe != null) thenDo { f() } else f()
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
        if (op != null) keepShown(seq + 1)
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
        return if (!dirty(txt)) null else opFor(txt)
    }

    private fun dirty(txt: String) = txt != peOrig || peFmt.length() > 0 || pe?.text?.let { Fmt.any(it) } == true

    /** 바뀐 글 + 새로 입힌 글자 모양(styles) + 문단 모양(fmt) */
    private fun opFor(txt: String): JSONObject = opBase(txt).also { o ->
        pe?.text?.let { Fmt.styles(it) }?.takeIf { it.length() > 0 }?.let { o.put("styles", it) }
        if (peFmt.length() > 0) o.put("fmt", JSONObject(peFmt.toString()))
    }

    private fun opBase(txt: String): JSONObject = when (peMode) {
        "line" -> JSONObject().put("op", "line").put("ids", peTarget.getJSONArray("ids")).put("text", txt).put("right", peTarget.optDouble("right"))
        "cell" -> JSONObject().put("op", "cell").put("table", peTarget.optString("table")).put("cell", peTarget.optInt("k")).put("text", txt)
        else -> JSONObject().put("op", "para").put("ids", paraIds(peParas)).put("text", txt)
    }

    /** 굵은 낱말·색 글씨를 글 칸 안에서도 그대로 보이게 하는 글자 모양 */
    private class RunSpan(val tf: android.graphics.Typeface, val ratio: Float, val col: Int, val o: JSONObject) : android.text.style.MetricAffectingSpan() {
        override fun updateMeasureState(p: android.text.TextPaint) {
            p.typeface = tf; p.textSize = p.textSize * ratio
            if (o.optBoolean("ital") && !tf.isItalic) p.textSkewX = -0.21f
            when (o.optInt("sup")) { 1 -> p.baselineShift -= (0.58f * p.textSize).toInt(); -1 -> p.baselineShift += (0.23f * p.textSize).toInt() }
        }
        override fun updateDrawState(p: android.text.TextPaint) {
            updateMeasureState(p); p.color = col
            if (PeEdit.quiet) { p.color = Color.TRANSPARENT; return }
            p.isUnderlineText = o.optBoolean("ul"); p.isStrikeThruText = o.optBoolean("st")
            o.optString("hl").takeIf { it.startsWith("#") }?.let { p.bgColor = Color.parseColor(it) }
        }
    }

    private fun colorOf(o: JSONObject?) = try { Color.parseColor(o!!.optString("color", "#000000")) } catch (_: Exception) { Color.BLACK }

    private fun styled(text: String, runs: JSONArray?, base: Double, gaps: JSONArray? = null): CharSequence {
        val s = looked(text, runs, base)
        if (gaps != null) for (i in 0 until gaps.length()) gaps.getJSONArray(i).let { g ->
            val k = g.getInt(0)
            if (k < s.length && s[k] == ' ') s.setSpan(GapSpan(g.getDouble(1).toFloat()) { pageView.viewScale() }, k, k + 1, android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        return s
    }

    private fun looked(text: String, runs: JSONArray?, base: Double): android.text.SpannableStringBuilder {
        val s = android.text.SpannableStringBuilder(text)
        if (runs == null) return s
        for (i in 0 until runs.length()) {
            val r = runs.getJSONArray(i)
            val a0 = r.getInt(0).coerceIn(0, s.length); val b0 = r.getInt(1).coerceIn(a0, s.length)
            if (r.getString(2).startsWith("@")) {   // 글자처럼 놓인 그림·수식
                val o = inl.optJSONObject(r.getString(2)) ?: continue
                val b = arr4(o, "bbox")!!
                val up = o.optDouble("up").toFloat()
                if (b0 > a0) s.setSpan(ObjSpan(r.getString(2), pageView.cropPage(RectF(b[0] - ObjSpan.PAD, b[1] - ObjSpan.PAD, b[2] + ObjSpan.PAD, b[3] + ObjSpan.PAD)), b[2] - b[0], up, b[3] - b[1] - up) { pageView.viewScale() }, a0, b0, android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                continue
            }
            val t = item(r.getString(2)) ?: continue
            if (runs.length() < 2 && listOf("ital", "ul", "st", "hl", "sup").none { t.has(it) }) continue
            if (b0 > a0) s.setSpan(RunSpan(faceFor(fonts.optJSONObject(t.optString("font")) ?: t), (t.optDouble("size", base) / base).toFloat(), colorOf(t), t),
                a0, b0, if (a0 == 0) android.text.Spanned.SPAN_INCLUSIVE_INCLUSIVE else android.text.Spanned.SPAN_EXCLUSIVE_INCLUSIVE)
        }
        return s
    }

    /** 줄 하나나 표의 칸 하나에 글 칸을 연다. 이미 열려 있으면 자판은 그대로 두고 옮겨 간다 */
    private fun openBox(mode: String, o: JSONObject, text: String, selA: Int, selB: Int) {
        val host = pageView.parent as? android.widget.FrameLayout ?: return
        val old = pe
        pageView.removeCallbacks(previewRun)
        previewApplied = false; previewDirty = false; onPage = null
        pe = null
        clear()
        peMode = mode; peTarget = o; peOrig = text; peParas = emptyList(); peFmt = JSONObject(); pend.clear()
        val first = item(if (mode == "cell") o.optString("look") else o.optString("id"))
        val size = o.optDouble("size")
        val b = if (mode == "cell") arr4(o, "box")!! else floatArrayOf(o.optDouble("x").toFloat(), o.optDouble("top").toFloat(), o.optDouble("x1").toFloat(), o.optDouble("bottom").toFloat())
        val back = pageView.paperAt(RectF(b[0], b[1], b[2], b[3]))
        val e = PeEdit(a).apply {
            paper = back
            cover = { coverRects(this) }
            from = { firstChanged(this) }
            ink = colorOf(if (mode == "cell") o else first)
            includeFontPadding = false
            if (android.os.Build.VERSION.SDK_INT >= 28) isFallbackLineSpacing = false
            setPadding(0, 0, 0, 0)
            minWidth = 0; minimumWidth = 0
            typeface = faceFor(fonts.optJSONObject((if (mode == "cell") o else first)?.optString("font") ?: "") ?: first ?: o)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            setHorizontallyScrolling(false)
            setText(styled(text, o.optJSONArray("runs"), size, o.optJSONArray("gaps")))
            contentDescription = if (mode == "cell") "표의 칸" else "글 줄"
            setOnKeyListener { _, code, ev ->   // 자판을 붙여 쓸 때: 탭 = 다음 칸
                if (ev.isCtrlPressed && (code == android.view.KeyEvent.KEYCODE_Z || code == android.view.KeyEvent.KEYCODE_Y)) {
                    if (ev.action == android.view.KeyEvent.ACTION_DOWN) { if (code == android.view.KeyEvent.KEYCODE_Y || ev.isShiftPressed) redo() else undo() }
                    true
                } else if (code == android.view.KeyEvent.KEYCODE_TAB && mode == "cell") { if (ev.action == android.view.KeyEvent.ACTION_DOWN) nextCell(); true } else false
            }
            addTextChangedListener(object : android.text.TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, af: Int) {}
                override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) { if (!widening) typed(st, b, c) }
                override fun afterTextChanged(s: android.text.Editable) {
                    if (widening) return
                    usePend(s)
                    if (peMode == "para") applyIndent(s) else if (peMode == "line") post { widen() }
                    mark(true)
                    schedulePreview()
                }
            })
            onCursor = { refreshFmt() }
            onObj = { k -> mathOf(k)?.let { tapMath(it); true } ?: false }
        }
        host.clipChildren = false      // 고친 글이 줄을 바꾸면 쪽에는 글 칸 밖에도 이 글이 놓인다: 거기까지 덮어야 옛 글자가 두 번 보이지 않는다(1063)
        pe = e
        host.addView(e, android.widget.FrameLayout.LayoutParams(android.widget.FrameLayout.LayoutParams.WRAP_CONTENT, android.widget.FrameLayout.LayoutParams.WRAP_CONTENT))
        layoutPara()
        pageView.onViewChanged = { layoutPara() }
        val n = e.text.length
        e.setSelection(selA.coerceIn(0, n), selB.coerceIn(0, n))
        e.requestFocus()
        if (mode == "cell" && o.optString("kind") == "cell") pageView.guides = tableGuides(o.optString("table"))
        // 옛 칸은 숨겨 두고 한 박자 뒤에 치운다. 바로 떼면 새 칸이 입력 대상이 되기 전이라 자판이 닫힌다
        if (old != null) { old.visibility = View.GONE; e.post { host.removeView(old) } }
        keyboard(e)
        buildBar()
        barStart()
        startHistory()
    }

    private var widening = false

    /** 미리 보기로 쪽에 다시 그려진 글의 줄들(쪽 좌표). 없으면 쪽에는 고치기 전의 글이 있다 */
    private var onPage: List<RectF>? = null

    /** 지금 글 칸의 줄들이 쪽에서 차지하는 자리 */
    private fun rowsOnPage(): List<RectF> {
        val e = pe as? PeEdit ?: return emptyList()
        val x = e.left + e.translationX; val y = e.top + e.translationY
        return e.pieces().map {
            val p = pageView.toPagePoint(x + it.left, y + it.top); val q = pageView.toPagePoint(x + it.right, y + it.bottom)
            RectF(p[0], p[1], q[0], q[1])
        }
    }

    /** 미리 보기를 다시 그린 쪽에서 이 글이 실제로 놓인 자리. 엔진과 글 칸은 줄을 바꾸는 자리가 다를 수 있어,
     *  글 칸의 줄로 짐작하면 옛 글자가 남는다(1062). 이 글의 조각과, 고치면서 새로 생긴 조각을 쪽의 목록에서 찾는다 */
    private fun drawnOnPage(f: File, mine: Set<String>, known: Set<String>): List<RectF>? = try {
        val o = JSONObject(f.readText())
        val out = ArrayList<RectF>()
        fun put(b: JSONArray?) { if (b != null && b.length() == 4) out += RectF(b.optDouble(0).toFloat(), b.optDouble(1).toFloat(), b.optDouble(2).toFloat(), b.optDouble(3).toFloat()) }
        val its = o.getJSONArray("items")
        for (i in 0 until its.length()) its.getJSONObject(i).let { t ->
            val id = t.optString("id")
            if (id in mine || (id !in known && t.optString("kind") == "text")) put(t.optJSONArray("bbox"))
        }
        o.optJSONObject("inl")?.let { q -> for (k in mine) q.optJSONObject(k)?.let { put(it.optJSONArray("bbox")) } }
        out
    } catch (_: Exception) { null }

    /** 쪽과 달라진 첫 줄. 줄이 바뀌는 자리까지 쪽과 같은 윗줄만 건너뛴다 */
    private fun firstChanged(e: PeEdit): Int {
        val l = e.layout ?: return 0
        if (peMode != "para" || peParas.size != 1) return 0
        val t = e.text; val n = minOf(t.length, peOrig.length)
        var c = 0
        while (c < n && t[c] == peOrig[c]) c++
        for (s in t.getSpans(0, t.length, FmtSpan::class.java)) c = minOf(c, t.getSpanStart(s))
        // 쪽에서 줄이 시작하는 글자들: 조각이 왼쪽으로 되돌아가면 새 줄이다
        val rs = peParas[0].optJSONArray("runs") ?: return 0
        val at = arrayListOf(0); var x = Float.NEGATIVE_INFINITY
        for (i in 0 until rs.length()) {
            val r = rs.getJSONArray(i); val o = inl.optJSONObject(r.getString(2)) ?: item(r.getString(2)) ?: return 0
            val x0 = arr4(o, "bbox")?.get(0) ?: return 0
            if (x0 < x) at += r.getInt(0)
            x = x0
        }
        val end = l.getLineForOffset(c)
        for (k in 1..end) {
            val a = l.getLineStart(k); val b = at.getOrNull(k) ?: return k - 1
            if (a != b && peOrig.substring(minOf(a, b), minOf(maxOf(a, b), peOrig.length)).isNotBlank()) return k - 1
        }
        return end
    }

    /** 글 칸이 종이색으로 덮을 자리(글 칸 좌표): 쪽에 그려져 있는 이 글의 자리만 */
    private fun coverRects(e: PeEdit): List<RectF> {
        val pad = 2.5f
        val was = onPage ?: ArrayList<RectF>().apply {
            for (o in if (peMode == "line") listOf(peTarget) else peParas) o.optJSONArray("ids")?.let { ids ->
                for (i in 0 until ids.length()) arr4(inl.optJSONObject(ids.getString(i)) ?: item(ids.getString(i)) ?: continue, "bbox")?.let { add(RectF(it[0], it[1], it[2], it[3])) }
            }
        }
        if (was.isEmpty()) return listOf(RectF(0f, 0f, e.width.toFloat(), e.height.toFloat()))     // 표의 칸
        return was.map { r ->
            pageView.pageToView(RectF(r.left - pad, r.top - pad, r.right + pad, r.bottom + pad)).apply { offset(-e.left - e.translationX, -e.top - e.translationY) }
        }
    }

    /** 고친 것이 생기면 그때부터 쪽의 글을 덮고 새 글을 보인다. 그 전에는 쪽이 그대로 보인다 */
    private fun alive() {
        val e = pe as? PeEdit ?: return
        if (!e.live && dirty(e.text.toString().replace("\r", ""))) e.live = true
        else e.invalidate()
    }

    /** 줄 하나를 고치다 글상자의 끝을 넘으면(또는 줄을 바꾸면) 그 문단 전체로 글 칸을 넓힌다: 뒤의 글까지 워드처럼 이어서 줄이 바뀐다.
     *  글 칸을 새로 만들면 치고 있던 한글이 끊기므로 같은 칸에 앞뒤 글을 넣고, 글자를 조합하는 동안에는 기다린다(1062) */
    private fun widen() {
        val e = pe ?: return
        if (peMode != "line" || busy) return
        val p = paraOfLine(peTarget.optString("id")) ?: return
        if (p.optInt("lines") < 2) return
        if (peOrig.trimStart().firstOrNull()?.let { it in '①'..'⑳' } == true && p.optString("text").count { it in '①'..'⑳' } > 1) return    // 선지는 하나씩 고친다(간격은 엔진이 맞춘다)
        val s = e.text
        if (android.view.inputmethod.BaseInputConnection.getComposingSpanStart(s) >= 0) return
        if ('\n' !in s && android.text.Layout.getDesiredWidth(s, e.paint) <= e.maxWidth) return
        val ids = peTarget.optJSONArray("ids") ?: return
        val mine = (0 until ids.length()).map { ids.getString(it) }.toSet()
        val rs = p.optJSONArray("runs") ?: return
        var from = Int.MAX_VALUE; var to = -1
        for (i in 0 until rs.length()) rs.getJSONArray(i).let { if (it.getString(2) in mine) { from = minOf(from, it.getInt(0)); to = maxOf(to, it.getInt(1)) } }
        val full = p.optString("text")
        if (to < 0 || to > full.length) return
        val part = full.substring(from, to)
        if (part.trim() != peOrig.trim()) return
        from += part.indexOf(peOrig.trim()) - peOrig.indexOf(peOrig.trim()); to = from + peOrig.length     // 줄 사이의 빈칸이 어느 줄에 붙어 있든(1062)
        if (from < 0 || to > full.length) return
        val all = styled(full, rs, p.optDouble("size"), p.optJSONArray("gaps"))
        val at = e.selectionStart; val end = e.selectionEnd
        val keep = s.getSpans(0, s.length, android.text.style.CharacterStyle::class.java).map { intArrayOf(s.getSpanStart(it), s.getSpanEnd(it)) to it }
        widening = true
        try {
            peMode = "para"; peParas = listOf(p); peOrig = full; peRuns = rs; peTarget = JSONObject()
            e.minWidth = 0; e.maxWidth = Int.MAX_VALUE; e.letterSpacing = 0f
            s.append(all.subSequence(to, full.length))
            s.insert(0, all.subSequence(0, from))
            for ((r, sp) in keep) s.setSpan(sp, r[0] + from, r[1] + from, android.text.Spanned.SPAN_EXCLUSIVE_INCLUSIVE)
            e.setSelection((at + from).coerceIn(0, s.length), (end + from).coerceIn(0, s.length))
            // 지나온 모습들도 문단째로 넓혀 둔다: 되돌려도 문단이 줄 하나로 줄지 않게
            val wide = { q: Snap -> Snap(android.text.SpannableStringBuilder(all.subSequence(0, from)).append(q.text).append(all.subSequence(to, full.length)), q.sel + from, q.fmt) }
            past.replaceAll { wide(it) }; future.replaceAll { wide(it) }
            now = snap(e)
        } finally { widening = false }
        layoutPara()
        buildBar()
        schedulePreview()
    }

    /** 자판을 띄운다. 다른 글 칸에서 옮겨 온 때는 옛 칸이 닫히며 자판도 닫힐 수 있어 잠시 뒤 한 번 더 */
    private fun keyboard(e: EditText) {
        reveal = true
        if (!watching) { watching = true; pageView.viewTreeObserver.addOnGlobalLayoutListener(onLayoutChange) }
        val show = Runnable {
            if (pe === e) (a.getSystemService(android.content.Context.INPUT_METHOD_SERVICE) as android.view.inputmethod.InputMethodManager).showSoftInput(e, 0)
        }
        e.post(show); e.postDelayed(show, 250)
    }

    /** 막대를 맨 앞('완료')부터 보이게 */
    private var barKey = ""
    private fun barStart() { (bar.parent as? android.widget.HorizontalScrollView)?.let { it.post { it.scrollTo(0, 0) } } }

    private fun layoutBox(e: EditText) {
        val o = peTarget
        val k = pageView.viewScale()
        val size = o.optDouble("size").toFloat() * k
        e.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, size)
        val lp = e.layoutParams as android.widget.FrameLayout.LayoutParams
        val align = peFmt.optString("align").ifEmpty { o.optString("align", if (peMode == "cell") "center" else "left") }
        e.gravity = (if (peMode == "line" || peFmt.optString("valign").ifEmpty { o.optString("valign") } == "top") Gravity.TOP else Gravity.CENTER_VERTICAL) or when (align) {
            "center" -> Gravity.CENTER_HORIZONTAL; "right" -> Gravity.END; else -> Gravity.START }
        if (peMode == "cell") {
            val b = arr4(o, "box")!!
            val v = pageView.pageToView(RectF(b[0] + 1, b[1] + 1, b[2] - 1, b[3] - 1))
            val fm = e.paint.fontMetrics
            e.setLineSpacing(maxOf(0f, peFmt.optDouble("pitch", o.optDouble("pitch", 1.35)).toFloat() * size - (fm.descent - fm.ascent)), 1f)
            val pad = (minOf(maxOf(3f, 0.3f * size / k), 0.12f * (b[2] - b[0])) * k).toInt()
            val left = if (align == "left" && !peFmt.has("align")) maxOf(pad, (o.optDouble("left") * k).toInt()).coerceAtMost((0.3f * v.width()).toInt()) else pad
            e.setPadding(left, 0, pad, 0)
            lp.width = v.width().toInt().coerceAtLeast(Ui.dpi(a, 24))
            lp.leftMargin = v.left.toInt(); lp.topMargin = v.top.toInt()
            e.minHeight = v.height().toInt()
        } else {
            val v = pageView.pageToView(RectF(o.optDouble("x").toFloat(), o.optDouble("top").toFloat(), o.optDouble("x1").toFloat(), o.optDouble("bottom").toFloat()))
            var wide = v.width()
            // 쪽에 그려진 너비와 똑같아지게 글자 사이를 조금 맞춘다(띄어쓰기가 넓은 줄)
            if (o.has("gaps")) {
                val w = android.text.Layout.getDesiredWidth(styled(peOrig, o.optJSONArray("runs"), o.optDouble("size"), o.optJSONArray("gaps")), e.paint)
                wide = maxOf(wide, w)
            } else if (peOrig.length > 1) {
                e.letterSpacing = 0f
                val w = android.text.Layout.getDesiredWidth(styled(peOrig, o.optJSONArray("runs"), o.optDouble("size")), e.paint)
                e.letterSpacing = ((v.width() - w) / (peOrig.length * size)).coerceIn(-0.06f, 0.12f)
                wide = maxOf(wide, w + e.letterSpacing * peOrig.length * size)
            }
            var asc = -e.paint.fontMetrics.ascent
            for (sp in e.text.getSpans(0, e.text.length, ObjSpan::class.java)) {
                val m = android.graphics.Paint.FontMetricsInt(); sp.getSize(e.paint, null, 0, 0, m); asc = maxOf(asc, -m.ascent.toFloat())
            }
            for (sp in e.text.getSpans(0, e.text.length, RunSpan::class.java)) {
                val p = android.text.TextPaint(e.paint); sp.updateMeasureState(p)
                asc = maxOf(asc, -p.fontMetrics.ascent)
            }
            val y = pageView.pageToView(RectF(0f, 0f, 0f, o.optDouble("baseline").toFloat())).bottom
            val room = ((o.optDouble("right") - o.optDouble("x")) * k).toFloat()
            e.minWidth = (if (align == "left") wide else maxOf(wide, room)).toInt() + Ui.dpi(a, 3)
            // 글상자의 끝에서 저절로 줄이 바뀐다(문단이 여러 줄이면 widen이 문단째로 넓힌다)
            e.maxWidth = maxOf(e.minWidth, room.toInt() + Ui.dpi(a, 3))
            val fm = e.paint.fontMetrics
            val pitch = (paraOfLine(o.optString("id"))?.optDouble("pitch")?.takeIf { it > 0 }?.toFloat()?.times(k)) ?: (1.5f * size)
            e.setLineSpacing(maxOf(0f, pitch - (fm.descent - fm.ascent)), 1f)
            lp.leftMargin = v.left.toInt(); e.translationX = v.left - lp.leftMargin
            lp.topMargin = (y - asc).toInt(); (e as? PeEdit)?.baseAt = y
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
        if (readOnly) return
        if (!active) return
        if (pe != null) return   // 첫 번째 톡에 이미 커서가 놓였다
        val t = textAt(x, y) ?: run {
            val c = cellAt(x, y)
            if (c != null && !c.optBoolean("math") && !c.optBoolean("flow")) switchTo("cell", c, c.optString("text").length)
            else if (pixelHit(x, y) == null) insertSheet(x, y, null) else tap(x, y)   // 빈 곳을 두 번 톡: 넣기
            return
        }
        if (sel?.optString("kind") == "cells") cellAt(x, y)?.takeIf { !it.optBoolean("flow") }?.let { switchTo("cell", it, it.optString("text").length); return }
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
        busy = true; applied = null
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
        peMode = "para"; onPage = null
        peParas = ps
        peFmt = JSONObject(); pend.clear(); peTarget = JSONObject()
        peOrig = ps.joinToString("\n") { it.optString("text") }
        val p0 = ps[0]
        val runs = JSONArray()   // 문단 여럿이면 글자 자리를 이어서
        var off = 0
        val gaps = JSONArray()
        for (p in ps) {
            p.optJSONArray("gaps")?.let { r -> for (i in 0 until r.length()) r.getJSONArray(i).let { q -> gaps.put(JSONArray().put(q.getInt(0) + off).put(q.getDouble(1))) } }
            p.optJSONArray("runs")?.let { r -> for (i in 0 until r.length()) r.getJSONArray(i).let { q -> runs.put(JSONArray().put(q.getInt(0) + off).put(q.getInt(1) + off).put(q.getString(2))) } }
            off += p.optString("text").length + 1
        }
        peRuns = runs
        val back = p0.optJSONArray("bbox")?.let { pageView.paperAt(RectF(it.optDouble(0).toFloat(), it.optDouble(1).toFloat(), it.optDouble(2).toFloat(), it.optDouble(3).toFloat())) } ?: Color.WHITE
        val e = PeEdit(a).apply {
            setText(styled(peOrig, runs, p0.optDouble("size"), gaps))
            paper = back
            cover = { coverRects(this) }
            from = { firstChanged(this) }
            ink = colorOf(p0)
            includeFontPadding = false
            setPadding(0, 0, 0, 0)
            gravity = Gravity.TOP or Gravity.START
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            setHorizontallyScrolling(false)
            typeface = faceFor(p0)
            addTextChangedListener(object : android.text.TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, af: Int) {}
                override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) { typed(st, b, c) }
                override fun afterTextChanged(s: android.text.Editable) { usePend(s); applyIndent(s); mark(true); schedulePreview() }
            })
            onCursor = { refreshFmt() }
            onObj = { k -> mathOf(k)?.let { tapMath(it); true } ?: false }
        }
        host.clipChildren = false      // 고친 글이 줄을 바꾸면 쪽에는 글 칸 밖에도 이 글이 놓인다: 거기까지 덮어야 옛 글자가 두 번 보이지 않는다(1063)
        pe = e
        host.addView(e, android.widget.FrameLayout.LayoutParams(10, android.widget.FrameLayout.LayoutParams.WRAP_CONTENT))
        layoutPara()
        pageView.onViewChanged = { layoutPara() }
        applyIndent(e.text)
        val n = e.text.length
        e.setSelection(selA.coerceIn(0, n), selB.coerceIn(0, n))
        e.requestFocus()
        keyboard(e)
        buildBar()
        barStart()
        startHistory()
    }

    /** 첫 줄 들여쓰기·내어쓰기: 모든 문단의 첫 줄은 x_first, 나머지 줄은 x_rest에서 시작 */
    private fun applyIndent(s: android.text.Editable) {
        val p0 = peParas.firstOrNull() ?: return
        for (sp in s.getSpans(0, s.length, android.text.style.LeadingMarginSpan.Standard::class.java)) s.removeSpan(sp)
        val k = pageView.viewScale()
        val (xf, xr) = paraX(p0)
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
        val (xf, xr) = paraX(p0)
        val x0 = minOf(xf, xr)
        val align = peFmt.optString("align").ifEmpty { p0.optString("align") }
        e.gravity = Gravity.TOP or when (align) { "center" -> Gravity.CENTER_HORIZONTAL; "right" -> Gravity.END; else -> Gravity.START }
        if (android.os.Build.VERSION.SDK_INT >= 26) e.justificationMode = if (align == "both") android.text.Layout.JUSTIFICATION_MODE_INTER_WORD else android.text.Layout.JUSTIFICATION_MODE_NONE
        val right = p0.optDouble("right").toFloat()
        val size = p0.optDouble("size").toFloat()
        e.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, size * k)
        val fm = e.paint.fontMetrics
        val pitch = (if (peFmt.has("pitch")) peFmt.optDouble("pitch").toFloat() * size else p0.optDouble("pitch").toFloat()) * k
        e.setLineSpacing(maxOf(0f, pitch - (fm.descent - fm.ascent)), 1f)
        // 아래 끝: 고칠 문단들 가운데 가장 아래(옛 글이 비치지 않게 적어도 그만큼은 덮는다)
        var bottom = 0f
        for (p in peParas) p.optJSONArray("bbox")?.let { bottom = maxOf(bottom, it.optDouble(3).toFloat()) }
        val tl = pageView.pageToView(RectF(x0, p0.optDouble("baseline").toFloat(), right + size * 0.4f, bottom))
        val lp = e.layoutParams as android.widget.FrameLayout.LayoutParams
        lp.width = tl.width().toInt().coerceAtLeast(Ui.dpi(a, 40))
        lp.leftMargin = tl.left.toInt(); e.translationX = tl.left - lp.leftMargin
        val top = tl.top + fm.ascent
        lp.topMargin = top.toInt(); (e as? PeEdit)?.baseAt = tl.top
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
        alive()
        reveal = true; pe?.post { placeBar() }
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
        if (!dirty(txt) && !previewApplied) return
        val list = JSONArray().apply {
            edits.forEach { put(it) }
            if (dirty(txt)) put(opFor(txt).put("v", 59))
        }
        previewing = true
        previewApplied = dirty(txt)
        val shown = previewApplied
        val guess = if (shown) rowsOnPage() else null
        val mine = HashSet<String>()
        for (o in if (peMode == "para") peParas else listOf(peTarget)) o.optJSONArray("ids")?.let { q -> for (i in 0 until q.length()) mine += q.getString(i) }
        val known = items.mapTo(HashSet()) { it.optString("id") }
        val index = indexFile()
        val my = seq
        val key = list.toString()
        flying = key
        val st = steps; val ok = openKey
        Engine.background({
            val r = st?.apply(list, key, ok) ?: Pipeline.applyEdits(a, p.dir(d), list)
            r to if (shown && mine.isNotEmpty() && index != null) drawnOnPage(index, mine, known) else null
        }) { (r, q) ->
            val rows = if (shown) q?.takeIf { it.isNotEmpty() } ?: guess else null
            previewing = false; flying = null
            if (page === p) applied = if (r.optBoolean("ok")) key to r else null
            afterFlight?.let { afterFlight = null; it() }
            if (page !== p || my != seq) return@background   // 그 사이 확정된 작업이 있으면 그쪽 그림이 맞다
            if (pe != null) { pageView.reload(); onPage = rows; pe?.invalidate() }
            if (previewDirty && pe != null) { previewDirty = false; schedulePreview() }
        }
    }

    /** 화면 아래쪽 줄을 고치면 자판이 화면째 밀어 올려 맨 위의 막대(완료·취소)가 안 보인다 → 그럴 때만 막대를 고치는 줄 바로 위로 */
    private fun placeBar() {
        val host = pageView.parent as? View ?: return
        var v: View = bar
        while (v.parent !== host) v = v.parent as? View ?: return
        val e = pe
        if (e == null) { v.translationY = 0f; pageView.give(0f); return }
        val floor = keyboardTop(host) - Ui.dpi(a, 8)
        if (floor != lastFloor) { lastFloor = floor; reveal = true }
        v.translationY = (floor - v.height - v.top).toFloat()
        pageView.give(maxOf(0f, (pageView.bottom - (floor - v.height)).toFloat()))
        val l = e.layout
        if (!reveal || l == null) return
        reveal = false
        // 글자를 넣는 줄이 막대 위로 보이게 쪽을 옮긴다
        val n = l.getLineForOffset(maxOf(0, e.selectionEnd))
        val y0 = e.top + e.translationY + e.totalPaddingTop; val gap = Ui.dp(a, 14f)
        val low = y0 + l.getLineBottom(n) + gap - (floor - v.height); val high = gap - (y0 + l.getLineTop(n))
        if (low > 0) pageView.nudge(-low) else if (high > 0) pageView.nudge(high)
    }

    private var lastFloor = -1
    private var reveal = false

    /** 자판의 위 끝(자판이 없으면 [host]의 아래 끝), host의 좌표로 */
    private fun keyboardTop(host: View): Int {
        val root = host.rootView
        val at = IntArray(2); host.getLocationOnScreen(at)
        val r = android.graphics.Rect(); root.getWindowVisibleDisplayFrame(r)
        var y = r.bottom - at[1]
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            val ime = root.rootWindowInsets?.getInsets(android.view.WindowInsets.Type.ime())?.bottom ?: 0
            val o = IntArray(2); root.getLocationOnScreen(o)
            if (ime > 0) y = minOf(y, o[1] + root.height - ime - at[1])
        }
        return y.coerceIn(host.height / 4, host.height)
    }

    private val onLayoutChange = android.view.ViewTreeObserver.OnGlobalLayoutListener { if (pe != null) placeBar() }
    private var watching = false

    /** 닫기 전에 지금 보이는 고친 글을 쪽 위에 붙들어 둔다: 저장이 끝날 때까지 옛 글로 돌아가 보이지 않게(1063) */
    private fun keepShown(seq: Int) {
        val e = pe as? PeEdit ?: return
        if (!e.live || e.width <= 0) return
        try {
            val u = RectF(0f, 0f, e.width.toFloat(), e.height.toFloat())
            for (r in e.cover()) u.union(r)
            for (r in e.pieces()) u.union(r)
            val x = e.left + e.translationX; val y = e.top + e.translationY
            u.offset(x, y)
            if (!u.intersect(0f, 0f, pageView.width.toFloat(), pageView.height.toFloat()) || u.width() < 2 || u.height() < 2) return
            val l = kotlin.math.floor(u.left); val t = kotlin.math.floor(u.top)
            val b = android.graphics.Bitmap.createBitmap((u.right - l).toInt() + 1, (u.bottom - t).toInt() + 1, android.graphics.Bitmap.Config.ARGB_8888)
            e.isCursorVisible = false
            e.setSelection(e.text.length)
            e.draw(android.graphics.Canvas(b).apply { translate(x - l, y - t) })
            val p = pageView.toPagePoint(l, t); val q = pageView.toPagePoint(l + b.width, t + b.height)
            pageView.hold(b, RectF(p[0], p[1], q[0], q[1]), seq)
        } catch (_: Throwable) {}
    }

    private fun closePara() {
        pageView.removeCallbacks(previewRun)
        val e = pe ?: return
        (a.getSystemService(android.content.Context.INPUT_METHOD_SERVICE) as android.view.inputmethod.InputMethodManager)
            .hideSoftInputFromWindow(e.windowToken, 0)
        (e.parent as? android.view.ViewGroup)?.removeView(e)
        pe = null
        pageView.guides = emptyList()
        placeBar()
        pageView.onViewChanged = null
    }

    /** 문단 고치기 끝: apply면 바뀐 글을 엔진에 보낸다 */
    fun finishPara(apply: Boolean) {
        val e = pe ?: return
        val txt = e.text.toString().replace("\r", "")
        val op = if (apply && dirty(txt)) opFor(txt) else null
        val shown = previewApplied
        previewDirty = false
        if (op != null) keepShown(seq + 1)
        previewApplied = false; onPage = null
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
        if (!groupMode || inside.isNotEmpty() && s.optString("obj") == inside) return mateSel(s) ?: s
        return objSel(s.optString("obj")) ?: parentOf(s) ?: mateSel(s) ?: s
    }

    private fun members(s: JSONObject): List<JSONObject> {
        val m = s.optJSONArray("members") ?: return listOf(s)
        return (0 until m.length()).mapNotNull { item(m.getString(it)) }
    }

    /** 고른 것을 품은 바로 위의 묶음(1063, 사용자: "상위 그룹이 있으면 그 상위 그룹 선택"): 조각 → 묶음 → 그림, 글 → 글상자 → 테두리 상자.
     *  어떤 종류의 묶음이든 '지금 고른 것을 모두 품으면서 가장 작은 것'이 한 단계 위다. 없으면 null */
    private fun upper(s: JSONObject): JSONObject? {
        if (s.optString("kind") == "cells") return item(s.optString("id"))
        val kids = HashMap<String, MutableList<String>>()
        for (q in items) q.optString("parent").let { if (it.isNotEmpty()) kids.getOrPut(it) { mutableListOf() }.add(q.optString("id")) }
        fun leaves(o: JSONObject): Set<String> {
            val m = o.optJSONArray("members")
            val ids = if (m != null) (0 until m.length()).map { m.getString(it) } else listOf(o.optString("id"))
            return ids.flatMap { kids[it] ?: listOf(it) }.toSet()
        }
        val mine = leaves(s)
        val all = ArrayList<JSONObject>()
        for (id in kids.keys) item(id)?.let { all += it }
        for (q in members(s)) mateSel(q)?.let { all += it }
        for (o in objs) objSel(o.optString("id"))?.let { all += it }
        for (b in blocks) {
            all += blockSel(b)
            b.optString("frame").let { if (it.isNotEmpty()) frameSel(it)?.let { f -> all += f } }
        }
        return all.map { it to leaves(it) }.filter { (_, l) -> l.size > mine.size && l.containsAll(mine) }.minByOrNull { it.second.size }?.first
    }

    /** 그래프의 축이면 그 이름(1064: 선으로 읽힌 뒤 axes.py가 축인지, 어느 축인지 알아본다) */
    private fun axisName(s: JSONObject): String? = when ((item(s.optString("id")) ?: s).optString("axis")) {
        "x" -> "그래프 가로축"
        "y" -> "그래프 세로축"
        "y2" -> "오른쪽 세로축"
        "z" -> "그래프의 비스듬한 축"
        else -> null
    }

    private fun goUp() {
        val s = sel ?: return
        val u = upper(s) ?: return
        ra = 0; rb = 0
        groupMode = true; inside = ""
        if (u.optString("kind") == "block") unit = Unit_.BLOCK
        select(u)
    }

    private fun isGroupSel() = sel?.has("members") == true
    private fun isDrawing() = sel?.optString("kind").let { it == "obj" || it == "mates" }

    // 되돌리기(1063, 사용자: "저장되기 전에도 뒤로가기가 활성화되면 좋겠어"): 글을 고치는 중에는 그 안에서 한 걸음씩, 다 되돌리면 앞서 저장한 작업으로.
    // 저장하는 중에도 눌린다 — 엔진은 늘 가장 나중 목록만 적용하므로 기다릴 까닭이 없다.
    private class Snap(val text: android.text.SpannableStringBuilder, val sel: Int, val fmt: String)
    private val past = ArrayList<Snap>()
    private val future = ArrayList<Snap>()
    private var now: Snap? = null
    private var typedLast = 0L
    private var rewinding = false
    var onHistory: (() -> Unit)? = null
    private var undoView: View? = null
    private var redoView: View? = null
    private fun fadeHistory() { undoView?.alpha = if (canUndo()) 1f else 0.35f; redoView?.alpha = if (canRedo()) 1f else 0.35f; onHistory?.invoke() }

    private fun snap(e: EditText) = Snap(android.text.SpannableStringBuilder(e.text).also { android.view.inputmethod.BaseInputConnection.removeComposingSpans(it) },
        maxOf(0, e.selectionEnd), peFmt.toString())

    /** 글 칸을 새로 열었을 때 */
    private fun startHistory() { past.clear(); future.clear(); now = pe?.let { snap(it) }; typedLast = 0L; fadeHistory() }

    /** 글 칸에서 무엇이 바뀐 뒤. 이어서 친 글자는 한 걸음으로 묶는다(잠깐 쉬거나 낱말이 끝나면 새 걸음) */
    private fun mark(typing: Boolean) {
        val e = pe ?: return
        if (rewinding || widening) return
        val was = now ?: return
        val t = android.os.SystemClock.uptimeMillis()
        val more = typing && past.isNotEmpty() && t - typedLast < 900 && (was.sel == 0 || !was.text.getOrElse(was.sel - 1) { 'x' }.isWhitespace())
        if (!more) { past.add(was); if (past.size > 200) past.removeAt(0) }
        now = snap(e); future.clear()
        typedLast = if (typing) t else 0L
        fadeHistory()
    }

    private fun rewind(from: ArrayList<Snap>, to: ArrayList<Snap>) {
        val e = pe ?: return
        val s = from.removeAt(from.size - 1)
        now?.let { to.add(it) }
        now = s; typedLast = 0L; pend.clear()
        rewinding = true
        try {
            peFmt = JSONObject(s.fmt)
            e.setText(android.text.SpannableStringBuilder(s.text))
            e.setSelection(s.sel.coerceIn(0, e.text.length))
        } finally { rewinding = false }
        layoutPara(); schedulePreview(); refreshFmt()
        fadeHistory()
    }

    fun canUndo() = pe != null && past.isNotEmpty() || edits.isNotEmpty()
    fun canRedo() = if (pe != null && past.isNotEmpty()) future.isNotEmpty() else pe != null && future.isNotEmpty() || redo.isNotEmpty()

    fun undo() {
        if (pe != null) {
            if (past.isNotEmpty()) { rewind(past, future); return }
            finishPara(false)
        }
        if (edits.isEmpty()) return
        redo.add(edits.removeAt(edits.size - 1))
        afterCommit = null; pageView.dropHeld()
        commit(null)
    }

    fun redo() {
        if (pe != null) {
            if (future.isNotEmpty()) { rewind(future, past); return }
            if (past.isNotEmpty()) return
            finishPara(false)
        }
        if (redo.isEmpty()) return
        edits.add(redo.removeAt(redo.size - 1))
        afterCommit = null; pageView.dropHeld()
        commit(null)
    }

    // ───────────── 고르기 ─────────────

    fun selected() = sel != null

    fun clear() {
        sel = null
        inside = ""
        pageView.marks = emptyList()
        pageView.marksMovable = false
        pageView.guides = emptyList()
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
            if (groupMode && s.optString("kind") == "part" && (inside.isEmpty() || s.optString("obj") != inside)) parentOf(s) ?: s else s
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

    /** '넣기': 다음에 누르는 곳에 넣는다 */
    fun place() {
        if (!active) return
        if (pe != null) finishPara(true)
        clear(); placing = true
        Ui.toast(a, "넣을 곳을 눌러 주세요")
    }

    // ───────────── 글자 모양·문단 모양(한글처럼) ─────────────
    private var peFmt = JSONObject()          // 고치는 중에 바꾼 문단 모양 {align, valign, pitch, indent, left}
    private var peRuns = JSONArray()
    private val pend = LinkedHashMap<String, Pair<Any?, android.graphics.Typeface?>>()   // 커서만 있을 때 고른 모양: 다음에 치는 글자부터
    private val fmtViews = ArrayList<Pair<View, () -> Boolean>>()
    private var typedAt: IntArray? = null
    private var styleClip: JSONObject? = null  // 모양 복사

    private fun typed(st: Int, before: Int, count: Int) { typedAt = if (count > before) intArrayOf(st, st + count) else null }

    private fun usePend(s: android.text.Editable) {
        val r = typedAt ?: return
        typedAt = null
        if (pend.isEmpty()) return
        val m = LinkedHashMap(pend); pend.clear()
        for ((k, v) in m) Fmt.set(s, r[0], minOf(r[1], s.length), k, v.first, v.second) { pageView.viewScale() }
    }

    /** 모양을 바꿀 글자들: 고른 글자, 없으면 커서가 놓인 낱말 */
    private fun fmtRange(): IntArray? {
        val e = pe ?: return null
        var i = minOf(e.selectionStart, e.selectionEnd).coerceAtLeast(0); var j = maxOf(e.selectionStart, e.selectionEnd)
        val t = e.text
        if (i == j) {
            while (i > 0 && !t[i - 1].isWhitespace()) i--
            while (j < t.length && !t[j].isWhitespace()) j++
        }
        return if (j > i) intArrayOf(i, j) else null
    }

    private fun itemFmt(o: JSONObject, k: String): Any? = when (k) {
        "size" -> o.optDouble("size") / (if (o.optInt("sup") != 0) 0.62 else 1.0)
        "color" -> o.optString("color", "#000000")
        "hl" -> o.optString("hl").takeIf { it.startsWith("#") }
        "sup" -> o.optInt("sup")
        "font" -> o
        else -> o.optBoolean(k)
    }

    private fun baseItem(): JSONObject = when (peMode) {
        "cell" -> item(peTarget.optString("look")) ?: peTarget
        "line" -> item(peTarget.optString("id")) ?: peTarget
        else -> peParas.firstOrNull()?.optJSONArray("ids")?.optString(0)?.let { item(it) } ?: JSONObject()
    }

    private fun curFmt(k: String): Any? {
        val e = pe ?: return null
        if (k in pend) return pend[k]!!.first
        if (e.text.isEmpty()) return itemFmt(baseItem(), k)
        val r = minOf(e.selectionStart, e.selectionEnd); val i = (if (e.selectionStart != e.selectionEnd) r else r - 1).coerceIn(0, e.text.length - 1)
        Fmt.at(e.text, k, i)?.let { return if (k == "font") JSONObject().put("font", (it.value as JSONObject).optString("font")).put("family", (it.value).optString("font")) else it.value }
        return itemFmt(e.text.getSpans(i, i + 1, RunSpan::class.java).lastOrNull()?.o ?: baseItem(), k)
    }

    private fun putFmt(k: String, v: Any?, face: android.graphics.Typeface?) {
        val e = pe ?: return
        val r = fmtRange()
        if (r == null) pend[k] = v to face
        else { Fmt.set(e.text, r[0], r[1], k, v, face) { pageView.viewScale() }; e.requestLayout(); mark(false); schedulePreview() }
        refreshFmt()
    }

    private fun refreshFmt() { for ((v, on) in fmtViews) { Ui.setActive(v, on()); if (!on() && v is android.widget.Button) plain(v) } }

    /** 고른 글(낱말·줄·글상자·칸)에 바로 입힌다. f: 문단 모양을 적는 일 */
    private fun styleSel(k: String, v: Any?, f: ((JSONObject) -> Unit)?) {
        val s = sel ?: return
        val st = if (k.isEmpty()) null else if (k == "font") v as JSONObject else JSONObject().put(k, v ?: JSONObject.NULL)
        fun fill(o: JSONObject, from: Int, to: Int): JSONObject {
            if (st != null) o.put("styles", JSONArray().put(JSONArray().put(from).put(to).put(st)))
            if (f != null) o.put("fmt", JSONObject().also(f))
            return o
        }
        val ops = JSONArray()
        var keep = s.optString("kind") + ":" + s.optString("id")
        when (s.optString("kind")) {
            "text" -> {
                val l = lineOf(s.optString("id")) ?: return
                val rs = l.optJSONArray("runs") ?: return
                val off = (0 until rs.length()).map { rs.getJSONArray(it) }.firstOrNull { it.getString(2) == s.optString("id") }?.getInt(0) ?: 0
                ops.put(fill(JSONObject().put("op", "line").put("ids", l.getJSONArray("ids")).put("text", l.optString("text")).put("right", l.optDouble("right")), off + ra, off + rb))
                keep = "at:${lastTap[0]},${lastTap[1]}"
            }
            "cells" -> for (c in selCells()) if (c.optString("text").isNotEmpty() || f != null)
                ops.put(fill(JSONObject().put("op", "cell").put("table", c.optString("table")).put("cell", c.optInt("k")).put("text", c.optString("text")), 0, c.optString("text").length))
            else -> {
                val ids = members(s).map { it.optString("id") }.toSet()
                for (p in paras) if ((0 until p.getJSONArray("ids").length()).any { p.getJSONArray("ids").getString(it) in ids })
                    ops.put(fill(JSONObject().put("op", "para").put("ids", p.getJSONArray("ids")).put("text", p.optString("text")), 0, p.optString("text").length))
            }
        }
        if (s.optString("kind") == "cells") { cellKeep = selCells().map { it.optInt("k") } }
        if (ops.length() > 0) commit(JSONObject().put("op", "multi").put("ops", ops).put("sel", keep))
    }

    private val basePt get() = 595.28 / pageW

    /** 글자 모양 단추들. get: 지금 모양, put: 바꾸기, live: 치는 중(자판을 그대로 둔다) */
    private fun fmtBar(get: (String) -> Any?, put: (String, Any?, android.graphics.Typeface?) -> Unit, live: Boolean) {
        fmtViews.clear()
        fun add(v: View) = bar.addView(v, Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
        fun b(label: String, desc: String, k: String, onV: Any?, offV: Any?) {
            val on = { get(k) == onV }
            val v = Fmt.button(a, label, desc, k, on()) { put(k, if (on()) offV else onV, null) }
            fmtViews += v to on
            add(v)
        }
        b("가", "굵게", "bold", true, false)
        b("가", "기울임", "ital", true, false)
        b("가", "밑줄", "ul", true, false)
        b("가", "취소선", "st", true, false)
        bar.addView(Ui.icon(a, R.drawable.ic_format_color_text, "글자 색", 40) { v -> palette(v, false, colorNow(get("color"))) { put("color", hex(it), null) } })
        bar.addView(Ui.icon(a, R.drawable.ic_ink_highlighter, "형광펜", 40) { v -> palette(v, true, colorNow(get("hl")), "없애기" to { put("hl", null, null) }) { put("hl", hex(it), null) } })
        bar.addView(Ui.icon(a, R.drawable.ic_text_fields, "글자 크기", 40) { v -> sizePopup(v, get, put) })
        bar.addView(Ui.icon(a, R.drawable.ic_font_download, "글꼴", 40) { chooseFont(get, put) })
        b("x²", "위 첨자", "sup", 1, 0)
        b("x₂", "아래 첨자", "sup", -1, 0)
        add(Fmt.button(a, if (styleClip == null) "모양 복사" else "모양 붙이기", "글자 모양 복사와 붙이기(길게 누르면 새로 복사)", "clip", false) {
            val c = styleClip
            if (c == null) { copyStyle(get); (it as android.widget.Button).text = "모양 붙이기" }
            else for (k in c.keys()) put(k, if (c.isNull(k)) null else c.get(k), null)
        }.apply { setOnLongClickListener { copyStyle(get); text = "모양 붙이기"; true } })
    }

    private fun copyStyle(get: (String) -> Any?) {
        styleClip = JSONObject().apply { for (k in listOf("bold", "ital", "ul", "st", "hl", "color", "size")) put(k, get(k) ?: JSONObject.NULL) }
        Ui.toast(a, "글자 모양을 복사했어요. 다른 글을 고르고 '모양 붙이기'를 누르세요")
    }

    private fun hex(c: Int) = String.format("#%06X", c and 0xFFFFFF)
    private fun colorNow(v: Any?): Int? = try { (v as? String)?.let { Color.parseColor(it) } } catch (_: Exception) { null }

    private fun palette(anchor: View, hl: Boolean, cur: Int?, extra: Pair<String, () -> Unit>? = null, pick: (Int) -> Unit) {
        val box = android.widget.FrameLayout(a)
        var pw: android.widget.PopupWindow? = null
        fun build() {
            box.removeAllViews()
            val col = Ui.col(a)
            extra?.let { (t, f) -> col.addView(Ui.chip(a, t, false) { pw?.dismiss(); f() }, Ui.lp().apply { bottomMargin = Ui.dpi(a, 6) }) }
            col.addView(PenBox.palette(a, hl, cur, { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }) { pw?.dismiss(); pick(it) }, Ui.lp())   // 너비는 내용대로(기본값이면 위 단추 너비로 줄어든다)
            box.addView(col)
        }
        build()
        pw = Ui.popup(anchor, box, focus = pe == null)
    }

    /** 작은 창에 단추들을 늘어놓는다. 줄마다 (이름, 할 일) */
    private fun menu(anchor: View, rows: List<Pair<String?, List<Pair<String, () -> Unit>>>>, close: Boolean = true) {
        var pw: android.widget.PopupWindow? = null
        val col = Ui.col(a)
        for ((name, its) in rows) {
            if (name != null) col.addView(Ui.text(a, name, 12f, Ui.DIM).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 6), 0, Ui.dpi(a, 4)) })
            col.addView(Ui.row(a).apply { for ((t, f) in its) addView(Ui.chip(a, t, false) { if (close) pw?.dismiss(); f() }.apply { isFocusable = false }, Ui.lp().apply { marginEnd = Ui.dpi(a, 6); bottomMargin = Ui.dpi(a, 4) }) })
        }
        pw = Ui.popup(anchor, col, focus = pe == null)
    }

    private fun sizePopup(anchor: View, get: (String) -> Any?, put: (String, Any?, android.graphics.Typeface?) -> Unit) {
        val start = ((get("size") as? Number)?.toDouble() ?: 20.0) * basePt
        var pt = Math.round(start * 2) / 2.0
        val now = Ui.text(a, "", 18f, bold = true).apply { gravity = Gravity.CENTER; minWidth = Ui.dpi(a, 84) }
        fun set(v: Double, go: Boolean) { pt = v.coerceIn(3.0, 120.0); now.text = (if (pt % 1.0 == 0.0) pt.toInt().toString() else pt.toString()) + "pt"; if (go) put("size", Math.round(pt / basePt * 100) / 100.0, null) }
        set(pt, false)
        val col = Ui.col(a)
        col.addView(Ui.row(a, Gravity.CENTER).apply {
            addView(Ui.icon(a, R.drawable.ic_text_decrease, "작게") { set(Math.ceil(pt) - 1, true) })
            addView(now)
            addView(Ui.icon(a, R.drawable.ic_text_increase, "크게") { set(Math.floor(pt) + 1, true) })
        })
        for (r in listOf(listOf(8, 9, 10, 11, 12), listOf(14, 16, 18, 20, 24), listOf(28, 32, 36, 48, 60)))
            col.addView(Ui.row(a).apply { for (v in r) addView(Ui.chip(a, "$v", false) { set(v.toDouble(), true) }.apply { minWidth = Ui.dpi(a, 46) }, Ui.lp(margin = Ui.dpi(a, 2))) })
        Ui.popup(anchor, col, focus = pe == null)
    }

    private fun chooseFont(get: (String) -> Any?, put: (String, Any?, android.graphics.Typeface?) -> Unit) = pickFont(get("font") as? JSONObject ?: JSONObject()) { o ->
        val fam = o.optString("family"); val w = o.optInt("weight", 400)
        val face = (0 until (families?.length() ?: 0)).map { families!!.getJSONArray(it) }.firstOrNull { it.getString(0) == fam }?.let { familyFace(it, w) }
        put("font", JSONObject().put("font", fam).put("weight", w), face)
    }

    private fun paraX(p0: JSONObject): Pair<Float, Float> {
        var xf = p0.optDouble("x_first").toFloat(); var xr = p0.optDouble("x_rest").toFloat()
        if (peFmt.has("indent")) xf = xr + peFmt.optDouble("indent").toFloat()
        val d = peFmt.optDouble("left", 0.0).toFloat(); xf += d; xr += d
        return xf to xr
    }

    private fun curPara(k: String): Any? {
        if (peFmt.has(k)) return peFmt.opt(k)
        val o = if (peMode == "para") peParas.firstOrNull() else if (peMode == "line") paraOfLine(peTarget.optString("id")) ?: peTarget else peTarget
        return paraVal(o ?: return null, k, peMode == "cell")
    }

    private fun paraVal(o: JSONObject, k: String, cell: Boolean): Any? = when (k) {
        "pitch" -> if (cell) o.optDouble("pitch", 1.35) else if (o.has("pitch")) o.optDouble("pitch") / o.optDouble("size", 1.0) else 1.6
        "indent" -> o.optDouble("x_first", 0.0) - o.optDouble("x_rest", 0.0)
        "size" -> o.optDouble("size", 20.0)
        "left" -> 0.0
        else -> o.optString(k)
    }

    private fun selPara(): JSONObject? {
        val s = sel ?: return null
        if (s.optString("kind") == "cells") return selCells().firstOrNull()
        val ids = members(s).map { it.optString("id") }.toSet()
        val p = paras.firstOrNull { p -> (0 until p.getJSONArray("ids").length()).any { p.getJSONArray("ids").getString(it) in ids } } ?: return null
        return JSONObject().apply { for (k in listOf("align", "pitch", "indent", "size", "left")) put(k, paraVal(p, k, false)) }
    }

    private fun putPara(f: (JSONObject) -> Unit) {
        if (peMode == "line") {   // 줄 하나를 고치는 중이면 문단째로 넓혀서
            val id = peTarget.optString("id")
            val p = paraOfLine(id)
            if (p != null && p.optInt("lines") > 1) {
                val at = offsetIn(p, id, pe?.selectionStart ?: 0)
                thenDo { paraOfLine(id)?.let { q -> openParas(listOf(q), at, at); f(peFmt); mark(false); layoutPara(); schedulePreview() } }
                return
            }
        }
        f(peFmt); mark(false); layoutPara(); schedulePreview()
    }

    private fun paraPopup(anchor: View, cell: Boolean, get: (String) -> Any?, put: ((JSONObject) -> Unit) -> Unit) {
        val em = (get("size") as? Number)?.toDouble() ?: 20.0
        var pitch = (get("pitch") as? Number)?.toDouble() ?: 1.6
        var ind = (get("indent") as? Number)?.toDouble() ?: 0.0
        var left = (get("left") as? Number)?.toDouble() ?: 0.0
        val col = Ui.col(a)
        fun head(t: String) = col.addView(Ui.text(a, t, 12f, Ui.DIM).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 6), 0, Ui.dpi(a, 4)) })
        fun one(its: List<Pair<String, String>>, k: String) {
            var cur = get(k)?.toString() ?: ""
            val vs = ArrayList<View>()
            col.addView(Ui.row(a).apply { for ((v, t) in its) { val c = Ui.chip(a, t, v == cur) { me -> cur = v; vs.forEach { Ui.setActive(it, it === me) }; put { it.put(k, v) } }; vs += c; addView(c, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) }) } })
        }
        fun step(show: () -> String, minus: () -> Unit, plus: () -> Unit) = col.addView(Ui.row(a, Gravity.CENTER_VERTICAL).apply {
            val t = Ui.text(a, show(), 16f, bold = true).apply { gravity = Gravity.CENTER; minWidth = Ui.dpi(a, 96) }
            addView(Ui.chip(a, "−", false) { minus(); t.text = show() }); addView(t); addView(Ui.chip(a, "+", false) { plus(); t.text = show() })
        })
        head("맞춤")
        one(listOf("left" to "왼쪽", "center" to "가운데", "right" to "오른쪽") + if (cell) emptyList() else listOf("both" to "양쪽"), "align")
        if (cell) { head("위아래"); one(listOf("top" to "위", "center" to "가운데", "bottom" to "아래"), "valign") }
        head("줄 간격")
        val setP = { d: Double -> pitch = (Math.round((pitch + d) * 10) / 10.0).coerceIn(0.8, 4.0); put { it.put("pitch", pitch) } }
        step({ "${Math.round(pitch * 100)}%" }, { setP(-0.1) }, { setP(0.1) })
        if (!cell) {
            head("첫 줄")
            val setI = { d: Double -> ind = (Math.round(ind / em * 2) / 2.0 + d).coerceIn(-6.0, 12.0) * em; put { it.put("indent", ind) } }
            step({ val n = Math.round(ind / em * 2) / 2.0; if (n > 0) "들여 ${n}자" else if (n < 0) "내어 ${-n}자" else "그대로" }, { setI(-0.5) }, { setI(0.5) })
            head("왼쪽 여백")
            val setL = { d: Double -> left += d * em; put { it.put("left", left) } }
            step({ val n = Math.round(left / em * 2) / 2.0; if (n == 0.0) "그대로" else "${if (n > 0) "+" else "−"}${Math.abs(n)}자" }, { setL(-1.0) }, { setL(1.0) })
        }
        Ui.popup(anchor, col, focus = pe == null)
    }

    // ───────────── 표 ─────────────
    private var cellPt = floatArrayOf(0f, 0f)       // 표를 바꾼 뒤 다시 고를 자리
    private var cellKeep: List<Int>? = null         // 칸 번호가 그대로인 작업이면 그 번호들
    private var bSw = 0.0016; private var bDash = false; private var bColor = "#000000"
    private var openMade = false

    private fun cellList(t: String) = cells.filter { it.optString("table") == t }
    private fun selCells(): List<JSONObject> {
        val s = sel ?: return emptyList()
        val ks = s.optJSONArray("cells") ?: return emptyList()
        val w = (0 until ks.length()).map { ks.getInt(it) }.toSet()
        return cellList(s.optString("id")).filter { it.optInt("k") in w }
    }

    /** 고른 것이 표면 그 표의 id */
    private fun tableId(s: JSONObject): String {
        if (s.optString("kind") == "text" || s.optString("kind") == "block") return ""
        val ids = listOf(s.optString("id"), s.optString("parent")) + (if (s.has("members")) members(s).map { it.optString("id") } else emptyList())
        return cells.firstOrNull { it.optString("kind") == "cell" && it.optString("table") in ids }?.optString("table") ?: ""
    }
    private fun isTable(s: JSONObject) = tableId(s).isNotEmpty()

    /** 안에 글을 쓸 수 있는 도형이면 그 칸 */
    private fun holder(s: JSONObject): JSONObject? {
        val ids = (if (s.has("members")) members(s).map { it.optString("id") } else listOf(s.optString("id"))) + s.optString("id")
        return cells.filter { it.optString("kind") != "cell" && !it.optBoolean("flow") && it.optString("table") in ids }.singleOrNull()
    }

    private fun selectCells(t: String, ks: List<Int>) {
        val cs = cellList(t).filter { it.optInt("k") in ks }
        if (cs.isEmpty()) { clear(); return }
        val rs = cs.map { arr4(it, "box")!!.let { b -> RectF(b[0], b[1], b[2], b[3]) } }
        val u = RectF(rs[0]); rs.forEach { u.union(it) }
        sel = JSONObject().put("kind", "cells").put("id", t).put("cells", JSONArray(cs.map { it.optInt("k") }))
            .put("bbox", JSONArray().put(u.left.toDouble()).put(u.top.toDouble()).put(u.right.toDouble()).put(u.bottom.toDouble()))
        pageView.marks = rs
        pageView.markCells = android.graphics.Path().also { p ->
            for (r in rs) p.op(android.graphics.Path().apply { addRect(r.left - 1f, r.top - 1f, r.right + 1f, r.bottom + 1f, android.graphics.Path.Direction.CW) }, android.graphics.Path.Op.UNION)
        }
        pageView.marksMovable = false
        pageView.guides = tableGuides(t)
        buildBar()
    }

    private fun toggleCell(c: JSONObject) {
        val ks = selCells().map { it.optInt("k") }
        val k = c.optInt("k")
        selectCells(c.optString("table"), if (k in ks) ks - k else ks + k)
    }

    private fun lines1(v: List<Float>): List<Float> { val o = ArrayList<Float>(); for (x in v.sorted()) if (o.isEmpty() || x - o.last() > 3f) o += x; return o }

    private fun tableGuides(t: String): List<PageView.Guide> {
        val b = cellList(t).map { arr4(it, "box")!! }
        if (b.isEmpty()) return emptyList()
        val xs = lines1(b.flatMap { listOf(it[0], it[2]) }); val ys = lines1(b.flatMap { listOf(it[1], it[3]) })
        return ys.indices.drop(1).map { PageView.Guide(true, it, ys[it], xs.first(), xs.last()) } + xs.indices.map { PageView.Guide(false, it, xs[it], ys.first(), ys.last()) }
    }

    /** 표의 선을 끌었다 */
    fun guided(row: Boolean, i: Int, d: Float) {
        val t = if (pe != null) peTarget.optString("table") else sel?.let { if (it.optString("kind") == "cells") it.optString("id") else tableId(it) } ?: return
        if (sel?.optString("kind") == "cells") cellKeep = selCells().map { it.optInt("k") }
        else { cellKeep = listOf(if (pe != null) peTarget.optInt("k") else 0) }
        val op = JSONObject().put("op", "table").put("id", t).put("do", "size").put("axis", if (row) "row" else "col").put("i", i).put("d", d.toDouble())
        if (pe != null) thenDo { commit(op) } else commit(op)
    }

    private fun tableOp(what: String, same: Boolean = false, fill: (JSONObject) -> Unit = {}) {
        val s = sel ?: return
        val c = selCells()
        if (c.isEmpty()) return
        val b = c.map { arr4(it, "box")!! }.minWith(compareBy({ it[1] }, { it[0] }))
        cellPt = floatArrayOf(b[0] + 4f, b[1] + 4f)
        cellKeep = if (same) c.map { it.optInt("k") } else null
        commit(JSONObject().put("op", "table").put("id", s.optString("id")).put("do", what).put("cells", JSONArray(c.map { it.optInt("k") })).also(fill))
    }

    /** 표의 칸을 고른 때의 막대 */
    private fun cellBar(s: JSONObject) {
        val n = selCells().size
        fun chip(t: String, f: (View) -> Unit) = bar.addView(plain(Ui.chip(a, t, false, f)), Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
        bar.addView(Ui.text(a, "칸 ${n}개", 14f, bold = true).apply { setPadding(Ui.dpi(a, 6), 0, Ui.dpi(a, 10), 0) })
        if (n == 1) chip("글 쓰기") { selCells().firstOrNull()?.let { switchTo("cell", it, it.optString("text").length) } }
        chip("줄") { menu(it, listOf(null to listOf("위에 넣기" to { tableOp("row") { o -> o.put("where", "above") } }, "아래에 넣기" to { tableOp("row") { o -> o.put("where", "below") } }), null to listOf("줄 지우기" to { tableOp("delrow") }, "높이 같게" to { tableOp("even", true) { o -> o.put("axis", "row") } }))) }
        chip("칸") { menu(it, listOf(null to listOf("왼쪽에 넣기" to { tableOp("col") { o -> o.put("where", "left") } }, "오른쪽에 넣기" to { tableOp("col") { o -> o.put("where", "right") } }), null to listOf("칸 지우기" to { tableOp("delcol") }, "너비 같게" to { tableOp("even", true) { o -> o.put("axis", "col") } }))) }
        if (n > 1) chip("합치기") { tableOp("merge") }
        chip("나누기") { v ->
            fun f(r: Int, c: Int) = { tableOp("split") { o -> o.put("rows", r).put("cols", c) } }
            menu(v, listOf(null to listOf("두 칸" to f(1, 2), "세 칸" to f(1, 3), "네 칸" to f(1, 4)), null to listOf("두 줄" to f(2, 1), "세 줄" to f(3, 1), "두 줄 두 칸" to f(2, 2))))
        }
        chip("칸 색") { v -> palette(v, true, null, "색 없애기" to { tableOp("fill", true) }) { c -> tableOp("fill", true) { it.put("color", hex(c)) } } }
        chip("테두리") { borderPopup(it) }
        chip("맞춤") { v -> paraPopup(v, true, { k -> selPara()?.opt(k) }) { f -> styleSel("", null, f) } }
        fmtBar({ k -> selCells().firstOrNull()?.let { itemFmt(item(it.optString("look")) ?: it, k) } }, { k, v, _ -> styleSel(k, v, null) }, false)
        chip("모든 칸") { selectCells(s.optString("id"), cellList(s.optString("id")).map { it.optInt("k") }) }
        chip("표째") { item(s.optString("id"))?.let { t -> ra = 0; rb = 0; val g = groupMode; groupMode = true; select(objSel(t.optString("obj")) ?: t); groupMode = g } }
        chip("내용 지우기") {
            val ops = JSONArray(); for (c in selCells()) if (c.optString("text").isNotEmpty()) ops.put(JSONObject().put("op", "cell").put("table", c.optString("table")).put("cell", c.optInt("k")).put("text", ""))
            cellKeep = selCells().map { it.optInt("k") }
            if (ops.length() > 0) commit(JSONObject().put("op", "multi").put("ops", ops).put("sel", "cells:" + s.optString("id")))
        }
        bar.addView(Ui.icon(a, R.drawable.ic_close, "고르기 해제", 40) { clear() })
    }

    private fun borderPopup(anchor: View) {
        val box = android.widget.FrameLayout(a)
        var pw: android.widget.PopupWindow? = null
        fun build() {
            box.removeAllViews()
            val col = Ui.col(a)
            val r = Ui.row(a)
            for ((v, t) in listOf(0.0009 to "가늘게", 0.0016 to "보통", 0.0032 to "굵게")) r.addView(Ui.chip(a, t, bSw == v) { bSw = v; build() }, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) })
            r.addView(Ui.chip(a, "점선", bDash) { bDash = !bDash; build() }, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) })
            r.addView(Ui.swatch(a, Color.parseColor(bColor), true) { palette(anchor, false, Color.parseColor(bColor)) { bColor = hex(it); if (pw?.isShowing != true) borderPopup(anchor) else build() } }.apply { contentDescription = "선 색" })
            col.addView(r, Ui.lp().apply { bottomMargin = Ui.dpi(a, 8) })
            for (row in listOf(listOf("all" to "모두", "outer" to "바깥", "inner" to "안쪽", "none" to "없음"), listOf("top" to "위", "bottom" to "아래", "left" to "왼쪽", "right" to "오른쪽")))
                col.addView(Ui.row(a).apply { for ((w, t) in row) addView(Ui.chip(a, t, false) {
                    pw?.dismiss()
                    tableOp("border", true) { o -> o.put("which", w).put("sw", bSw * pageW).put("color", bColor); if (bDash) o.put("dash", JSONArray().put(0.004 * pageW).put(0.003 * pageW)) }
                }, Ui.lp().apply { marginEnd = Ui.dpi(a, 6); bottomMargin = Ui.dpi(a, 4) }) })
            box.addView(col)
        }
        build()
        pw = Ui.popup(anchor, box)
    }

    // ───────────── 글자처럼 취급·넣기·찾아 바꾸기 ─────────────

    /** 고른 것의 맨 위 요소들(묶음의 조각이 아니라 묶음) */
    private fun topIds(s: JSONObject): JSONArray = JSONArray(members(s).map { m -> m.optString("parent").ifEmpty { m.optString("id") } }.distinct())

    private fun isInline(s: JSONObject): Boolean {
        if (s.optString("kind") in listOf("text", "block", "frame", "cells")) return false
        val ids = topIds(s); val want = (0 until ids.length()).map { ids.getString(it) }.toSet()
        for (k in inl.keys()) inl.getJSONObject(k).optJSONArray("ids")?.let { l -> if ((0 until l.length()).any { l.getString(it) in want }) return true }
        return false
    }

    /** 글줄에 끼워 넣을 만한 크기인가. 큰 그림은 이미 제 줄에 있는 셈이라 '자리 맞춤'만 보인다(hwp.BIG과 같은 값) */
    private fun canInline(s: JSONObject): Boolean {
        val b = arr4(s, "bbox") ?: return false
        val z = items.filter { it.optString("kind") == "text" }.map { it.optDouble("size") }.sorted().let { if (it.isEmpty()) 24.0 else it[it.size / 2] }
        return b[3] - b[1] <= 4.0 * z
    }

    private var imageAt: Triple<Float, Float, JSONObject?>? = null

    /** 치던 자리에 넣기: 고치던 글을 저장하고, 커서가 있던 자리를 기억해 그 글 속에 넣는다 */
    private fun insertHere() {
        val e = pe ?: return
        val cur = e.selectionStart
        val mode = peMode; val tg = peTarget
        val first = if (mode == "para") peParas.firstOrNull()?.optJSONArray("ids")?.optString(0) ?: "" else tg.optString("id")
        val v = pageView.toPagePoint(e.left.toFloat() + Ui.dp(a, 8f), e.bottom.toFloat())
        thenDo {
            val o = when (mode) {
                "cell" -> cells.firstOrNull { it.optString("table") == tg.optString("table") && it.optInt("k") == tg.optInt("k") }
                "line" -> lineOf(first)
                else -> paraOfLine(first)
            }
            insertSheet(v[0], v[1], o?.let { atOf(it, cur) })
        }
    }

    private fun atOf(o: JSONObject, cur: Int): JSONObject? {
        val rs = o.optJSONArray("runs") ?: return null
        val l = (0 until rs.length()).map { rs.getJSONArray(it) }.filter { !it.getString(2).startsWith("@") }
        val r = l.firstOrNull { cur >= it.getInt(0) && cur <= it.getInt(1) } ?: l.lastOrNull() ?: return null
        return JSONObject().put("ids", JSONArray().put(r.getString(2))).put("pos", (cur - r.getInt(0)).coerceIn(0, r.getInt(1) - r.getInt(0)))
    }

    /** 무엇을 넣을지 고른다. at이 있으면 글 속 그 자리에 글자처럼 */
    private fun insertSheet(x: Float, y: Float, at: JSONObject?) {
        fun make(kind: String, w: Double, h: Double?, f: (JSONObject) -> Unit = {}) {
            openMade = kind == "textbox" || kind == "table"
            val o = JSONObject().put("op", "new").put("kind", kind).put("x", x.toDouble().coerceAtMost(pageW - w - 4)).put("y", y.toDouble()).put("w", w)
            if (h != null) o.put("h", h)
            if (at != null && kind != "table") o.put("at", at)
            commit(o.also(f))
        }
        val em = if (at != null) item(at.getJSONArray("ids").getString(0))?.optDouble("size") ?: 24.0 else 24.0
        val big = at == null
        val w = if (big) 0.25 * pageW else 3 * em; val h = if (big) 0.1 * pageW else 1.3 * em
        val l = mutableListOf<Triple<Int, String, () -> Unit>>()
        if (big) l += Triple(R.drawable.ic_title, "글") { askInsert(x, y) }
        l += Triple(R.drawable.ic_select_all, "표") { askTable { r, c -> make("table", minOf(0.8 * pageW, (pageW - x - 0.06 * pageW).coerceAtLeast(0.3 * pageW).toDouble()), null) { it.put("rows", r).put("cols", c).put("rowh", 1.9 * em).put("push", at != null) } } }
        l += Triple(R.drawable.ic_image, "그림(사진 파일)") { imageAt = Triple(x, y, at); pickImage?.invoke() }
        l += Triple(R.drawable.ic_format_shapes, "도형") {
            val k = listOf("rect" to "네모", "round" to "둥근 네모", "ellipse" to "동그라미", "line" to "선", "arrow" to "화살표")
            Ui.choose(a, "도형 넣기", k.map { it.second }) { i -> make(k[i].first, w, if (i > 2) 0.0 else h) }
        }
        l += Triple(R.drawable.ic_text_fields, "글상자") { make("textbox", if (big) 0.35 * pageW else 6 * em, h) }
        l += Triple(R.drawable.ic_function, "수식(LaTeX)") {
            latexBox("수식 넣기", "", "넣기") { t -> make("math", w, null) { it.put("latex", t).put("size", em) } }
        }
        Ui.sheet(a, if (at != null) "커서 자리에 넣기" else "여기에 넣기", l)
    }

    private fun askTable(f: (Int, Int) -> Unit) {
        val t = Ui.text(a, "", 16f, bold = true).apply { gravity = Gravity.CENTER; setPadding(0, 0, 0, Ui.dpi(a, 8)) }
        var d: AlertDialog? = null
        val g = GridPick(a, { r, c -> d?.dismiss(); f(r, c) }) { r, c -> t.text = "${r}줄 ${c}칸" }
        d = AlertDialog.Builder(a).setTitle("표 넣기").setView(pad(Ui.col(a).apply { gravity = Gravity.CENTER_HORIZONTAL; addView(t); addView(g) })).setNegativeButton("취소", null).show()
    }

    /** 고른 사진 파일을 쪽 폴더에 두고 넣는다 */
    fun insertImage(u: android.net.Uri) {
        val d = doc ?: return; val p = page ?: return
        val (x, y, at) = imageAt ?: pageView.centerPoint().let { Triple(it[0], it[1], null) }
        val name = "ins_${System.currentTimeMillis()}.png"
        Engine.background({
            try {
                val o = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
                a.contentResolver.openInputStream(u)!!.use { android.graphics.BitmapFactory.decodeStream(it, null, o) }
                val b = android.graphics.BitmapFactory.Options().apply { inSampleSize = maxOf(1, maxOf(o.outWidth, o.outHeight) / 1600) }
                val m = a.contentResolver.openInputStream(u)!!.use { android.graphics.BitmapFactory.decodeStream(it, null, b) }!!
                val r = a.contentResolver.openInputStream(u)!!.use { android.media.ExifInterface(it).rotationDegrees() }
                val q = if (r == 0) m else android.graphics.Bitmap.createBitmap(m, 0, 0, m.width, m.height, android.graphics.Matrix().apply { postRotate(r.toFloat()) }, true)
                File(p.dir(d), name).outputStream().use { q.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it) }
                JSONObject().put("ok", true)
            } catch (e: Throwable) { JSONObject().put("ok", false) }
        }) { r ->
            if (!r.optBoolean("ok")) { Ui.toast(a, "그림을 읽지 못했어요"); return@background }
            if (page !== p) return@background
            openMade = false
            commit(JSONObject().put("op", "new").put("kind", "image").put("file", name).put("x", x.toDouble().coerceAtMost(0.65 * pageW)).put("y", y.toDouble()).put("w", 0.3 * pageW).also { if (at != null) it.put("at", at) })
        }
    }

    private fun android.media.ExifInterface.rotationDegrees() = when (getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, 1)) { 6 -> 90; 3 -> 180; 8 -> 270; else -> 0 }

    fun findReplace() {
        if (!active) { Ui.toast(a, "변환이 끝난 쪽에서 쓸 수 있어요"); return }
        if (pe != null) finishPara(true)
        val f = EditText(a).apply { hint = "찾을 말"; isSingleLine = true }
        val t = EditText(a).apply { hint = "바꿀 말"; isSingleLine = true }
        val n = Ui.text(a, "", 13f, Ui.DIM)
        val all = lines.map { it.optString("text") } + cells.filter { !it.optBoolean("flow") }.map { it.optString("text") }
        f.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, af: Int) {}
            override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) {}
            override fun afterTextChanged(s: android.text.Editable) {
                val w = s.toString()
                n.text = if (w.isEmpty()) "" else items.filter { it.optString("kind") == "text" }.sumOf { it.optString("text").windowed(w.length, 1).count { q -> q.equals(w, true) } }.let { if (it > 0) "이 쪽에 ${it}곳 있어요" else if (all.any { q -> q.contains(w, true) }) "이 쪽에 있어요" else "이 쪽에 없어요" }
            }
        })
        val d = AlertDialog.Builder(a).setTitle("찾아 바꾸기").setView(pad(Ui.col(a).apply { addView(f); addView(t); addView(n) }))
            .setPositiveButton("모두 바꾸기") { _, _ -> if (f.text.isNotEmpty()) commit(JSONObject().put("op", "replace").put("find", f.text.toString()).put("with", t.text.toString())) }
            .setNegativeButton("취소", null).create()
        d.window?.setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE)
        d.show(); f.requestFocus()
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
        val c0 = cellAt(x0, y0)
        if (sel?.optString("kind") == "cells" && c0 != null && c0.optString("table") == sel!!.optString("id")) {   // 표: 끈 네모 안의 칸들
            val r = RectF(minOf(x0, x1), minOf(y0, y1), maxOf(x0, x1), maxOf(y0, y1))
            selectCells(c0.optString("table"), cellList(c0.optString("table")).filter { q -> arr4(q, "box")!!.let { RectF.intersects(RectF(it[0], it[1], it[2], it[3]), r) || (x0 >= it[0] && x0 <= it[2] && y0 >= it[1] && y0 <= it[3]) } }.map { it.optInt("k") })
            return
        }
        val t = textAt(x0, y0) ?: return
        if (unit == Unit_.BLOCK) unit = Unit_.WORD  // 펜으로 끌어 고르는 것은 글자 범위
        val k0 = charAt(t, x0)
        val k1 = charAt(t, x1)
        ra = minOf(k0, k1); rb = maxOf(k0, k1) + 1
        select(t)
    }

    private fun select(it: JSONObject) {
        if (pageView.mode != PageView.Mode.VECTOR) { clear(); return }     // 저장이 끝나기 전에 스캔으로 넘어갔다(1063)
        sel = it
        val rects = mutableListOf<RectF>()
        if (it.optString("kind") == "text") {
            val ch = it.getJSONArray("chars")
            val n = ch.length()
            if (n == 0) return
            ra = ra.coerceIn(0, n - 1); rb = rb.coerceIn(ra + 1, n)
            rects += RectF(ch.getJSONArray(ra).optDouble(0).toFloat(), it.optDouble("top").toFloat(),
                ch.getJSONArray(rb - 1).optDouble(1).toFloat(), it.optDouble("bottom").toFloat())
        } else if (prose(it)) {
            rects += lines(members(it))
        } else if (it.has("members")) {
            val b = arr4(it, "bbox")!!
            rects += RectF(b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4)
        } else {
            val b = arr4(it, "bbox")!!
            rects += RectF(b[0], b[1], b[2], b[3])
        }
        pageView.marks = rects
        val text = it.optString("kind") == "text" || prose(it)
        if (!text) pageView.outline = (try { outlineOf(it) } catch (_: Throwable) { null })
            ?: android.graphics.Path().apply { for (r in rects) addRoundRect(r, 6f, 6f, android.graphics.Path.Direction.CW) }
        pageView.marksMovable = !readOnly
        pageView.marksTurnable = !isTable(it)
        pageView.marksDeg = members(it).singleOrNull()?.optDouble("deg", 0.0)?.toFloat() ?: 0f
        pageView.guides = if (!readOnly && isTable(it)) tableGuides(tableId(it)) else emptyList()
        buildBar()
    }

    /** 글이 주인 묶음(수식·번호가 섞인 문단도): 글처럼 줄마다 옅은 바탕으로 보인다 */
    private fun prose(s: JSONObject) = s.has("members") && members(s).let { m -> m.isNotEmpty() && (s.optString("kind") == "block" || m.all { it.optString("kind") == "text" }) }

    /** 조각들을 줄로 모은 띠: 위아래로 절반 넘게 겹치면 같은 줄 */
    private fun lines(m: List<JSONObject>): List<RectF> {
        val r = ArrayList<RectF>()
        for (e in m.sortedBy { arr4(it, "bbox")?.get(1) ?: 0f }) {
            val b = arr4(e, "bbox") ?: continue
            val q = if (e.optString("kind") == "text") RectF(b[0], e.optDouble("top").toFloat(), b[2], e.optDouble("bottom").toFloat()) else RectF(b[0], b[1], b[2], b[3])
            val at = r.firstOrNull { minOf(it.bottom, q.bottom) - maxOf(it.top, q.top) > 0.5f * minOf(it.height(), q.height()) }
            if (at != null) at.union(q) else r += q
        }
        return r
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

    /** 지우거나 바꾸는 것은 누른 순간 쪽에서 사라진다: 저장이 끝날 때까지 그 자리를 바탕색으로 덮어 둔다(1064, 사용자: "잠시라도 이전 요소가
     *  남은 채로 멈추는 게 싫어"). 다른 요소와 겹친 자리는 그것까지 가리게 되므로 그대로 둔다 */
    private fun wipe() {
        val s = sel ?: return
        val mem = members(s); val mine = mem.map { it.optString("id") }.toSet()
        for (o in mem) {
            var b = arr4(o, "bbox") ?: continue
            if (o.optString("kind") == "text" && o === s && !wholeLine()) o.optJSONArray("chars")?.let { ch ->
                val u = ch.optJSONArray(ra) ?: return@let; val v = ch.optJSONArray(rb - 1) ?: return@let
                b = floatArrayOf(u.optDouble(0).toFloat(), b[1], v.optDouble(1).toFloat(), b[3])
            }
            val r = RectF(b[0], b[1], b[2], b[3])
            if (r.width() < 1 || r.height() < 1) continue
            val other = items.any { q ->
                val id = q.optString("id")
                if (id in mine || q.optString("parent") in mine || id == o.optString("parent")) return@any false
                val c = arr4(q, "bbox") ?: return@any false
                val t = RectF(c[0], c[1], c[2], c[3])
                if (t.contains(r)) return@any false                                    // 밑에 깔린 상자·칸: 바탕색이 그 색이다
                t.inset(0.5f, 0.12f * t.height()); RectF.intersects(t, r)
            }
            if (other) continue
            val c = pageView.paperAt(r)
            val bmp = android.graphics.Bitmap.createBitmap(1, 1, android.graphics.Bitmap.Config.ARGB_8888).apply { setPixel(0, 0, c) }
            r.inset(-2f, -2f)
            pageView.hold(bmp, r, seq + 1)
        }
    }

    private fun act(op: String, only: (JSONObject) -> Boolean = { true }, fill: (JSONObject) -> Unit = {}) {
        if (sel == null) return
        if (op == "delete") wipe()
        commit(if (isGroupSel()) groupOp(op, only, fill) else target(op).also(fill))
        if (op == "delete") clear()      // 지운 것의 파란 테두리도 바로 걷는다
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

    /** 돌리기(1066). 글이나 여럿이면 엔진이 묶음 하나(첫 id + "@r")로 싸서 돌린다 */
    fun turned(deg: Float, cx: Float, cy: Float) {
        val s = sel ?: return
        reselectAfterDrag = null
        val ids = topIds(s)
        if (ids.length() == 0) return
        val one = if (ids.length() == 1) item(ids.getString(0)) else null
        val keep = if (one != null && one.optString("kind") !in setOf("text", "math")) ids.getString(0) else ids.getString(0) + "@r"
        commit(JSONObject().put("op", "rotate").put("ids", ids).put("deg", deg.toDouble()).put("cx", cx.toDouble()).put("cy", cy.toDouble()).put("sel", keep))
    }
    private fun turnBy(deg: Float) { val b = arr4(sel ?: return, "bbox") ?: return; turned(((deg % 360) + 360) % 360, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) }

    /** 돌린 글 고치기: 줄마다 한 줄씩 */
    private fun editTurned(t: org.json.JSONArray) {
        val old = (0 until t.length()).map { t.getJSONObject(it) }
        val e = EditText(a).apply { setText(old.joinToString("\n") { it.optString("text") }); setSelection(text.length) }
        android.app.AlertDialog.Builder(a).setTitle("글 고치기").setView(android.widget.FrameLayout(a).apply { val q = Ui.dpi(a, 20); setPadding(q, Ui.dpi(a, 8), q, 0); addView(e) })
            .setPositiveButton("바꾸기") { _, _ ->
                val l = e.text.toString().split("\n").let { l -> if (l.size > old.size) l.take(old.size - 1) + l.drop(old.size - 1).joinToString(" ") else l }
                val ops = JSONArray()
                for ((k, q) in old.withIndex()) { val n = l.getOrElse(k) { "" }; if (n != q.optString("text")) ops.put(JSONObject().put("op", "text").put("id", q.getString("id")).put("text", n)) }
                if (ops.length() > 0) commit(JSONObject().put("op", "multi").put("ops", ops).put("sel", sel?.optString("id") ?: ""))
            }.setNegativeButton("취소", null).show()
    }

    // ───────────── 작업 ─────────────

    fun moved(dx: Float, dy: Float) {
        if (sel == null) return
        if (dx == 0f && dy == 0f) {   // 끌다 말았다: 미뤄 둔 다시 고르기만
            reselectAfterDrag?.invoke(); reselectAfterDrag = null
            return
        }
        reselectAfterDrag = null   // 이번 옮기기 작업이 끝나면 어차피 다시 고른다
        if (isInline(sel!!)) {   // 글자처럼 놓인 그림: 놓은 자리에서 가장 가까운 글 속으로 다시 들어간다
            val ids = topIds(sel!!)
            val ops = JSONArray()
            for (i in 0 until ids.length()) ops.put(JSONObject().put("op", "move").put("id", ids.getString(i)).put("dx", dx.toDouble()).put("dy", dy.toDouble()).put("float", true))
            ops.put(JSONObject().put("op", "inline").put("ids", ids))
            commit(JSONObject().put("op", "multi").put("ops", ops).put("sel", (if (sel!!.has("members")) sel!!.optString("kind") else "obj") + ":" + sel!!.getString("id")))
            return
        }
        act("move") { it.put("dx", dx.toDouble()).put("dy", dy.toDouble()) }
    }

    // 작업은 들어오는 즉시 목록·파일에 적고(쪽을 넘겨도 잃지 않게), 적용은 가장 나중 목록만(runQueued).
    // 화면 갱신(고르기 다시 하기 등)은 가장 나중 작업이 끝났을 때만.
    private var seq = 0

    private fun commit(op: JSONObject?) {
        val d = doc ?: return
        val p = page ?: return
        if (op != null) { edits.add(op.put("v", 59)); redo.clear() }   // v: 이 작업을 만든 엔진 판(없으면 1058까지의 것 → 그때 방식대로 되살린다)
        val keepId = when {
            op == null -> null
            op.optString("op") == "dup" -> "dup:"
            op.optString("op") == "insert" -> "new:"
            op.optString("op") == "new" -> "made:"
            op.optString("op") == "table" -> if (op.optString("do") == "delete") null else "cells:" + op.optString("id")
            op.optString("op") == "inline" || op.optString("op") == "float" -> "obj:" + op.getJSONArray("ids").optString(0)
            op.optString("op") == "multi" -> op.optString("sel").takeIf { it.isNotEmpty() && op.optJSONArray("ops")?.optJSONObject(0)?.optString("op") != "delete" }
            op.optString("op") == "rotate" -> op.optString("sel")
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
        val quiet = op != null && (op.optString("op") == "move" || op.optString("op") == "rotate" ||
            (op.optString("op") == "multi" && op.optJSONArray("ops")?.optJSONObject(0)?.optString("op") == "move"))
        // 고친 모습은 이미 보이므로 오래 걸릴 때만 알린다. 다음 줄로 커서를 옮긴 채 저장할 때는 조용히
        pageView.removeCallbacks(busyNote)
        if (!quiet && pe == null) pageView.postDelayed(busyNote, 1200)
        // 엔진은 늘 작업 목록 전체를 처음부터 적용한다 → 앞 작업이 도는 동안 들어온 것은 가장 나중 목록 하나만 돌리면 된다
        // (전에는 끌 때마다 한 번씩 줄을 서서, 연달아 옮기면 몇 초씩 밀렸다)
        queued = Job(p.dir(d), p, list, keepId, my, op != null, list.toString())
        if (!running) runQueued()
    }

    private class Job(val dir: java.io.File, val page: Page, val list: JSONArray, val keepId: String?, val seq: Int, val hasOp: Boolean, val key: String)
    private val busyNote = Runnable { if (busy && pe == null) onBusy("저장하는 중…") }
    private var queued: Job? = null
    private var running = false
    /** 옮기는 중(손가락이 아직 화면에)에 끝난 작업의 '다시 고르기' — 놓은 뒤에 한다 */
    private var reselectAfterDrag: (() -> Unit)? = null

    // 미리 보기가 이미 만든 결과: 같은 목록이면 저장할 때 다시 만들지 않는다(1063, 사용자: "수정이 바로바로 안되는데?")
    private var applied: Pair<String, JSONObject>? = null
    private var flying: String? = null
    private var afterFlight: (() -> Unit)? = null

    private fun runQueued() {
        val j = queued ?: return
        running = true
        if (previewing && flying == j.key) { afterFlight = { runQueued() }; return }      // 지금 만들고 있는 것이 바로 이것이다
        queued = null
        val have = applied?.takeIf { it.first == j.key && page === j.page }?.second
        val st = steps.takeIf { page === j.page }; val ok = openKey
        Engine.background({ have ?: st?.apply(j.list, j.key, ok) ?: Pipeline.applyEdits(a, j.dir, j.list) }) { r ->
            running = false
            if (page === j.page) applied = if (r.optBoolean("ok")) j.key to r else null
            if (queued != null) { runQueued(); return@background }   // 더 새 목록이 있다 — 이 결과는 건너뛴다
            busy = false
            pageView.removeCallbacks(busyNote); onBusy(null)
            if (page !== j.page) return@background
            if (!r.optBoolean("ok")) {
                pageView.dropHeld()
                Ui.toast(a, "고치지 못했어요: " + r.optString("error"))
            } else if ((r.optJSONArray("failed")?.length() ?: 0) > 0 && j.hasOp) {
                Ui.toast(a, "이 작업은 적용되지 않았어요")
            }
            if (j.seq != seq) return@background
            loadIndex()
            pageView.reload(j.seq)
            if (pe != null) { relocate(); return@background }
            afterCommit?.let { afterCommit = null; it(); return@background }
            val keepId = j.keepId
            val reselect = {
                if (keepId == "dup:" || keepId == "new:") {   // 방금 만든 것
                    val rx = Regex(if (keepId == "dup:") "d(\\d+)n1" else "n(\\d+)\\.1")
                    val q = items.mapNotNull { rx.matchEntire(it.optString("id"))?.let { r -> r.groupValues[1].toInt() to it } }.maxByOrNull { it.first }?.second
                    if (q != null) { if (q.optString("kind") == "text") { ra = 0; rb = q.optString("text").length }; select(whole(q)) } else clear()
                } else if (keepId == "made:") {   // 새로 넣은 것: 표와 글상자는 바로 쓸 수 있게 커서를 놓는다
                    val rx = Regex("m(\\d+)")
                    val q = items.mapNotNull { rx.matchEntire(it.optString("id"))?.let { r -> r.groupValues[1].toInt() to it } }.maxByOrNull { it.first }?.second
                    val c = q?.let { q_ -> cells.firstOrNull { it.optString("table") == q_.optString("id") && it.optInt("k") == 0 } }
                    if (q == null) clear() else if (openMade && c != null) switchTo("cell", c, 0) else { ra = 0; rb = 0; select(whole(q)) }
                } else if (keepId != null && keepId.startsWith("cells:")) {
                    val id = keepId.substringAfter(":")
                    val ks = cellKeep ?: cells.filter { it.optString("table") == id && arr4(it, "box")!!.let { b -> cellPt[0] >= b[0] && cellPt[0] <= b[2] && cellPt[1] >= b[1] && cellPt[1] <= b[3] } }.map { it.optInt("k") }
                    if (ks.isEmpty()) clear() else selectCells(id, ks)
                } else if (keepId != null && keepId.startsWith("at:")) {
                    val q = keepId.substring(3).split(","); tap(q[0].toFloat(), q[1].toFloat())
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

    /** 막대 안의 단추는 칸 없이 글자만(켠 것만 바탕이 있다): 상자가 줄지어 서지 않게 */
    private fun plain(b: android.widget.Button) = b.apply { if (currentTextColor == Ui.ON) background = Ui.round(Color.TRANSPARENT, Ui.dp(a, 12f)) }

    private fun buildBar() {
        bar.removeAllViews()
        if (pe != null) {   // 글 고치는 중
            bar.visibility = View.VISIBLE
            fun chip(t: String, on: Boolean, f: () -> Unit) = bar.addView(plain(Ui.chip(a, t, on) { f() }), Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
            bar.addView(Ui.button(a, "완료", 0) { finishPara(true) }, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) })
            // 아래 도구 줄의 되돌리기는 자판에 가려진다 → 여기에도(1063, 사용자: "저장되기 전에는 뒤로가기가 안 눌리는데")
            undoView = Ui.icon(a, R.drawable.ic_undo, "되돌리기", 40) { undo() }.also { bar.addView(it) }
            redoView = Ui.icon(a, R.drawable.ic_redo, "다시 하기", 40) { redo() }.also { bar.addView(it, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) }) }
            fadeHistory()
            fmtBar(::curFmt, ::putFmt, true)
            chip("문단 모양", false) { paraPopup(bar.findViewWithTag<View>("para") ?: bar, peMode == "cell", ::curPara, ::putPara) }
            bar.getChildAt(bar.childCount - 1).tag = "para"
            chip("넣기", false) { insertHere() }
            if (peMode == "cell") chip("다음 칸", false) { nextCell() }
            if (peMode == "cell" && peTarget.optString("kind") != "shape") chip("표·칸", false) { val t = peTarget.optString("table"); val k = peTarget.optInt("k"); thenDo { selectCells(t, listOf(k)) } }
            if (peMode == "line") {
                val id = peTarget.optString("id")
                if ((paraOfLine(id)?.optInt("lines") ?: 1) > 1) chip("문단째", false) {
                    thenDo { paraOfLine(id)?.let { p -> openParas(listOf(p), p.optString("text").length, p.optString("text").length) } }
                }
            }
            if (peMode != "para") chip("고르기", false) { val q = lastTap; val t = peTarget.optString("table"); val sh = peMode == "cell" && peTarget.optString("kind") != "cell"
                thenDo { val f = item(t); if (sh && f != null) { ra = 0; rb = 0; select(objSel(f.optString("obj")) ?: whole(f)) } else tap(q[0], q[1]) } }
            chip("취소", false) { finishPara(false) }
            return
        }
        val s = sel
        if (s == null) {
            bar.visibility = View.GONE
            return
        }
        bar.visibility = View.VISIBLE
        fun lens() = bar.addView(Ui.labeled(a, R.drawable.ic_photo_camera, "다시 찍기", "이 부분만 가까이서 다시 찍기") { shoot(s) }, Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
        if (readOnly) {
            val t = (if (s.optString("kind") == "text") s.optString("text").let { it.substring(ra.coerceIn(0, it.length), rb.coerceIn(0, it.length)) } else members(s).filter { it.optString("kind") == "text" }.joinToString("\n") { it.optString("text") })
            if (shootable(s)) lens()
            if (t.isNotBlank()) bar.addView(Ui.labeled(a, R.drawable.ic_content_copy, "글 복사") {
                (a.getSystemService(android.content.Context.CLIPBOARD_SERVICE) as android.content.ClipboardManager).setPrimaryClip(android.content.ClipData.newPlainText("Scanote", t)); Ui.toast(a, "복사했어요")
            })
            if (bar.childCount == 0) bar.visibility = View.GONE
            return
        }
        val kind = s.optString("kind")
        val key = kind + s.optString("id") + s.optString("block")
        if (key != barKey) { barKey = key; barStart() }        // 새로 고르면 도구 줄은 처음부터(밀어 둔 자리에 남아 '상위 그룹'이 가려졌다)
        if (kind == "cells") { cellBar(s); return }
        val label = when (kind) {
            "block" -> "글상자 (${members(s).size}줄)"
            "frame" -> "테두리 상자째"
            "text" -> "“" + s.optString("text").substring(ra, rb).take(24) + "”"
            "math" -> "수식"
            "unread" -> "읽지 못한 글자"
            "hand" -> "빈칸 손글씨"
            "image" -> "사진"
            "obj" -> "그림"
            "mates" -> axisName(s) ?: "도형"
            "part" -> axisName(s) ?: "조각"
            else -> if (s.optBoolean("group")) "그림 묶음" else axisName(s) ?: "도형"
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
            bar.addView(plain(Ui.chip(a, t, on) { f() }), Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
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
        if (shootable(s)) lens()
        members(s).singleOrNull()?.optJSONArray("turned")?.let { t -> chip("글 고치기", false) { editTurned(t) } }
        if (upper(s) != null) chip("상위 그룹", false) { goUp() }
        if (!isTable(s)) bar.addView(plain(Ui.chip(a, "돌리기", false) { v -> menu(v, listOf(null to listOf("오른쪽으로 90도" to { turnBy(90f) }, "왼쪽으로 90도" to { turnBy(270f) }, "180도" to { turnBy(180f) }) +
            (if (pageView.marksDeg != 0f) listOf("반듯하게" to { turnBy(-pageView.marksDeg) }) else emptyList()))) }), Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
        val inBlock = kind == "block" || kind == "frame" || s.optString("block", "").isNotEmpty()
        if (kind == "text" || kind == "block" || kind == "frame") {
            chip("글자", unit == Unit_.CHAR) { unit = Unit_.CHAR; reselect() }
            chip("낱말", unit == Unit_.WORD) { unit = Unit_.WORD; reselect() }
            chip("줄", unit == Unit_.LINE) { unit = Unit_.LINE; reselect() }
            objSel(s.optString("in_obj"))?.let { o -> chip("그림째", false) { ra = 0; rb = 0; select(o) } }
            if (inBlock) chip("글상자", unit == Unit_.BLOCK && kind == "block") { unit = Unit_.BLOCK; reselectBlock() }
            val fr = if (kind == "block") s.optString("frame", "") else s.optString("block", "").let { b -> block(b)?.optString("frame", "") ?: "" }
            fmtBar({ k -> itemFmt(members(s).firstOrNull { it.optString("kind") == "text" } ?: s, k) }, { k, v, _ -> styleSel(k, v, null) }, false)
            if (kind != "text") { chip("문단 모양", false) { paraPopup(bar.findViewWithTag<View>("para") ?: bar, false, { k -> selPara()?.opt(k) }) { f -> styleSel("", null, f) } }; bar.getChildAt(bar.childCount - 1).tag = "para" }
            if (fr.isNotEmpty() || kind == "frame") chip("테두리째", kind == "frame") {
                unit = Unit_.BLOCK
                (if (kind == "frame") null else frameSel(fr))?.let { ra = 0; rb = 0; select(it) }
            }
            icon(R.drawable.ic_edit, "글 고치기(문단째, 워드처럼)") { editParaForSel() }
            if (isGroupSel() && members(s).any { it.optString("kind") == "unread" })
                icon(R.drawable.ic_text_fields, "읽지 못한 줄을 글자로") { blockToText() }
            if (kind == "text" && s.optJSONArray("context")?.length() ?: 0 > 0) icon(R.drawable.ic_spellcheck, "맞춤법 확인") { contextFor(s) }
        } else {
            if (inBlock) chip("글상자", false) { unit = Unit_.BLOCK; reselectBlock() }
            chip("그림째", groupMode && inside.isEmpty()) {
                groupMode = true; inside = ""; ra = 0; rb = 0
                val one = if (s.has("members")) members(s).firstOrNull { it.optString("kind") != "text" } ?: s else s
                select(whole(one))
            }
            chip(if (groupMode) "조각" else axisName(s)?.removePrefix("그래프의 ")?.removePrefix("그래프 ") ?: "조각", !groupMode || inside.isNotEmpty()) { groupMode = false; ra = 0; rb = 0; val q = lastTap; tap(q[0], q[1]) }
            if (isTable(s)) chip("칸 고르기", false) { val t = tableId(s); selectCells(t, cellList(t).map { it.optInt("k") }) }
            else holder(s)?.let { c -> chip("글 쓰기", false) { switchTo("cell", c, c.optString("text").length) } }
            if (kind != "unread" && kind != "hand") {
                val on = isInline(s)
                if (on || canInline(s)) chip("글자처럼", on) { commit(JSONObject().put("op", if (on) "float" else "inline").put("ids", topIds(s))) }
                if (!on && inside.isEmpty()) bar.addView(Ui.chip(a, "자리 맞춤", false) { v ->
                    fun f(to: String) = { commit(JSONObject().put("op", "align").put("ids", topIds(s)).put("to", to)) }
                    menu(v, listOf(null to listOf("왼쪽" to f("left"), "가운데" to f("center"), "오른쪽" to f("right"))))
                }, Ui.lp().apply { marginEnd = Ui.dpi(a, 4) })
            }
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

    private fun parentOf(s: JSONObject): JSONObject? {   // 묶음의 조각 → 묶음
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
        latexBox("수식 고치기", s.optString("latex"), "고치기") { wipe(); commit(target("latex").put("latex", it)) }
    }

    /** 수식을 LaTeX로 쓰는 창. 자주 쓰는 모양은 단추로 커서 자리에 넣는다 */
    /** 인식기가 띄엄띄엄 적은 수식을 사람이 읽기 쉽게: "{h } = 9 0 ^ { \\circ }" → "h=90^{\\circ}". 글자 묶음(\\text 등)이 있으면 건드리지 않는다 */
    private fun neat(t: String): String {
        if (Regex("\\\\(text|mbox|begin|operatorname)|\\\\ ").containsMatchIn(t)) return t.trim()
        val k = Regex("\\\\[A-Za-z]+|\\\\.|\\S").findAll(t).map { it.value }.toMutableList()
        var i = 0
        while (i + 2 < k.size) {       // 혼자 든 묶음 {h}는 풀되, 첨자·명령의 인자는 그대로
            val b = if (i > 0) k[i - 1] else ""
            if (k[i] == "{" && k[i + 2] == "}" && k[i + 1] !in listOf("{", "}") && b !in listOf("^", "_", "}", "]") && !(b.length > 1 && b[1].isLetter())
                && k.getOrNull(i + 3) !in listOf("^", "_")) { k.removeAt(i + 2); k.removeAt(i) } else i++
        }
        return buildString { for ((n, w) in k.withIndex()) { append(w); if (w.length > 1 && w[1].isLetter() && k.getOrNull(n + 1)?.first()?.isLetter() == true) append(' ') } }
    }

    private fun latexBox(title: String, before: String, ok: String, done: (String) -> Unit) {
        val was = neat(before)
        val e = EditText(a).apply {
            setText(was); setSelection(was.length); hint = "예: \\frac{1}{2}x^2"; typeface = android.graphics.Typeface.MONOSPACE
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            contentDescription = "수식(LaTeX)"
        }
        // 이름 → 넣을 글. ▮이 커서가 놓일 자리(고른 글이 있으면 그것을 감싼다)
        val parts = listOf("분수" to "\\frac{▮}{}", "루트" to "\\sqrt{▮}", "위 첨자" to "^{▮}", "아래 첨자" to "_{▮}", "괄호" to "\\left(▮\\right)", "절댓값" to "\\left|▮\\right|",
            "≤" to "\\le ▮", "≥" to "\\ge ▮", "≠" to "\\ne ▮", "×" to "\\times ▮", "π" to "\\pi ▮", "θ" to "\\theta ▮", "α" to "\\alpha ▮", "β" to "\\beta ▮", "∞" to "\\infty ▮",
            "lim" to "\\lim_{▮}", "∑" to "\\sum_{▮}^{}", "∫" to "\\int_{▮}^{}", "sin" to "\\sin ▮", "cos" to "\\cos ▮", "tan" to "\\tan ▮", "log" to "\\log ▮")
        val row = Ui.row(a)
        for ((name, t) in parts) row.addView(Ui.chip(a, name, false) {
            val p = e.selectionStart.coerceAtLeast(0); val q = maxOf(p, e.selectionEnd)
            val at = t.indexOf('▮')
            val mid = e.text.substring(p, q)
            e.text.replace(p, q, t.substring(0, at) + mid + t.substring(at + 1))
            e.setSelection((p + at + mid.length).coerceAtMost(e.text.length))
        }, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) })
        // 치는 대로 바로 보이는 모양(1064, 사용자). 덜 쓴 식이면 마지막으로 그려진 모양을 흐리게 남긴다
        val look = FormulaView(a)
        val work = java.util.concurrent.Executors.newSingleThreadExecutor()
        var turn = 0
        val draw = Runnable {
            val n = ++turn; val t = e.text.toString().trim()
            if (t.isEmpty()) { look.show(null, true); return@Runnable }
            try {
                work.execute { if (n == turn) { val r = Pipeline.formula(a, t); a.runOnUiThread { if (n == turn) look.show(r, false) } } }
            } catch (_: java.util.concurrent.RejectedExecutionException) {}
        }
        e.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, x: Int, y: Int, z: Int) {}
            override fun onTextChanged(s: CharSequence?, x: Int, y: Int, z: Int) {}
            override fun afterTextChanged(s: android.text.Editable?) { look.removeCallbacks(draw); look.postDelayed(draw, 120) }
        })
        look.post(draw)
        val box = Ui.col(a).apply {
            addView(look, LinearLayout.LayoutParams(-1, Ui.dpi(a, 84)).apply { bottomMargin = Ui.dpi(a, 8) })
            addView(e)
            addView(android.widget.HorizontalScrollView(a).apply { isHorizontalScrollBarEnabled = false; addView(row) })
        }
        val d = AlertDialog.Builder(a).setTitle(title).setView(pad(box))
            .setPositiveButton(ok) { _, _ -> val t = e.text.toString().trim(); if (t.isNotEmpty() && t != was) done(t) }
            .setNegativeButton("취소", null).create()
        d.setOnDismissListener { turn++; look.removeCallbacks(draw); work.shutdown() }
        d.window?.setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE)
        d.show(); e.requestFocus()
    }

    /** 글 속에 놓인 수식("@이름") */
    private fun mathOf(key: String): JSONObject? = inl.optJSONObject(key)?.optJSONArray("ids")?.let { l ->
        if (l.length() == 1) item(l.getString(0))?.takeIf { it.optString("kind") == "math" } else null
    }

    /** 누른 곳의 글 속 수식(획이 아니라 상자 어디를 눌러도) */
    private fun mathAt(x: Float, y: Float): JSONObject? {
        for (k in inl.keys()) {
            val b = arr4(inl.getJSONObject(k), "bbox") ?: continue
            if (x in b[0]..b[2] && y in b[1]..b[3]) mathOf(k)?.let { return it }
        }
        return null
    }

    /** 수식을 누르면 그 수식만 고르고, 고른 수식을 한 번 더 누르면 고치는 창(1064, 사용자: "글 사이에 끼어있는 수식 어떻게 고침?") */
    private fun tapMath(m: JSONObject) {
        val id = m.optString("id")
        if (pe == null && sel?.optString("id") == id) { editLatex(); return }
        val pick: () -> Unit = { item(id)?.let { ra = 0; rb = 0; select(it) } }
        if (pe != null) thenDo(pick) else pick()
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
        // 펜과 같은 팔레트(색은 팔레트에서 바꾼다)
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

    private fun pickFont(s: JSONObject, use: (JSONObject) -> Unit) {
        val opts = mutableListOf<Pair<String, JSONObject>>()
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
            if (opts.isEmpty()) { pickFamily(names, use); return@background }
            opts += "모든 글꼴에서 고르기…" to JSONObject().put("all", true)
            Ui.choose(a, "글꼴 (지금: ${s.optString("font")})", opts.map { it.first }) { k ->
                val o = opts[k].second
                if (o.optBoolean("all")) pickFamily(names, use) else use(o)
            }
        }
    }

    private fun pickFamily(names: List<JSONArray>, use: (JSONObject) -> Unit) {
        if (names.isEmpty()) { Ui.toast(a, "글꼴 목록을 읽지 못했어요"); return }
        val ad = object : android.widget.ArrayAdapter<String>(a, android.R.layout.simple_list_item_1, names.map { it.getString(0) }) {   // 이름을 그 글꼴로 보여 준다
            override fun getView(i: Int, v: View?, p: android.view.ViewGroup): View = (super.getView(i, v, p) as TextView).apply {
                val f = names[i]; val ws = f.getJSONArray(1)
                val w = (0 until ws.length()).map { ws.getInt(it) }.minByOrNull { Math.abs(it - 400) } ?: 400
                typeface = familyFace(f, w) ?: android.graphics.Typeface.DEFAULT
                text = if (f.optBoolean(5)) "${f.getString(0)}  가나다" else f.getString(0)
                textSize = 18f
            }
        }
        AlertDialog.Builder(a).setTitle("글꼴").setAdapter(ad) { _, k ->
            val f = names[k]
            val ws = f.getJSONArray(1)
            if (ws.length() <= 1) use(JSONObject().put("family", f.getString(0)).put("weight", ws.optInt(0, 400)))
            else Ui.choose(a, f.getString(0) + " 굵기", (0 until ws.length()).map { weightName(ws.getInt(it)) }) { j ->
                use(JSONObject().put("family", f.getString(0)).put("weight", ws.getInt(j)))
            }
        }.show()
    }

    private fun weightName(w: Int) = when { w < 250 -> "아주 가늘게"; w < 350 -> "가늘게"; w < 450 -> "보통"; w < 550 -> "조금 굵게"; w < 650 -> "중간 굵게"; w < 750 -> "굵게"; w < 850 -> "더 굵게"; else -> "가장 굵게" } + " ($w)"

    private fun familyFace(f: JSONArray, w: Int): android.graphics.Typeface? = f.optJSONObject(4)?.optJSONArray("$w")?.let {
        faceFor(JSONObject().put("font_path", it.optString(0)).put("font_index", it.optInt(1)).put("font_var", it.optJSONArray(2) ?: JSONArray()).put("weight", w).put("family", f.getString(0)))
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
        if (list.isEmpty()) { Ui.toast(a, "고칠 낱말을 찾지 못했어요"); return }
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
        dlg = AlertDialog.Builder(a).setTitle("맞춤법 확인 (${list.size})").setView(ScrollView(a).apply { addView(col) })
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
                a.getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Scanote", txt))
                Ui.toast(a, "복사했어요")
            }.setNegativeButton("닫기", null).show()
    }
}
