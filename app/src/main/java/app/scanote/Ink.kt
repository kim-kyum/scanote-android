package app.scanote

import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 필기 한 획. 좌표는 쪽의 좌표(재구성 SVG의 viewBox, 픽셀 단위)이고 pts는 [x, y, 필압, x, y, 필압, …].
 * 한 번 만든 획은 바꾸지 않는다(옮기면 새 획을 만든다) — 되돌리기를 목록 복사만으로 하기 위해서.
 */
class Stroke(val tool: String, val color: Int, val width: Float, val pts: FloatArray, val alpha: Float = 1f,
             /** 옮기거나 색을 바꿔도 이어지는 번호: 순서를 넘길 때 같은 획이 미끄러져 가게 한다 */
             val id: Long = newId(),
             /** 펜 획이 아닌 것의 속(Notes.kt): 글상자의 글, 사진 파일 이름, 도형의 채움, 떼어 놓은 테이프 */
             val x: String = "",
             /** 쓴 때(1970년부터 ms). 녹음과 맞춰 볼 때 쓴다. 모르면 0 */
             val at: Long = 0L) {
    val n get() = pts.size / 3
    /** 네 모서리가 있는 상자(글상자·사진) */
    val isBox get() = tool == TOOL_TEXT || tool == TOOL_PIC
    /** 지우개로 문질러 지우지 않는 것: 올가미로 골라 지운다 */
    val isThing get() = isBox || tool == TOOL_TAPE

    fun with(tool: String = this.tool, color: Int = this.color, width: Float = this.width, pts: FloatArray = this.pts, alpha: Float = this.alpha,
             id: Long = this.id, x: String = this.x) = Stroke(tool, color, width, pts, alpha, id, x, at)
    val bounds: RectF by lazy {
        // 첫 점에서 시작한다. 뒤집힌 네모에서 시작하면 RectF.union(x, y)이 한쪽으로만 그은 획(아래→위, 오른쪽→왼쪽)의
        // 반대쪽 끝을 못 채워서, 그런 획은 지우개·올가미에 안 걸렸다
        val r = if (n > 0) RectF(pts[0], pts[1], pts[0], pts[1]) else RectF()
        for (i in 1 until n) r.union(pts[3 * i], pts[3 * i + 1])
        r.inset(-width, -width)
        r
    }

    /** 화면에 그릴 모양(쪽 좌표). 형광펜·볼펜·점선은 같은 굵기의 선, 나머지는 굵기가 변하는 윤곽. */
    val path: Path by lazy { if (Ink.uniform(tool) || isBox || tool == TOOL_SHAPE) Ink.polyline(pts) else Ink.outline(pts, Ink.widths(tool, pts, width)) }

    fun moved(dx: Float, dy: Float): Stroke {
        val q = pts.copyOf()
        for (i in 0 until n) {
            q[3 * i] += dx
            q[3 * i + 1] += dy
        }
        return with(pts = q)
    }

    /** (cx, cy)를 중심으로 deg도 돌린 것(시계 방향) */
    fun turned(cx: Float, cy: Float, deg: Float): Stroke {
        val a = Math.toRadians(deg.toDouble()); val c = kotlin.math.cos(a).toFloat(); val s = kotlin.math.sin(a).toFloat()
        val q = pts.copyOf()
        for (i in 0 until n) {
            val dx = pts[3 * i] - cx; val dy = pts[3 * i + 1] - cy
            q[3 * i] = cx + dx * c - dy * s
            q[3 * i + 1] = cy + dx * s + dy * c
        }
        return with(pts = q)
    }

    fun scaled(cx: Float, cy: Float, s: Float): Stroke {
        val q = pts.copyOf()
        for (i in 0 until n) {
            q[3 * i] = cx + (q[3 * i] - cx) * s
            q[3 * i + 1] = cy + (q[3 * i + 1] - cy) * s
        }
        return with(width = width * s, pts = q)
    }

    /** 똑같이 생긴 다른 획(복제·붙여넣기) */
    fun fresh() = with(id = newId())

    fun toJson(withId: Boolean = false): JSONObject = JSONObject()
        .put("t", tool).put("c", String.format("#%06x", color and 0xffffff)).put("w", width.toDouble())
        .put("a", alpha.toDouble())
        .put("pts", JSONArray().apply { pts.forEach { put(Math.round(it * 100) / 100.0) } })
        .also { if (withId) it.put("i", id); if (x.isNotEmpty()) it.put("x", x); if (at > 0) it.put("at", at) }

    companion object {
        const val TOOL_PEN = "pen"        // 만년필: 필압에 따라 굵기가 변한다(처음부터 있던 펜)
        const val TOOL_HL = "hl"
        const val TOOL_BALL = "ball"      // 볼펜: 늘 같은 굵기
        const val TOOL_PENCIL = "pencil"  // 연필: 옅고 거친 결
        const val TOOL_BRUSH = "brush"    // 붓: 필압에 크게 변하고 끝이 뾰족하다
        const val TOOL_CALLI = "calli"    // 납작펜: 긋는 방향에 따라 굵기가 변한다
        const val TOOL_DASH = "dash"      // 점선
        const val TOOL_SHAPE = "shape"    // 도형
        const val TOOL_TAPE = "tape"      // 가림 테이프
        const val TOOL_TEXT = "text"      // 글상자
        const val TOOL_PIC = "pic"        // 사진

        private val ids = java.util.concurrent.atomic.AtomicLong(System.currentTimeMillis() * 1000)
        fun newId() = ids.incrementAndGet()

        fun fromJson(o: JSONObject): Stroke {
            val a = o.getJSONArray("pts")
            val pts = FloatArray(a.length()) { a.getDouble(it).toFloat() }
            val c = android.graphics.Color.parseColor(o.optString("c", "#000000"))
            return Stroke(o.optString("t", TOOL_PEN), c, o.optDouble("w", 3.0).toFloat(), pts, o.optDouble("a", 1.0).toFloat(), o.optLong("i", 0L).let { if (it > 0) it else newId() }, o.optString("x"), o.optLong("at"))
        }
    }
}

object Ink {
    /** 펜 굵기: 필압 p(0~1)에 따라 기본 굵기의 30~100%. 파이썬 svg2pdf.pen_width와 같은 식. */
    fun penWidth(w: Float, p: Float) = w * (0.3f + 0.7f * p.coerceIn(0f, 1f))

    /** 쪽에 보이는 필기(순서가 있는 것은 마지막 모습) */
    fun load(f: File): MutableList<Stroke> = Tracks.load(f).strokes.toMutableList()

    /** 빠른 스캔에 쓴 필기를 다듬은 스캔(= 변환한 쪽)의 같은 글자 자리로 옮겨 저장한다. 자리표(ink_map.json)는 엔진이 만든다 */
    fun settle(doc: Doc, p: Page) {
        if (!p.onQuick || !p.scanReady) return
        val s = Tracks.load(p.ink(doc))
        if (!s.blank && p.quickW > 0 && p.widthPx > 0) {
            val g = try { Warp(JSONObject(p.inkMap(doc).readText())) } catch (e: Exception) { null }
            val kx = p.widthPx / p.quickW.toFloat(); val ky = p.heightPx / p.quickH.toFloat()
            Tracks.save(p.ink(doc), Tracks.map(s) { q ->
                val o = q.pts.copyOf()
                for (i in 0 until q.n) {
                    if (g != null) { val (x, y) = g.at(o[3 * i], o[3 * i + 1]); o[3 * i] = x; o[3 * i + 1] = y }
                    else { o[3 * i] *= kx; o[3 * i + 1] *= ky }
                }
                q.with(width = q.width * (kx + ky) / 2, pts = o)
            })
        }
        p.onQuick = false
        Store.save(doc)
    }

    /** 칸마다의 옮김표(quick.remap): 칸 안은 네 꼭짓점 사이를 고르게 */
    private class Warp(o: JSONObject) {
        val w = o.getDouble("w").toFloat(); val h = o.getDouble("h").toFloat()
        val nx = o.getInt("nx"); val ny = o.getInt("ny")
        val p = o.getJSONArray("p").let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }
        fun at(x: Float, y: Float): Pair<Float, Float> {
            val fx = x / w * nx; val fy = y / h * ny
            val i = fx.toInt().coerceIn(0, nx - 1); val j = fy.toInt().coerceIn(0, ny - 1)
            val u = fx - i; val v = fy - j
            fun c(a: Int, b: Int, k: Int) = p[2 * (b * (nx + 1) + a) + k]
            fun m(k: Int) = (1 - u) * (1 - v) * c(i, j, k) + u * (1 - v) * c(i + 1, j, k) + (1 - u) * v * c(i, j + 1, k) + u * v * c(i + 1, j + 1, k)
            return m(0) to m(1)
        }
    }

    fun save(f: File, strokes: List<Stroke>) = Tracks.save(f, Inked(strokes))

    /** 작은 미리보기 그림에 필기를 얹는다. pw×ph = 쪽 크기(필기 좌표) */
    fun onto(b: android.graphics.Bitmap?, f: File, pw: Int, ph: Int): android.graphics.Bitmap? {
        if (pw <= 0 || ph <= 0 || !f.exists()) return b
        val s = load(f)
        if (s.isEmpty()) return b
        // 빈 노트는 그림 파일이 없다 → 흰 종이에
        val out = if (b == null) android.graphics.Bitmap.createBitmap(320, (320L * ph / pw).toInt().coerceIn(1, 1600), android.graphics.Bitmap.Config.ARGB_8888).also { it.eraseColor(-1) }
            else if (b.isMutable) b else b.copy(android.graphics.Bitmap.Config.ARGB_8888, true) ?: return b
        val c = Canvas(out)
        c.scale(out.width / pw.toFloat(), out.height / ph.toFloat())
        for (q in s) draw(c, q)
        return out
    }

    /** 필기만 바탕이 비치는 그림으로(워드 문서에 얹는다). 쓴 것이 없으면 false */
    fun toPng(f: File, pw: Int, ph: Int, out: File): Boolean {
        val s = load(f)
        if (s.isEmpty()) return false
        val k = minOf(1f, 2600f / maxOf(pw, ph))
        val b = android.graphics.Bitmap.createBitmap((pw * k).toInt(), (ph * k).toInt(), android.graphics.Bitmap.Config.ARGB_8888)
        val c = Canvas(b); c.scale(b.width / pw.toFloat(), b.height / ph.toFloat())
        for (q in s) if (!Notes.isOpen(q)) draw(c, q)
        out.outputStream().use { b.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it) }
        b.recycle()
        return true
    }

    fun polyline(pts: FloatArray): Path {
        val p = Path()
        val n = pts.size / 3
        if (n == 0) return p
        p.moveTo(pts[0], pts[1])
        if (n == 1) p.lineTo(pts[0] + 0.01f, pts[1])
        for (i in 1 until n) if (pts[3 * i + 2] < 0) p.moveTo(pts[3 * i], pts[3 * i + 1]) else p.lineTo(pts[3 * i], pts[3 * i + 1])
        return p
    }

    /** 굵기가 변하지 않는 펜(선으로 그린다) */
    /** 점선 펜·도형의 끊는 길이(굵기의 배). 선 끝이 둥글어서 길이 0은 동그란 점이 된다. ""은 1065까지의 점선. 파이썬 svg2pdf.DASHES와 같다 */
    fun dashes(kind: String, w: Float): FloatArray = when (kind) {
        "dot" -> floatArrayOf(0.02f, 2.3f); "dash" -> floatArrayOf(4.2f, 3f); "dashdot" -> floatArrayOf(4.6f, 2.8f, 0.02f, 2.8f); else -> floatArrayOf(2.2f, 2.4f)
    }.let { a -> FloatArray(a.size) { a[it] * w } }

    fun uniform(tool: String) = tool == Stroke.TOOL_TAPE || tool == Stroke.TOOL_HL || tool == Stroke.TOOL_BALL || tool == Stroke.TOOL_DASH

    /** 점마다의 굵기. 파이썬 svg2pdf.stroke_widths와 같은 식(PDF에서도 같은 모양). */
    fun widths(tool: String, pts: FloatArray, w: Float): FloatArray {
        val n = pts.size / 3
        val out = FloatArray(n)
        when (tool) {
            Stroke.TOOL_PENCIL -> for (i in 0 until n) out[i] = w * (0.65f + 0.35f * pts[3 * i + 2].coerceIn(0f, 1f))
            Stroke.TOOL_BRUSH -> {
                // 시작과 끝은 붓끝처럼 가늘게
                val d = FloatArray(n)
                for (i in 1 until n) d[i] = d[i - 1] + hypot(pts[3 * i] - pts[3 * i - 3], pts[3 * i + 1] - pts[3 * i - 2])
                val len = if (n > 0) d[n - 1] else 0f
                val head = min(1.5f * w, 0.3f * len) + 1e-3f
                val tail = min(3f * w, 0.4f * len) + 1e-3f
                for (i in 0 until n) {
                    val p = pts[3 * i + 2].coerceIn(0f, 1f)
                    val a = min(1f, 0.35f + 0.65f * d[i] / head)
                    val b = min(1f, 0.12f + 0.88f * (len - d[i]) / tail)
                    out[i] = w * (0.15f + 1.15f * p) * a * b
                }
                if (n == 1) out[0] = w * 0.6f
            }
            Stroke.TOOL_CALLI -> {
                val raw = FloatArray(n)
                for (i in 0 until n) {
                    val a = max(0, i - 1); val b = min(n - 1, i + 1)
                    val dx = pts[3 * b] - pts[3 * a]; val dy = pts[3 * b + 1] - pts[3 * a + 1]
                    val l = hypot(dx, dy)
                    // 45도로 든 납작한 펜촉: ╲ 방향은 굵고 ╱ 방향은 가늘다
                    raw[i] = if (l < 1e-4f) 0.6f else abs(dx + dy) / l * 0.70711f
                }
                for (i in 0 until n) {
                    var t = 0f; var c = 0
                    for (k in max(0, i - 2)..min(n - 1, i + 2)) { t += raw[k]; c++ }
                    out[i] = w * (0.18f + 0.82f * t / c)
                }
            }
            Stroke.TOOL_PEN -> for (i in 0 until n) out[i] = penWidth(w, pts[3 * i + 2])
            else -> out.fill(w)
        }
        return out
    }

    /**
     * 굵기가 변하는 선의 윤곽. 토막마다 네모를 만들고 모두 같은 방향으로 돌린다.
     * (1050까지는 양옆 가장자리를 한 바퀴 이은 모양에 둥근 끝을 더했는데, 도는 방향이 서로 반대라
     *  겹친 자리가 지워져 획의 양 끝에 하얀 반달이 생겼다)
     */
    fun outline(pts0: FloatArray, w0: FloatArray): Path {
        val path = Path()
        // 너무 촘촘한 점은 솎는다(그리는 속도)
        val keep = IntArray(w0.size)
        var n = 0
        for (i in w0.indices) {
            if (n > 0 && i < w0.size - 1) {
                val k = keep[n - 1]
                if (hypot(pts0[3 * i] - pts0[3 * k], pts0[3 * i + 1] - pts0[3 * k + 1]) < max(0.35f, 0.12f * w0[i])) continue
            }
            keep[n++] = i
        }
        if (n == 0) return path
        fun x(i: Int) = pts0[3 * keep[i]]
        fun y(i: Int) = pts0[3 * keep[i] + 1]
        fun h(i: Int) = w0[keep[i]] / 2
        path.addCircle(x(0), y(0), h(0), Path.Direction.CW)
        if (n == 1) return path
        val m = n - 1
        val ux = FloatArray(m); val uy = FloatArray(m)     // 토막의 방향
        for (i in 0 until m) {
            val dx = x(i + 1) - x(i); val dy = y(i + 1) - y(i); val l = hypot(dx, dy)
            if (l < 1e-4f) { ux[i] = if (i > 0) ux[i - 1] else 1f; uy[i] = if (i > 0) uy[i - 1] else 0f }
            else { ux[i] = dx / l; uy[i] = dy / l }
        }
        for (i in 0 until m) {
            // 완만하게 도는 곳은 이웃 토막과 모서리를 함께 쓰고, 꺾이는 곳은 동그라미로 잇는다
            var ax = ux[i]; var ay = uy[i]; var bx = ax; var by = ay
            if (i > 0 && ux[i] * ux[i - 1] + uy[i] * uy[i - 1] > 0.9f) { ax += ux[i - 1]; ay += uy[i - 1]; val l = hypot(ax, ay); ax /= l; ay /= l }
            if (i < m - 1) {
                if (ux[i] * ux[i + 1] + uy[i] * uy[i + 1] > 0.9f) { bx += ux[i + 1]; by += uy[i + 1]; val l = hypot(bx, by); bx /= l; by /= l }
                else path.addCircle(x(i + 1), y(i + 1), h(i + 1), Path.Direction.CW)
            }
            val ha = h(i); val hb = h(i + 1)
            quad(path, x(i) + ay * ha, y(i) - ax * ha, x(i + 1) + by * hb, y(i + 1) - bx * hb,
                x(i + 1) - by * hb, y(i + 1) + bx * hb, x(i) - ay * ha, y(i) + ax * ha)
        }
        path.addCircle(x(m), y(m), h(m), Path.Direction.CW)
        return path
    }

    /** 네모 하나를 늘 시계 방향(화면에서)으로 더한다 */
    private fun quad(p: Path, x0: Float, y0: Float, x1: Float, y1: Float, x2: Float, y2: Float, x3: Float, y3: Float) {
        val area = x0 * y1 - x1 * y0 + x1 * y2 - x2 * y1 + x2 * y3 - x3 * y2 + x3 * y0 - x0 * y3
        p.moveTo(x0, y0)
        if (area >= 0) { p.lineTo(x1, y1); p.lineTo(x2, y2); p.lineTo(x3, y3) }
        else { p.lineTo(x3, y3); p.lineTo(x2, y2); p.lineTo(x1, y1) }
        p.close()
    }

    private val fill by lazy { Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL } }
    private val line by lazy {
        Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND }
    }
    /** 연필: 종이 결처럼 알갱이마다 진하기가 다른 무늬 */
    private val grain by lazy {
        val r = java.util.Random(5)
        val px = IntArray(96 * 96) { (90 + r.nextInt(150)) shl 24 }
        val b = android.graphics.Bitmap.createBitmap(px, 96, 96, android.graphics.Bitmap.Config.ARGB_8888)
        Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
            shader = android.graphics.BitmapShader(b, android.graphics.Shader.TileMode.REPEAT, android.graphics.Shader.TileMode.REPEAT)
        }
    }
    private var grainColor = 0

    /** 캔버스는 이미 쪽 좌표로 맞춰져 있어야 한다. */
    @Synchronized   // 붓(Paint)을 화면과 미리보기 일꾼이 같이 쓴다
    fun draw(c: Canvas, s: Stroke) {
        if (s.isThing || s.tool == Stroke.TOOL_SHAPE) { Notes.draw(c, s); return }
        if (uniform(s.tool)) {
            line.color = s.color
            line.alpha = (s.alpha * 255).toInt().coerceIn(0, 255)
            line.strokeWidth = s.width
            // 점선: 굵기의 2.2배를 긋고 2.4배를 비운다(둥근 끝이 앞뒤로 반씩 나온다)
            line.pathEffect = if (s.tool == Stroke.TOOL_DASH) android.graphics.DashPathEffect(dashes(s.x, s.width), 0f) else null
            c.drawPath(s.path, line)  // (곱하기 혼합은 하드웨어 가속 화면에서 어둡게 나와 쓰지 않는다)
            line.alpha = 255
            line.pathEffect = null
        } else if (s.tool == Stroke.TOOL_PENCIL) {
            if (grain.colorFilter == null || grainColor != s.color) {
                grainColor = s.color
                grain.colorFilter = android.graphics.PorterDuffColorFilter(s.color or 0xFF000000.toInt(), android.graphics.PorterDuff.Mode.SRC_IN)
            }
            c.drawPath(s.path, grain)
        } else {
            fill.color = s.color
            c.drawPath(s.path, fill)
        }
    }

    /** 고른 획: 상자 대신 획의 둘레를 은은하게(grow: 양쪽으로 번질 폭) */
    @Synchronized
    fun glow(c: Canvas, s: Stroke, grow: Float) {
        line.pathEffect = null
        line.color = Ui.SELECT_PALE
        line.strokeWidth = (if (uniform(s.tool) || s.tool == Stroke.TOOL_SHAPE) s.width else 0f) + 2 * grow
        line.strokeCap = if (s.tool == Stroke.TOOL_TAPE) Paint.Cap.BUTT else Paint.Cap.ROUND
        c.drawPath(s.path, line)
        line.strokeCap = Paint.Cap.ROUND
        line.alpha = 255
    }

    // ───────────── 지우개·올가미 ─────────────

    /** 점(x, y)에서 반지름 r 안에 획이 닿는가 */
    fun hits(s: Stroke, x: Float, y: Float, r: Float): Boolean {
        if (!s.bounds.let { x >= it.left - r && x <= it.right + r && y >= it.top - r && y <= it.bottom + r }) return false
        val n = s.n
        if (s.isBox) { val q = FloatArray(8) { s.pts[it / 2 * 3 + it % 2] }; return inside(q, x, y) }
        val half = s.width / 2
        if (n == 1) return hypot(s.pts[0] - x, s.pts[1] - y) <= r + half
        for (i in 1 until n) {
            if (s.pts[3 * i + 2] < 0) continue      // 펜을 뗀 사이(도형)
            if (segDist(x, y, s.pts[3 * i - 3], s.pts[3 * i - 2], s.pts[3 * i], s.pts[3 * i + 1]) <= r + half) return true
        }
        return false
    }

    fun segDist(px: Float, py: Float, ax: Float, ay: Float, bx: Float, by: Float): Float {
        val dx = bx - ax
        val dy = by - ay
        val l2 = dx * dx + dy * dy
        val t = if (l2 < 1e-6f) 0f else (((px - ax) * dx + (py - ay) * dy) / l2).coerceIn(0f, 1f)
        return hypot(px - (ax + t * dx), py - (ay + t * dy))
    }

    fun inside(poly: FloatArray, x: Float, y: Float): Boolean {
        val n = poly.size / 2
        var c = false
        var j = n - 1
        for (i in 0 until n) {
            val xi = poly[2 * i]
            val yi = poly[2 * i + 1]
            val xj = poly[2 * j]
            val yj = poly[2 * j + 1]
            if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi + 1e-9f) + xi) c = !c
            j = i
        }
        return c
    }

    /**
     * 올가미로 고른 획: 길이의 1/5만 안에 들어와도 고른다(1050까지는 절반).
     * 그런 획이 없으면 조금이라도 걸친 획을 고른다.
     */
    fun lassoSelect(strokes: List<Stroke>, poly: FloatArray): Set<Int> {
        if (poly.size < 6) return emptySet()
        val out = mutableSetOf<Int>()
        val touch = mutableSetOf<Int>()
        for ((k, s0) in strokes.withIndex()) {
            val f = insideShare(s0, poly)
            if (f >= 0.2f) out.add(k) else if (f > 0f) touch.add(k)
        }
        return if (out.isEmpty()) touch else out
    }

    /** 획의 길이 가운데 poly 안에 든 몫(0~1) */
    fun insideShare(s: Stroke, poly: FloatArray): Float {
        val q = densify(s.pts, max(3f, s.width))
        val n = q.size / 3
        var inn = 0
        for (i in 0 until n) if (inside(poly, q[3 * i], q[3 * i + 1])) inn++
        return if (n == 0) 0f else inn.toFloat() / n
    }

    /** 점 사이가 step보다 멀면 사이를 채운다(곧은 선은 점이 둘뿐이라 가운데를 고르거나 지울 수 없었다) */
    fun densify(pts: FloatArray, step: Float): FloatArray {
        val n = pts.size / 3
        var total = min(n, 1)
        val cnt = IntArray(n)
        for (i in 1 until n) {
            cnt[i] = max(1, kotlin.math.ceil(hypot(pts[3 * i] - pts[3 * i - 3], pts[3 * i + 1] - pts[3 * i - 2]) / step).toInt()).coerceAtMost(2000)
            total += cnt[i]
        }
        if (total == n) return pts
        val out = FloatArray(3 * total)
        for (k in 0 until 3) out[k] = pts[k]
        var o = 1
        for (i in 1 until n) for (j in 1..cnt[i]) {
            val t = j.toFloat() / cnt[i]
            for (k in 0 until 3) out[3 * o + k] = pts[3 * i - 3 + k] + t * (pts[3 * i + k] - pts[3 * i - 3 + k])
            o++
        }
        return out
    }

    /** 획에서 gone(x, y)인 자리를 빼고 남은 조각들. 빠진 곳이 없으면 null */
    fun cut(s: Stroke, step: Float, gone: (Float, Float) -> Boolean): List<Stroke>? {
        val q = densify(s.pts, step)
        val n = q.size / 3
        val out = mutableListOf<Stroke>()
        var start = -1
        var any = false
        fun flush(end: Int) {
            if (start >= 0 && end - start >= 2) out += s.with(pts = q.copyOfRange(3 * start, 3 * end))
            start = -1
        }
        for (i in 0 until n) if (gone(q[3 * i], q[3 * i + 1])) { any = true; flush(i) } else if (start < 0) start = i
        flush(n)
        return if (any) out else null
    }

    // ───────────── 도형 보정 ─────────────

    /**
     * 손으로 그린 획을 반듯한 도형으로 바꾼다(직선, 원·타원, 삼각형, 사각형, 다각형, 꺾은선).
     * 알아볼 수 없으면 null. 결과 획은 필압을 평균값으로 고르게 맞춘다.
     */
    fun recognize(s: Stroke): Stroke? {
        val n = s.n
        if (n < 4) return null
        val xs = FloatArray(n) { s.pts[3 * it] }
        val ys = FloatArray(n) { s.pts[3 * it + 1] }
        var p = 0f
        for (i in 0 until n) p += s.pts[3 * i + 2]
        p /= n
        var len = 0f
        for (i in 1 until n) len += hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
        if (len < 12f) return null
        val gap = hypot(xs[n - 1] - xs[0], ys[n - 1] - ys[0])

        fun make(vararg q: Float): Stroke {
            val out = FloatArray(q.size / 2 * 3)
            for (i in 0 until q.size / 2) {
                out[3 * i] = q[2 * i]; out[3 * i + 1] = q[2 * i + 1]; out[3 * i + 2] = p
            }
            return Stroke(s.tool, s.color, s.width, out, s.alpha)
        }

        // 1) 직선
        var dev = 0f
        for (i in 0 until n) dev = max(dev, segDist(xs[i], ys[i], xs[0], ys[0], xs[n - 1], ys[n - 1]))
        if (gap > 0.85f * len && dev < max(0.05f * len, 4f)) {
            var x0 = xs[0]; var y0 = ys[0]; var x1 = xs[n - 1]; var y1 = ys[n - 1]
            val ang = Math.toDegrees(atan2((y1 - y0).toDouble(), (x1 - x0).toDouble()))
            val a = ((ang % 180) + 180) % 180
            if (a < 5 || a > 175) { val m = (y0 + y1) / 2; y0 = m; y1 = m }       // 수평으로
            else if (abs(a - 90) < 5) { val m = (x0 + x1) / 2; x0 = m; x1 = m }    // 수직으로
            return make(x0, y0, x1, y1)
        }

        val closed = gap < max(0.18f * len, 10f)
        if (closed) {
            // 2) 원·타원: 중심에서의 거리가 고른가
            var cx = 0f; var cy = 0f
            for (i in 0 until n) { cx += xs[i]; cy += ys[i] }
            cx /= n; cy /= n
            // 주축 방향(공분산)
            var sxx = 0f; var syy = 0f; var sxy = 0f
            for (i in 0 until n) {
                val dx = xs[i] - cx; val dy = ys[i] - cy
                sxx += dx * dx; syy += dy * dy; sxy += dx * dy
            }
            var th = 0.5f * atan2(2 * sxy, sxx - syy)
            if (abs(Math.toDegrees(th.toDouble())) < 8) th = 0f
            if (abs(abs(Math.toDegrees(th.toDouble())) - 90) < 8) th = 0f
            val ct = cos(th); val st = sin(th)
            // 반지름: 끝점 하나에 끌려가지 않게 평균 제곱으로(타원 위의 고른 점이면 cos² 평균이 1/2)
            var su = 0f; var sv = 0f
            for (i in 0 until n) {
                val u = (xs[i] - cx) * ct + (ys[i] - cy) * st
                val v = -(xs[i] - cx) * st + (ys[i] - cy) * ct
                su += u * u; sv += v * v
            }
            var ra = sqrt(2 * su / n); var rb = sqrt(2 * sv / n)
            if (ra > 3 && rb > 3) {
                var err = 0f
                for (i in 0 until n) {
                    val u = (xs[i] - cx) * ct + (ys[i] - cy) * st
                    val v = -(xs[i] - cx) * st + (ys[i] - cy) * ct
                    err += abs(sqrt((u / ra) * (u / ra) + (v / rb) * (v / rb)) - 1f)
                }
                err /= n
                val corners = corners(xs, ys, true, 0.06f * len)
                if (err < 0.1f && corners.size !in 3..5 || err < 0.07f) {
                    if (abs(ra - rb) < 0.1f * max(ra, rb)) { val r = (ra + rb) / 2; ra = r; rb = r }
                    val m = 72
                    val q = FloatArray(2 * (m + 1))
                    for (k in 0..m) {
                        val a = 2 * Math.PI.toFloat() * k / m
                        val u = ra * cos(a); val v = rb * sin(a)
                        q[2 * k] = cx + u * ct - v * st
                        q[2 * k + 1] = cy + u * st + v * ct
                    }
                    return make(*q)
                }
            }
            // 3) 다각형
            val c = corners(xs, ys, true, 0.06f * len)
            if (c.size in 3..8) {
                if (c.size == 4) {
                    // 거의 직사각형이면 반듯하게
                    var axis = true
                    for (k in 0 until 4) {
                        val a = c[k]; val b = c[(k + 1) % 4]
                        val ang = Math.toDegrees(atan2((ys[b] - ys[a]).toDouble(), (xs[b] - xs[a]).toDouble()))
                        val m = ((ang % 90) + 90) % 90
                        if (m > 10 && m < 80) axis = false
                    }
                    if (axis) {
                        var l = Float.MAX_VALUE; var t = Float.MAX_VALUE; var r = -Float.MAX_VALUE; var b = -Float.MAX_VALUE
                        for (k in c) { l = min(l, xs[k]); r = max(r, xs[k]); t = min(t, ys[k]); b = max(b, ys[k]) }
                        return make(l, t, r, t, r, b, l, b, l, t)
                    }
                }
                val q = FloatArray(2 * (c.size + 1))
                for ((k, i) in c.withIndex()) { q[2 * k] = xs[i]; q[2 * k + 1] = ys[i] }
                q[2 * c.size] = xs[c[0]]; q[2 * c.size + 1] = ys[c[0]]
                return make(*q)
            }
            return null
        }
        // 4) 꺾은선(열린 도형): 꼭짓점 몇 개로 잘 설명되면
        val c = corners(xs, ys, false, 0.04f * len)
        if (c.size in 3..6) {
            val q = FloatArray(2 * c.size)
            for ((k, i) in c.withIndex()) { q[2 * k] = xs[i]; q[2 * k + 1] = ys[i] }
            return make(*q)
        }
        return null
    }

    /** 더글러스-포이커로 꼭짓점 찾기. closed면 시작점과 가장 먼 점에서 둘로 나눠 잡는다. 돌려주는 값: 점 번호 */
    private fun corners(xs: FloatArray, ys: FloatArray, closed: Boolean, eps: Float): List<Int> {
        val n = xs.size
        fun dp(a: Int, b: Int, out: MutableList<Int>) {
            var best = -1
            var bd = eps
            for (i in a + 1 until b) {
                val d = segDist(xs[i], ys[i], xs[a], ys[a], xs[b], ys[b])
                if (d > bd) { bd = d; best = i }
            }
            if (best >= 0) {
                dp(a, best, out)
                out.add(best)
                dp(best, b, out)
            }
        }
        if (!closed) {
            val out = mutableListOf(0)
            dp(0, n - 1, out)
            out.add(n - 1)
            return out
        }
        var far = 0
        var fd = 0f
        for (i in 0 until n) {
            val d = hypot(xs[i] - xs[0], ys[i] - ys[0])
            if (d > fd) { fd = d; far = i }
        }
        val out = mutableListOf(0)
        dp(0, far, out)
        out.add(far)
        dp(far, n - 1, out)
        // 시작점이 실제 꼭짓점이 아닐 수 있다: 이웃 꼭짓점과 거의 일직선이면 뺀다
        val res = out.distinct().toMutableList()
        if (res.size >= 4) {
            val a = res[res.size - 1]; val b = res[1]
            if (segDist(xs[0], ys[0], xs[a], ys[a], xs[b], ys[b]) < eps) res.removeAt(0)
        }
        return res
    }
}
