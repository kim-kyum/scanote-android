package app.scanote

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.net.Uri
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sin

/**
 * 펜 획이 아닌 필기(1066): 도형 · 가림 테이프 · 글상자 · 사진.
 * 모두 Stroke 하나로 들고 다닌다 → 되돌리기·장면·올가미·복사·내보내기가 펜 획과 똑같이 된다.
 * 자리는 점(pts)에 그대로 있어서 옮기고 키우고 돌려도 저절로 맞는다.
 *   도형: 꺾은선. 필압이 0보다 작은 점은 '펜을 떼고 그 자리로'. x = {"f": 채움 색, "fa": 채움 진하기, "d": dot·dash·dashdot, "k": 종류}
 *   테이프: 두 점. x = "open"이면 떼어 놓은 것
 *   글상자·사진: 네 모서리를 도는 다섯 점(왼쪽 위에서 시작). 글상자 x = {"s": 글, "ln": [줄…]}, width = 글자 크기. 사진 x = 파일 이름
 */
object Notes {
    const val FONT = "Pretendard"
    const val PITCH = 1.4f          // 줄 사이(글자 크기의 배). 파이썬 svg2pdf.draw_note와 같다
    const val BASE = 1.05f          // 첫 줄의 기준선

    @Volatile private var app: Context? = null
    fun init(c: Context) { app = c.applicationContext }

    val face: Typeface by lazy {
        try { Typeface.createFromAsset(app!!.assets, "fonts/Pretendard-Regular.ttf") } catch (_: Exception) { Typeface.DEFAULT }
    }

    // ───────────── 사진 ─────────────

    fun picDir(c: Context) = File(c.filesDir, "notepics").apply { mkdirs() }

    private val pics = object : android.util.LruCache<String, Bitmap>(40 * 1024) { override fun sizeOf(k: String, v: Bitmap) = v.byteCount / 1024 }

    fun picture(name: String): Bitmap? = pics.get(name) ?: try {
        BitmapFactory.decodeFile(File(picDir(app!!), name).absolutePath)?.also { pics.put(name, it) }
    } catch (_: Throwable) { null }

    /** 고른 사진을 앱 폴더로(긴 변 1800px까지, 바로 세워서). 파일 이름을 돌려준다 */
    fun take(c: Context, u: Uri): String? = try {
        val raw = c.contentResolver.openInputStream(u)!!.use { it.readBytes() }
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(raw, 0, raw.size, o)
        var s = 1
        while (max(o.outWidth, o.outHeight) / (s * 2) >= 1800) s *= 2
        var b = BitmapFactory.decodeByteArray(raw, 0, raw.size, BitmapFactory.Options().apply { inSampleSize = s })!!
        val deg = try { when (android.media.ExifInterface(raw.inputStream()).getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, 1)) { 6 -> 90f; 3 -> 180f; 8 -> 270f; else -> 0f } } catch (_: Exception) { 0f }
        val k = min(1f, 1800f / max(b.width, b.height))
        if (k < 1f || deg != 0f) b = Bitmap.createBitmap(b, 0, 0, b.width, b.height, Matrix().apply { postScale(k, k); postRotate(deg) }, true)
        val clear = b.hasAlpha()
        val name = "${Store.newId()}." + if (clear) "png" else "jpg"
        File(picDir(c), name).outputStream().use { b.compress(if (clear) Bitmap.CompressFormat.PNG else Bitmap.CompressFormat.JPEG, 92, it) }
        pics.put(name, b)
        name
    } catch (e: Throwable) { android.util.Log.e(Pipeline.TAG, "note picture", e); null }

    // ───────────── 만들기 ─────────────

    fun ring(x: Float, y: Float, w: Float, h: Float) = floatArrayOf(x, y, 1f, x + w, y, 1f, x + w, y + h, 1f, x, y + h, 1f, x, y, 1f)

    fun textWidth(s: Stroke) = hypot(s.pts[3] - s.pts[0], s.pts[4] - s.pts[1])
    fun boxHeight(s: Stroke) = hypot(s.pts[9] - s.pts[0], s.pts[10] - s.pts[1])

    fun words(s: Stroke): String = try { JSONObject(s.x).optString("s") } catch (_: Exception) { "" }
    private fun lines(s: Stroke): List<String> = try { JSONObject(s.x).getJSONArray("ln").let { a -> List(a.length()) { a.getString(it) } } } catch (_: Exception) { emptyList() }

    /** 너비 w에 맞춰 줄을 나눈다. 화면에서 나눈 그대로를 적어 두어 PDF에서도 줄이 같다 */
    fun wrap(text: String, size: Float, w: Float): List<String> {
        val k = 48f / size      // 아주 작은 글자에서도 너비를 고르게 재려고
        val p = TextPaint(Paint.ANTI_ALIAS_FLAG or Paint.LINEAR_TEXT_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply { typeface = face; textSize = 48f }
        @Suppress("DEPRECATION")
        val l = StaticLayout(text, p, max(48, (w * k).toInt()), Layout.Alignment.ALIGN_NORMAL, 1f, 0f, false)
        return List(l.lineCount) { text.substring(l.getLineStart(it), l.getLineEnd(it)).trimEnd('\n', ' ') }
    }

    /** 글을 바꾸거나 크기를 바꾼 글상자. 왼쪽 위와 기울기는 그대로, 높이는 줄 수대로 */
    fun text(old: Stroke, t: String, size: Float = old.width, color: Int = old.color, w: Float = textWidth(old)): Stroke {
        val ln = wrap(t, size, w)
        val h = max(1, ln.size) * PITCH * size
        val d = max(1e-3f, textWidth(old))
        val ux = (old.pts[3] - old.pts[0]) / d; val uy = (old.pts[4] - old.pts[1]) / d
        val x = old.pts[0]; val y = old.pts[1]
        val q = floatArrayOf(x, y, 1f, x + ux * w, y + uy * w, 1f, x + ux * w - uy * h, y + uy * w + ux * h, 1f, x - uy * h, y + ux * h, 1f, x, y, 1f)
        return old.with(pts = q, width = size, color = color, x = JSONObject().put("s", t).put("ln", JSONArray(ln)).toString())
    }

    fun newText(x: Float, y: Float, w: Float, size: Float, color: Int) =
        Stroke(Stroke.TOOL_TEXT, color, size, ring(x, y, w, PITCH * size), x = JSONObject().put("s", "").put("ln", JSONArray()).toString())

    // ───────────── 그리기(쪽 좌표) ─────────────

    private val tp = TextPaint(Paint.ANTI_ALIAS_FLAG or Paint.LINEAR_TEXT_FLAG or Paint.SUBPIXEL_TEXT_FLAG)
    private val pic = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val pen = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val area = Paint(Paint.ANTI_ALIAS_FLAG)

    fun draw(c: Canvas, s: Stroke) {
        when (s.tool) {
            Stroke.TOOL_TEXT -> {
                c.save(); place(c, s, 1f, 1f)
                tp.typeface = face; tp.textSize = s.width; tp.color = s.color
                for ((k, t) in lines(s).withIndex()) c.drawText(t, 0f, (BASE + PITCH * k) * s.width, tp)
                c.restore()
            }
            Stroke.TOOL_PIC -> {
                val b = picture(s.x)
                if (b == null) { area.color = 0x22000000; c.drawPath(s.path, area); return }
                c.save(); place(c, s, textWidth(s) / b.width, boxHeight(s) / b.height)
                c.drawBitmap(b, 0f, 0f, pic)
                c.restore()
            }
            Stroke.TOOL_TAPE -> tape(c, s)
            Stroke.TOOL_SHAPE -> shape(c, s)
        }
    }

    /** 상자의 왼쪽 위를 원점으로, 가로 변을 x축으로 */
    private fun place(c: Canvas, s: Stroke, kx: Float, ky: Float) {
        c.translate(s.pts[0], s.pts[1])
        c.rotate((atan2(s.pts[4] - s.pts[1], s.pts[3] - s.pts[0]) * 180 / PI).toFloat())
        c.scale(kx, ky)
    }

    fun isOpen(s: Stroke) = s.tool == Stroke.TOOL_TAPE && s.x == "open"

    private fun tape(c: Canvas, s: Stroke) {
        val a = s.pts; val dx = a[3] - a[0]; val dy = a[4] - a[1]
        val len = hypot(dx, dy); if (len < 0.5f) return
        c.save()
        c.translate(a[0], a[1]); c.rotate((atan2(dy, dx) * 180 / PI).toFloat())
        val h = s.width / 2
        if (isOpen(s)) {        // 떼어 놓은 테이프: 밑의 글이 보이게 둘레만
            pen.color = s.color or 0xFF000000.toInt(); pen.strokeWidth = max(2f, s.width * 0.07f); pen.pathEffect = DashPathEffect(floatArrayOf(s.width * 0.22f, s.width * 0.16f), 0f)
            c.drawRect(0f, -h, len, h, pen); pen.pathEffect = null; pen.alpha = 255
        } else {
            area.color = s.color or 0xFF000000.toInt()
            c.drawRect(0f, -h, len, h, area)
            c.clipRect(0f, -h, len, h)
            pen.color = 0x26FFFFFF; pen.strokeWidth = s.width * 0.14f      // 빗금: 글과 헷갈리지 않는 테이프 무늬
            var x = -s.width
            while (x < len + s.width) { c.drawLine(x, h, x + s.width, -h, pen); x += s.width * 0.42f }
        }
        c.restore()
    }

    private fun shape(c: Canvas, s: Stroke) {
        val o = try { JSONObject(s.x) } catch (_: Exception) { JSONObject() }
        o.optString("f").takeIf { it.isNotEmpty() }?.let {
            area.color = Color.parseColor(it); area.alpha = (255 * o.optDouble("fa", 1.0)).toInt(); c.drawPath(s.path, area); area.alpha = 255
        }
        pen.color = s.color; pen.strokeWidth = s.width
        pen.strokeCap = Paint.Cap.ROUND; pen.strokeJoin = Paint.Join.MITER; pen.strokeMiter = 6f
        val head = o.optInt("h", 0)           // 화살촉이 시작되는 점. 점선이어도 촉은 이어 그린다
        val dash = o.optString("d")
        if (dash.isNotEmpty()) {
            pen.pathEffect = DashPathEffect(Ink.dashes(dash, s.width), 0f)
            c.drawPath(if (head > 0) Ink.polyline(s.pts.copyOf(3 * head)) else s.path, pen)
            pen.pathEffect = null
            if (head > 0) c.drawPath(Ink.polyline(s.pts.copyOfRange(3 * head, s.pts.size)), pen)
        } else c.drawPath(s.path, pen)
        pen.strokeCap = Paint.Cap.BUTT
    }

    // ───────────── 도형 ─────────────

    /** 도형 도구의 지금 설정 */
    class Kind(val id: String, val name: String)
    val KINDS = listOf(Kind("line", "직선"), Kind("arrow", "화살표"), Kind("both", "양쪽 화살표"), Kind("rect", "사각형"), Kind("round", "둥근 사각형"), Kind("oval", "원"),
        Kind("tri", "삼각형"), Kind("rtri", "직각삼각형"), Kind("para", "평행사변형"), Kind("dia", "마름모"), Kind("penta", "오각형"), Kind("hexa", "육각형"),
        Kind("star", "별"), Kind("brace", "중괄호"), Kind("axes", "좌표축"), Kind("curve", "포물선"), Kind("sine", "사인 곡선"), Kind("bubble", "말풍선"))
    private val LINES = setOf("line", "arrow", "both")
    fun isLine(kind: String) = kind in LINES
    /** 안을 칠할 수 있는가 */
    fun closed(kind: String) = kind !in LINES && kind !in setOf("brace", "axes", "curve", "sine")

    /** 곧은 선의 각도 맞춤: 0·45·90도 가까이면 딱 붙인다. 끝점을 돌려준다 */
    fun straight(x0: Float, y0: Float, x1: Float, y1: Float, near: Float = 5f): FloatArray {
        val a = atan2(y1 - y0, x1 - x0) * 180 / PI; val l = hypot(x1 - x0, y1 - y0)
        val t = round(a / 45) * 45
        if (abs(a - t) > near) return floatArrayOf(x1, y1)
        return floatArrayOf(x0 + (l * cos(t * PI / 180)).toFloat(), y0 + (l * sin(t * PI / 180)).toFloat())
    }

    /** 돌리기 자석: 0·90·180·270도 가까이(양쪽 2.5도, 모두 5도 폭: 사용자, 1066)면 그 각도로. 도 */
    fun magnet(deg: Float, near: Float = 2.5f): Float { val t = round(deg / 90) * 90; return if (abs(deg - t) <= near) t else deg }

    /** (x0,y0)에서 (x1,y1)까지 끌어 만든 도형. even = 가로세로를 같게 */
    fun shape(kind: String, x0: Float, y0: Float, x1: Float, y1: Float, color: Int, width: Float, fill: Int = 0, dash: String = "", even: Boolean = false, snap: Boolean = true): Stroke {
        val q = ArrayList<Float>()
        fun p(x: Float, y: Float, up: Boolean = false) { q += x; q += y; q += if (up) -1f else 1f }
        var head = 0
        if (kind in LINES) {
            val (ex, ey) = if (snap) straight(x0, y0, x1, y1).let { it[0] to it[1] } else x1 to y1
            val l = max(1e-3f, hypot(ex - x0, ey - y0)); val ux = (ex - x0) / l; val uy = (ey - y0) / l
            p(x0, y0); p(ex, ey)
            fun tip(tx: Float, ty: Float, d: Float) {
                val a = min(l * 0.45f, 9f + 4.2f * width); val b = a * 0.5f
                p(tx - d * ux * a - uy * b, ty - d * uy * a + ux * b, true); p(tx, ty); p(tx - d * ux * a + uy * b, ty - d * uy * a - ux * b)
            }
            if (kind != "line") { head = 2; tip(ex, ey, 1f) }
            if (kind == "both") tip(x0, y0, -1f)
        } else {
            var w = x1 - x0; var h = y1 - y0
            if (even || snap && kind in setOf("rect", "oval", "round") && abs(abs(w) - abs(h)) < 0.06f * max(abs(w), abs(h))) { val m = max(abs(w), abs(h)); w = if (w < 0) -m else m; h = if (h < 0) -m else m }
            val l = min(x0, x0 + w); val t = min(y0, y0 + h); w = abs(w); h = abs(h)
            val cx = l + w / 2; val cy = t + h / 2
            fun poly(vararg v: Float) { for (i in 0 until v.size / 2) p(l + w * v[2 * i], t + h * v[2 * i + 1]); p(l + w * v[0], t + h * v[1]) }
            fun ngon(n: Int) { val v = FloatArray(2 * n); for (i in 0 until n) { val a = -PI / 2 + 2 * PI * i / n; v[2 * i] = (0.5 + 0.5 * cos(a)).toFloat(); v[2 * i + 1] = (0.5 + 0.5 * sin(a)).toFloat() }; poly(*v) }
            fun arc(ax: Float, ay: Float, r: Float, a0: Int) { for (i in 0..8) { val a = (a0 + i * 11.25) * PI / 180; p(ax + (r * cos(a)).toFloat(), ay + (r * sin(a)).toFloat()) } }
            when (kind) {
                "oval" -> for (i in 0..72) { val a = 2 * PI * i / 72; p(cx + (w / 2 * cos(a)).toFloat(), cy + (h / 2 * sin(a)).toFloat()) }
                "round" -> { val r = 0.18f * min(w, h); arc(l + w - r, t + r, r, -90); arc(l + w - r, t + h - r, r, 0); arc(l + r, t + h - r, r, 90); arc(l + r, t + r, r, 180); p(l + w - r, t) }
                "tri" -> poly(0.5f, 0f, 1f, 1f, 0f, 1f)
                "rtri" -> poly(0f, 0f, 1f, 1f, 0f, 1f)
                "para" -> poly(0.25f, 0f, 1f, 0f, 0.75f, 1f, 0f, 1f)
                "dia" -> poly(0.5f, 0f, 1f, 0.5f, 0.5f, 1f, 0f, 0.5f)
                "penta" -> ngon(5)
                "hexa" -> poly(0.25f, 0f, 0.75f, 0f, 1f, 0.5f, 0.75f, 1f, 0.25f, 1f, 0f, 0.5f)
                "star" -> { val v = FloatArray(20); for (i in 0 until 10) { val a = -PI / 2 + PI * i / 5; val r = if (i % 2 == 0) 0.5 else 0.2; v[2 * i] = (0.5 + r * cos(a)).toFloat(); v[2 * i + 1] = (0.5 + r * sin(a)).toFloat() }; poly(*v) }
                "bubble" -> poly(0f, 0f, 1f, 0f, 1f, 0.75f, 0.42f, 0.75f, 0.2f, 1f, 0.22f, 0.75f, 0f, 0.75f)
                "brace" -> for (i in 0..60) {       // {  : 위에서 아래로, 가운데가 왼쪽으로 뾰족
                    val u = i / 60f; val v = if (u < 0.5f) u * 2 else (1 - u) * 2
                    fun s(a: Float) = a.coerceIn(0f, 1f).let { it * it * (3 - 2 * it) }
                    p(l + w * (1f - 0.5f * s(v / 0.22f) - 0.5f * s((v - 0.78f) / 0.22f)), t + h * u)
                }
                "curve" -> for (i in 0..60) { val u = i / 30f - 1; p(cx + u * w / 2, if (y1 >= y0) t + h * u * u else t + h - h * u * u).let { } }
                "sine" -> for (i in 0..96) { val u = i / 96f; p(l + w * u, cy - (h / 2 * sin(2 * PI * u)).toFloat()) }
                "axes" -> {
                    val a = min(0.12f * min(w, h), 9f + 4.2f * width); val b = a * 0.5f
                    p(l, cy); p(l + w, cy); p(cx, t + h, true); p(cx, t); head = 4
                    p(l + w - a, cy - b, true); p(l + w, cy); p(l + w - a, cy + b)
                    p(cx - b, t + a, true); p(cx, t); p(cx + b, t + a)
                }
                else -> poly(0f, 0f, 1f, 0f, 1f, 1f, 0f, 1f)
            }
        }
        val o = JSONObject().put("k", kind)
        if (fill != 0 && closed(kind)) o.put("f", String.format("#%06x", fill and 0xffffff)).put("fa", (fill ushr 24) / 255.0)
        if (dash.isNotEmpty()) o.put("d", dash)
        if (head > 0) o.put("h", head)
        return Stroke(Stroke.TOOL_SHAPE, color, width, q.toFloatArray(), x = o.toString())
    }

    /** 부분 지우개가 닿은 도형: 선마다 나눈 펜 획으로 */
    fun loosen(s: Stroke): List<Stroke> {
        val dash = try { JSONObject(s.x).optString("d") } catch (_: Exception) { "" }
        val out = ArrayList<Stroke>()
        var from = 0
        for (i in 1..s.n) if (i == s.n || s.pts[3 * i + 2] < 0) {
            val q = s.pts.copyOfRange(3 * from, 3 * i); for (k in 0 until q.size / 3) q[3 * k + 2] = 1f
            out += Stroke(if (dash.isNotEmpty()) Stroke.TOOL_DASH else Stroke.TOOL_BALL, s.color, s.width, q, s.alpha, s.id, dash, s.at)
            from = i
        }
        return out
    }
}
