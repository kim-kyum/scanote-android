package app.scanote

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.pdf.PdfRenderer
import android.media.ExifInterface
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.View
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * 한 쪽을 보여 주고 그 위에 필기하는 화면.
 *  - 두 손가락: 확대·축소·이동, 한 손가락: 이동(확대했을 때만), 손가락 두 번 톡: 맞춤 ↔ 2배
 *    모두 조금 움직여서는 시작하지 않는다. 펜을 쓰는 중과 직후에는 한 손가락 이동을 막고 두 손가락도 크게 움직여야 한다.
 *  - 고정(locked): 확대와 이동을 아예 막는다
 *  - 펜(스타일러스): 필기. 펜이 닿아 있는 동안 손(손바닥) 터치는 무시한다.
 *  - S펜 옆 버튼을 누른 채 쓰거나 펜 뒤쪽(지우개 끝)으로 문지르면 지우개
 *  - 펜을 그은 끝에서 잠깐 멈추면 반듯한 도형으로 바뀐다
 */
@SuppressLint("ViewConstructor")
class PageView(ctx: Context) : View(ctx) {
    enum class Mode { VECTOR, SCAN, PHOTO }

    interface Callback {
        fun onInkChanged()
        fun onSelectionChanged(count: Int)
        /** 순서가 바뀌었다(적기 시작·끝, 넘기기, 되돌리기) */
        fun onOrder() {}
        /** 재생하는 중에 쪽을 톡 눌렀다(+1 다음, -1 앞) */
        fun onShowTap(dir: Int) {}
        /** 글상자 도구로 눌렀다: 있는 글상자 [old]를 고치거나, (x, y)에 너비 w의 새 글상자 */
        fun onNoteText(old: Stroke?, x: Float, y: Float, w: Float) {}
        /** 필기가 보이는 쪽을 손가락으로 톡 눌렀다 */
        fun onPageTap(x: Float, y: Float) {}
        /** 손가락 n개로 톡 쳤다(둘 = 되돌리기, 셋 = 다시 하기) */
        fun onFingers(n: Int) {}
        /** 필기를 감춘 보기(변환이 끝난 쪽의 스캔)에 펜을 댔다 */
        fun onInkBlocked() {}
        /** 옆으로 밀어 넘길 쪽이 있는가(+1 다음, -1 앞). 설정에서 껐으면 언제나 null */
        fun canTurn(dir: Int): Boolean? = null
        /** 옆으로 밀어 쪽을 넘겼다 */
        fun onTurn(dir: Int) {}
        /** 고르기 도구: 쪽 좌표 (x, y)를 톡 눌렀다 */
        fun onSelectTap(x: Float, y: Float) {}
        /** 고르기 도구: 쪽 좌표 (x, y)를 길게 눌렀다(글자를 고치지 않고 고르기만) */
        fun onSelectHold(x: Float, y: Float) {}
        /** 고르기 도구: 펜(또는 길게 누른 손가락)으로 (x0,y0)에서 (x1,y1)까지 끌었다(글자 범위 고르기) */
        fun onSelectDrag(x0: Float, y0: Float, x1: Float, y1: Float, done: Boolean) {}
        /** 고르기 도구: 고른 것을 (dx, dy)만큼 끌어 옮겼다 */
        fun onSelectMoved(dx: Float, dy: Float) {}
        /** 고르기 도구: 고른 것을 (ax, ay)를 그대로 두고 k배로 키우거나 줄였다 */
        fun onSelectScaled(k: Float, ax: Float, ay: Float) {}
        /** 고르기 도구: 고른 것을 (cx, cy) 둘레로 deg도 돌렸다(시계 방향) */
        fun onSelectTurned(deg: Float, cx: Float, cy: Float) {}
        /** 표의 선을 끌었다: row면 i번째 가로선, 아니면 i번째 세로선을 d만큼 */
        fun onGuide(row: Boolean, i: Int, d: Float) {}
        /** 고르기 도구: 쪽 좌표 (x, y)를 두 번 톡(글자면 그 문단을 바로 고치기) */
        fun onSelectDoubleTap(x: Float, y: Float) {}
    }

    /** 확대·이동이 바뀔 때(문단 고치기 칸이 쪽을 따라가게) */
    var onViewChanged: (() -> Unit)? = null

    /** 쪽 좌표의 상자 → 화면 좌표 */
    fun pageToView(r: RectF): RectF { val o = RectF(r); m.mapRect(o); return o }

    /** 쪽 좌표 1 = 화면 몇 px */
    fun viewScale(): Float = scale()

    /** 쪽 좌표 상자의 바탕색(가장 많은 색). 글 칸이 색칠한 표 칸·상자 위에서도 어색하지 않게 */
    fun paperAt(r: RectF): Int {
        val b = snapshot(r, RectF()) ?: return Color.WHITE
        val n = HashMap<Int, Int>()
        val sx = max(1, b.width / 24); val sy = max(1, b.height / 16)
        for (y in 0 until b.height step sy) for (x in 0 until b.width step sx) {
            val c = b.getPixel(x, y)
            if (Color.alpha(c) > 250) n[c] = (n[c] ?: 0) + 1
        }
        return n.maxByOrNull { it.value }?.key ?: Color.WHITE
    }

    /** 쪽 좌표의 상자가 화면 밖이면 보이게 민다 */
    fun reveal(r: RectF) {
        val v = pageToView(r)
        val g = Ui.dp(context, 24f)
        val dx = if (v.left < g) g - v.left else if (v.right > width - g) maxOf(width - g - v.right, g - v.left) else 0f
        val dy = if (v.top < g) g - v.top else if (v.bottom > height - g) maxOf(height - g - v.bottom, g - v.top) else 0f
        if (dx == 0f && dy == 0f) return
        m.postTranslate(dx, dy)
        clampPan(); afterMove()
    }

    /** 쪽 그림에서 상자 자리를 오려 온다(글 속에 놓인 그림을 글 칸 안에서도 보여 주게) */
    fun cropPage(r: RectF): Bitmap? {
        val b = base ?: return null
        val k = b.width / viewW
        val x0 = (r.left * k).toInt().coerceIn(0, b.width - 1); val y0 = (r.top * k).toInt().coerceIn(0, b.height - 1)
        val x1 = Math.ceil((r.right * k).toDouble()).toInt().coerceIn(x0 + 1, b.width); val y1 = Math.ceil((r.bottom * k).toDouble()).toInt().coerceIn(y0 + 1, b.height)
        return try { Bitmap.createBitmap(b, x0, y0, x1 - x0, y1 - y0) } catch (_: Throwable) { null }
    }

    fun toPagePoint(x: Float, y: Float): FloatArray = toPage(x, y)

    /** 화면 가운데의 쪽 좌표(어디에 넣을지 안 정했을 때) */
    fun centerPoint(): FloatArray = toPage(width / 2f, height / 2f).also { it[0] = it[0].coerceIn(0f, viewW); it[1] = it[1].coerceIn(0f, viewH) }

    /** 끌어서 표의 줄 높이·칸 너비를 바꾸는 선(쪽 좌표) */
    class Guide(val row: Boolean, val i: Int, val pos: Float, val from: Float, val to: Float)
    var guides: List<Guide> = emptyList()
        set(v) { field = v; guide = null; invalidate() }
    private var guide: Guide? = null
    private var guideD = 0f
    private val guidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND }

    private fun guideAt(x: Float, y: Float): Guide? {
        val tol = minOf(Ui.dp(context, 11f), maxOf(Ui.dp(context, 4f), 0.3f * guideGap()))
        return guides.map { g ->
            val r = pageToView(if (g.row) RectF(g.from, g.pos, g.to, g.pos) else RectF(g.pos, g.from, g.pos, g.to))
            val across = if (g.row) kotlin.math.abs(y - r.top) else kotlin.math.abs(x - r.left)
            val along = if (g.row) x > r.left - tol && x < r.right + tol else y > r.top - tol && y < r.bottom + tol
            g to if (along) across else 1e9f
        }.minByOrNull { it.second }?.takeIf { it.second < tol }?.first
    }

    /** 화면에서 가장 좁은 줄·칸의 폭. 손잡이가 칸보다 커지지 않게 */
    private fun guideGap(): Float = listOf(true, false).mapNotNull { r ->
        guides.filter { it.row == r }.map { it.pos }.sorted().zipWithNext { a, b -> b - a }.minOrNull()
    }.minOrNull()?.times(scale()) ?: 1e6f

    private fun drawGuides(c: Canvas) {
        if (tool != TOOL_SELECT || guides.isEmpty()) return
        val gap = guideGap()
        for (g in guides) {
            val on = g === guide
            val p = g.pos + if (on) guideD else 0f
            val r = pageToView(if (g.row) RectF(g.from, p, g.to, p) else RectF(p, g.from, p, g.to))
            guidePaint.color = Ui.ACCENT
            if (on) { guidePaint.strokeWidth = Ui.dp(context, 2f); c.drawLine(r.left, r.top, r.right, r.bottom, guidePaint) }
            guidePaint.strokeWidth = minOf(Ui.dp(context, 4f), maxOf(Ui.dp(context, 1.5f), 0.09f * gap))      // 가운데의 짧은 손잡이
            val h = minOf(Ui.dp(context, 9f), 0.2f * gap); val cx = r.centerX(); val cy = r.centerY()
            if (g.row) c.drawLine(cx - h, cy, cx + h, cy, guidePaint) else c.drawLine(cx, cy - h, cx, cy + h, guidePaint)
        }
    }

    // 고르기 도구: 고른 요소 표시(쪽 좌표)
    var marks: List<RectF> = emptyList()
        set(v) { field = v; outline = null; markCells = null; markOffset[0] = 0f; markOffset[1] = 0f; invalidate() }
    /** 고른 그림·도형의 실제 윤곽(쪽 좌표). 있으면 상자 대신 이것을 그린다. marks를 정한 뒤에 넣는다 */
    var outline: Path? = null
        set(v) { field = v; invalidate() }
    /** 고른 표 칸들을 합친 모양. 옅게 칠하고 둘레만 두른다 */
    var markCells: Path? = null
        set(v) { field = v; invalidate() }
    var marksMovable = false
    private val markOffset = FloatArray(2)
    private var selDragging = false

    // 끌어 옮기기: 고른 것 왼쪽 위의 손잡이(✥)를 눌러야만 끈다. 끄는 동안 고른 자리의 그림(쪽 비트맵)을 잘라 손가락을 따라 그리고
    // 원래 자리는 종이색으로 비운다 → 놓기 전에 무엇이 어떻게 움직이는지 바로 보인다. 놓은 뒤에는 엔진이 새 쪽을 그릴 때까지 그대로 둔다.
    // 끌기를 시작할 때 그 자리의 '지금 보이는 그림'을 한 장 떠 두고(ghostBmp) 그것을 옮겨 그린다. 쪽 그림(base)이 끄는 도중에
    // 새로 와도(앞 옮기기의 저장이 끝남) 떠 둔 그림은 그대로라 글이 사라지지 않는다. 원래 자리들(covers)은 종이색으로 덮는다.
    // 1035부터: Editor가 '고른 요소의 픽셀만' 칠한 그림(maskProvider)을 주면 그 픽셀만 떠서 옮기고 그 픽셀만 비운다
    // (파란 상자 안에 걸친 다른 요소는 제자리에 그대로 보인다). 없으면 예전처럼 상자째.
    private class Cover(val r: RectF, val mask: Bitmap?)
    private val covers = mutableListOf<Cover>()   // 덮을 자리(쪽 좌표)
    var maskProvider: (() -> Pair<Bitmap, RectF>?)? = null
    private var ghostBmp: Bitmap? = null
    private val ghostSrc = RectF()                // 떠 둔 자리(쪽 좌표)
    private val ghostD = FloatArray(2)            // 옮긴 거리(쪽 좌표)
    private var ghostHold = false                 // 놓았고 새 그림을 기다리는 중
    private var ghostWaitRender = false
    private var ghostGen = 0
    private val dragBase = FloatArray(2)          // 끌기 시작 때의 markOffset(앞 옮기기가 아직 저장 중이면 0이 아니다)
    private var reloadedDuringDrag = false
    // 끌다 말았을 때 되돌릴 앞 상태
    private var prevCovers = 0
    private var prevBmp: Bitmap? = null
    private val prevSrc = RectF()
    private val prevD = FloatArray(2)

    fun isDragging() = selDragging || selScaling || selTurning

    // 글을 고치고 닫은 자리(1063): 저장이 끝나 새 쪽 그림이 올 때까지 고친 글을 그대로 보여 준다(그동안 옛 글로 돌아가 보였다)
    private class Held(val bmp: Bitmap, val at: RectF, val seq: Int)
    private val held = mutableListOf<Held>()
    private var heldUpto = -1

    /** [bmp]를 쪽 좌표 [at]에 붙들어 둔다. seq번째 저장의 그림이 오면 걷는다 */
    fun hold(bmp: Bitmap, at: RectF, seq: Int) { held += Held(bmp, RectF(at), seq); invalidate() }
    fun dropHeld() { held.clear(); heldUpto = -1; invalidate() }
    private fun releaseHeld() { if (heldUpto >= 0) { held.removeAll { it.seq <= heldUpto }; heldUpto = -1; invalidate() } }

    // 크기 바꾸기: 오른쪽 아래 손잡이를 끈다. 왼쪽 위 귀퉁이는 제자리
    private var selScaling = false
    private var scaleK = 1f

    // 돌리기: 오른쪽 위 손잡이를 끈다. 0·90·180·270도 가까이면 붙는다(1066 사용자)
    private var selTurning = false
    private var turnDeg = 0f                   // 지금까지 돌린 각도(놓은 뒤에는 엔진이 다시 그릴 때까지 떠 둔 그림에 그대로)
    private val turnC = FloatArray(2)
    /** 돌릴 수 있는 것을 골랐는가, 이미 몇 도 돌아가 있는가 */
    var marksTurnable = false
    var marksDeg = 0f

    private fun turnCenter(): FloatArray? {
        if (!marksMovable || !marksTurnable || marks.isEmpty() || tool != TOOL_SELECT || selDragging || selScaling) return null
        val u = marksBox(); m.mapRect(u)
        val off = Ui.dp(context, 20f)
        return floatArrayOf((u.right + off).coerceIn(off, width - off), (if (u.top - off > off) u.top - off else (u.top + u.bottom) / 2).coerceIn(off, height - off))
    }

    /** 떠 둔 그림으로 끌기·돌리기를 시작한다 */
    private fun lift() {
        // 앞 옮기기가 아직 저장 중이면 고른 표시는 markOffset만큼 옮겨진 채다 → 거기서 이어서 끈다
        dragBase[0] = markOffset[0]; dragBase[1] = markOffset[1]
        val mk = try { maskProvider?.invoke() } catch (_: Throwable) { null }
        val r = mk?.second?.let { RectF(it) } ?: RectF(marks[0]).also { u -> for (q in marks) u.union(q); u.inset(-3f, -3f) }
        r.offset(markOffset[0], markOffset[1])
        prevCovers = covers.size; prevBmp = ghostBmp; prevSrc.set(ghostSrc); prevD[0] = ghostD[0]; prevD[1] = ghostD[1]
        val src = RectF()
        val snap = snapshot(r, src, mk?.first)   // 앞 옮기기의 떠 둔 그림까지 포함해 지금 보이는 그대로
        if (snap != null) {
            covers.add(if (mk != null) Cover(RectF(r), mk.first) else Cover(RectF(src), null))
            ghostBmp = snap; ghostSrc.set(src)
        }
        ghostD[0] = 0f; ghostD[1] = 0f; turnDeg = 0f
        ghostHold = false; ghostWaitRender = false; reloadedDuringDrag = false
    }

    /** 놓았다: 엔진이 쪽을 다시 그릴 때까지 떠 둔 그림을 그대로 보여 준다 */
    private fun holdGhost() {
        prevBmp = null; ghostHold = true
        val gen = ++ghostGen   // 저장이 아주 늦거나 실패해도 언젠가는 걷는다
        postDelayed({ if (gen == ghostGen && ghostHold && !selDragging && !selTurning) clearGhost() }, 30000)
    }

    private fun marksBox(): RectF { val u = RectF(marks[0]); for (r in marks) u.union(r); u.offset(markOffset[0], markOffset[1]); return u }

    private fun sizeCenter(): FloatArray? {
        if (!marksMovable || marks.isEmpty() || tool != TOOL_SELECT || selDragging || selTurning) return null
        val u = marksBox()
        if (selScaling) { u.right = u.left + u.width() * scaleK; u.bottom = u.top + u.height() * scaleK }
        m.mapRect(u)
        val off = Ui.dp(context, 14f)
        return floatArrayOf((u.right + off).coerceIn(off, width - off), (u.bottom + off).coerceIn(off, height - off))
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val handleLine = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND }

    /** 손잡이 가운데(화면 좌표). 고른 것이 없거나 옮길 수 없으면 null */
    private fun handleCenter(): FloatArray? {
        if (!marksMovable || marks.isEmpty() || tool != TOOL_SELECT || selTurning) return null
        val u = RectF(marks[0]); for (r in marks) u.union(r)
        u.offset(markOffset[0], markOffset[1])
        m.mapRect(u)
        val off = Ui.dp(context, 20f)
        val x = (u.left - off).coerceIn(off, width - off)
        val y = (if (u.top - off > off) u.top - off else u.bottom + off).coerceIn(off, height - off)
        return floatArrayOf(x, y)
    }

    private fun clearGhost() {
        covers.clear(); ghostBmp = null; prevBmp = null; turnDeg = 0f
        ghostHold = false; ghostWaitRender = false; invalidate()
    }

    /** 지금 화면의 쪽 그림 중 r(쪽 좌표) 부분을 떠 온다. 화면 밖은 잘라 내고, 실제로 뜬 쪽 좌표 자리를 out에 */
    private fun snapshot(r: RectF, out: RectF, mask: Bitmap? = null): Bitmap? {
        val full = RectF(r); m.mapRect(full)
        val sr = RectF(full)
        if (!sr.intersect(0f, 0f, width.toFloat(), height.toFloat())) return null
        val w = sr.width().toInt(); val h = sr.height().toInt()
        if (w < 2 || h < 2) return null
        return try {
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            val c = Canvas(bmp)
            c.translate(-sr.left, -sr.top)
            drawPageContent(c)
            if (mask != null) {   // 고른 요소의 픽셀만 남긴다
                val p = Paint(Paint.FILTER_BITMAP_FLAG).apply { xfermode = android.graphics.PorterDuffXfermode(android.graphics.PorterDuff.Mode.DST_IN) }
                c.drawBitmap(mask, null, full, p)
            }
            out.set(sr.left, sr.top, sr.left + w, sr.top + h); inv.mapRect(out)
            bmp
        } catch (e: Throwable) { null }
    }

    /** 끌다 말았다(조금만 움직임·두 손가락): 끌기 전 모습으로 */
    private fun cancelDrag() {
        selDragging = false; selTurning = false; turnDeg = 0f
        markOffset[0] = dragBase[0]; markOffset[1] = dragBase[1]
        while (covers.size > prevCovers) covers.removeAt(covers.size - 1)
        ghostBmp = prevBmp; ghostSrc.set(prevSrc); ghostD[0] = prevD[0]; ghostD[1] = prevD[1]
        prevBmp = null
        ghostHold = ghostBmp != null || covers.isNotEmpty()
        // 끄는 동안 앞 옮기기의 새 쪽 그림이 이미 왔다면 떠 둔 그림은 더 필요 없다
        if (reloadedDuringDrag) clearGhost()
        reloadedDuringDrag = false
        invalidate()
        callback?.onSelectMoved(0f, 0f)   // 미뤄 둔 다시 고르기를 하게
    }

    private fun needsTile(): Boolean {
        val b = base ?: return false
        return vectorView() && width > 0 && scale() * viewW > b.width * 1.15f
    }
    private var selPending = false
    private var selHeld = false
    private val holdRun = Runnable {
        if (selPending && !selHeld) {
            selHeld = true
            performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            callback?.onSelectHold(selDown[0], selDown[1])
        }
    }
    private var selExtending = false
    private var selDown = FloatArray(2)
    private var selDownScreen = FloatArray(2)
    private var selDownTime = 0L
    private val markFill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Ui.SELECT_PALE }

    var callback: Callback? = null

    // 쪽
    private var pdfFile: File? = null
    private var scanFile: File? = null
    private var photoFile: File? = null
    var mode = Mode.VECTOR
        private set
    var pageW = 1000f
        private set
    private var pageH = 1414f
    private var base: Bitmap? = null
    private var baseRect = RectF()
    private var loadToken = 0

    // 확대 영역의 선명한 그림(재구성 보기에서만)
    private var tile: Bitmap? = null
    private var tileMatrix: Matrix? = null
    private var renderer: PdfRenderer? = null
    private var rendererFd: ParcelFileDescriptor? = null
    private val renderPool = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())

    // 보기 변환: 쪽 좌표 → 화면
    private val m = Matrix()
    private val inv = Matrix()
    private var fitted = false

    // 필기
    var strokes: MutableList<Stroke> = mutableListOf()
        private set
    private class Past(val strokes: List<Stroke>, val tracks: List<Track>, val ord: Ordering?)
    private val undoStack = ArrayDeque<Past>()
    private val redoStack = ArrayDeque<Past>()
    /** 순서가 있는 요소들(Order.kt). 마지막 모습의 획은 strokes에도 있다 */
    var tracks: List<Track> = emptyList()
        private set
    private var ord: Ordering? = null
    /** 순서를 적는 중인가 */
    val ordering get() = ord != null
    val hasInk get() = strokes.isNotEmpty() || tracks.isNotEmpty()
    /** 재생하는 중: 필기하지 않고 누르면 다음으로 넘어간다 */
    var showing = false
        private set(v) { field = v; cancelDrawing(); clearSelection() }
    private var runIds: List<Long> = emptyList()       // 재생할 요소들
    private val runAt = HashMap<Long, Int>()           // 요소마다 지금 몇째 모습
    private var veil: Set<Stroke> = emptySet()         // 재생하는 요소의 마지막 모습(따로 그린다)
    /** 지금까지 몇 번 넘겼나 */
    var step = 0
        private set
    val steps get() = tracks.sumOf { if (it.id in runIds) it.looks.size - 1 else 0 }
    /** 보기에서 누른 요소(0이면 없음) */
    var chosen = 0L
        set(v) { if (field != v) { field = v; invalidate() } }
    /** 보기에서 순서가 있는 요소에 작은 표시를 붙일까 */
    var showMarks = true
        set(v) { field = v; invalidate() }
    private var badges: List<Triple<Long, Float, Float>> = emptyList()
    private var show: SceneShow? = null
    private var showId = 0L
    private var showAt = 0L
    private val layer = InkLayer()
    private var rub: Set<Int> = emptySet()      // 지금 문지르고 있는 획들(떼면 지워진다)
    private var rubN = 0
    private var rubOn = true
    var tool = TOOL_PEN
        set(v) { field = v; clearSelection(); invalidate() }
    var penColor = Color.BLACK
    var penWidth = 3f          // 쪽 좌표(픽셀) 단위
    var hlColor = 0xFFFFD400.toInt()
    var hlWidth = 28f
    var fingerDraws = false
    var inkEnabled = true
    /** 필기를 감추고 쓰지도 못하게(변환이 끝난 쪽의 스캔 보기: 필기는 변환한 쪽에 있다) */
    var hideInk = false
        set(v) { if (field != v) { field = v; clearSelection(); invalidate() } }
    /** 지금 획을 긋거나 지우거나 옮기는 중 */
    val busyDrawing get() = cur != null || erasing || lasso != null || moving || from != null || twist != 0
    /** 펜 종류(Stroke.TOOL_PEN·BALL·PENCIL·BRUSH·CALLI·DASH) */
    var penType = Stroke.TOOL_PEN
    var dashKind = "dot"
    /** 화면 고정: 확대·축소·이동을 막는다(필기·고르기는 된다) */
    var locked = false
        set(v) { field = v; panOn = false; zoomOn = false }

    // ───── 도형·테이프·글상자·레이저·자·곧게 긋기(1066) ─────
    var shapeKind = "rect"
    var shapeColor = Color.BLACK
    var shapeWidth = 4f
    var shapeFill = 0            // 0 = 안 칠함
    var shapeDash = ""
    var shapeEven = false
    /** 곧은 선을 0·45·90도에 붙인다 */
    var angleSnap = true
    /** 펜·형광펜을 곧게 긋는다 */
    var straightPen = false
    var straightHl = false
    var tapeColor = 0xFF8FD3C4.toInt()
    var tapeWidth = 44f
    var textColor = Color.BLACK
    var textSize = 30f
    val ruler = Ruler(this)
    private var rulerSide = 0
    private var from: FloatArray? = null       // 끌기 시작한 자리
    private var made: Stroke? = null           // 만드는 중인 도형·테이프
    /** 녹음을 듣는 중: 이때까지 쓴 것만 진하게(0 = 듣지 않는다). heardFrom~heardEnd = 그 녹음의 처음과 끝 */
    var heardTo = 0L
        set(v) { if (field != v) { val moved = strokes.any { it.at in (minOf(field, v) + 1)..maxOf(field, v) }; val edge = field == 0L || v == 0L; field = v; if (moved || edge) invalidate() } }
    var heardFrom = 0L
    var heardEnd = 0L
    /** 쪽 좌표에 있는 필기 */
    fun strokeAt(x: Float, y: Float): Stroke? = (Ui.dp(context, 10f) / scale()).let { r -> strokes.lastOrNull { Ink.hits(it, x, y, r) } }

    /** 적는 중인 글상자(저장 전). 고치는 중이면 draftOf가 원래 것 */
    var draft: Stroke? = null
        set(v) { field = v; invalidate() }
    var draftOf: Stroke? = null
    private val beam = ArrayList<FloatArray>()     // 레이저: x, y, 때, 새 획인가
    private val beamPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND }
    private var grab = false                   // 고른 것을 손가락으로 잡았다
    // 고른 필기를 돌리기(1)·키우기(2)·글상자 너비(3)
    private var twist = 0
    private var twC = FloatArray(2); private var twFrom = 0f; private var twBase = 0f; private var twDeg = 0f
    private var live: Map<Int, Stroke>? = null
    private val dragTool get() = tool == TOOL_SHAPE || tool == TOOL_TAPE || tool == TOOL_TEXT

    private var cur: FloatArray? = null
    private var curN = 0
    private var curTool = TOOL_PEN
    private var snapped: Stroke? = null
    private var erasing = false
    private var eraseBefore: List<Stroke>? = null
    private var lasso: FloatArray? = null
    private var lassoN = 0
    private var lassoErase = false     // 지금 그리는 올가미가 범위 지우개인가
    private var selection: Set<Int> = emptySet()
    private var moving = false
    private var moveFrom = FloatArray(2)
    private var moveD = FloatArray(2)
    private var stylusDown = false
    private var lastStylus = 0L

    private val paperPaint = Paint().apply { color = Color.WHITE }
    private val coverPaint = Paint(Paint.FILTER_BITMAP_FLAG).apply { color = Color.WHITE }   // ALPHA_8 그림을 종이색으로
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x07000000 }
    private val bmpPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val lassoPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; color = Ui.SELECT; strokeWidth = 2f
        pathEffect = android.graphics.DashPathEffect(floatArrayOf(10f, 8f), 0f)
    }
    private val lassoFill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val selPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 2f; strokeJoin = Paint.Join.ROUND; strokeCap = Paint.Cap.ROUND
    }

    /** 고른 것의 둘레: 흰 선을 깔고 그 위에 색 선(짙은 그림 위에서도 보이게) */
    private fun ring(c: Canvas, p: Path, k: Float) {
        selPaint.color = 0xE6FFFFFF.toInt(); selPaint.strokeWidth = Ui.dp(context, 4f) * k
        c.drawPath(p, selPaint)
        selPaint.color = Ui.SELECT; selPaint.strokeWidth = Ui.dp(context, 1.8f) * k
        c.drawPath(p, selPaint)
    }
    private val eraserPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; color = 0x88666666.toInt(); strokeWidth = 2f
    }
    private var eraserAt: FloatArray? = null

    // ───────────── 쪽 불러오기 ─────────────

    /** 쪽을 바꾼다. 그림은 백그라운드에서 읽는다. */
    // 불러온 PDF 쪽: 스캔 보기에서 그림 대신 원본 PDF의 그 쪽을 그대로(확대해도 선명하게) 그린다
    private var srcPdf: File? = null
    private var srcIndex = 0
    /** 노트 쪽의 속지 무늬: "", plain, lined, grid, dot */
    var paper = ""
        set(v) { field = v; invalidate() }

    fun setPage(pdf: File?, scan: File?, photo: File?, w: Int, h: Int, mode: Mode, ink: Inked,
                source: File? = null, sourceIndex: Int = 0, paperKind: String = "") {
        pdfFile = pdf; scanFile = scan; photoFile = photo
        srcPdf = source?.takeIf { it.exists() }; srcIndex = sourceIndex; paper = paperKind
        if (w > 0 && h > 0) { pageW = w.toFloat(); pageH = h.toFloat() }
        strokes = ink.strokes.toMutableList(); tracks = ink.tracks; ord = null
        show = null; runIds = emptyList(); runAt.clear(); veil = emptySet(); step = 0; chosen = 0
        undoStack.clear(); redoStack.clear()
        clearSelection()
        selDragging = false; clearGhost(); dropHeld()
        fitted = false
        setMode(mode, force = true)
    }

    /** 같은 쪽의 파일이 바뀌었을 때(편집 뒤) 다시 읽는다. 확대 상태는 그대로 둔다. */
    fun reload(saved: Int = -1) {
        keepView = true
        if (saved >= 0) heldUpto = saved
        if (selDragging) reloadedDuringDrag = true   // 끄는 중: 떠 둔 그림은 그대로, 놓은 뒤의 저장이 끝날 때 지운다
        else if (ghostHold) ghostWaitRender = true   // 옮긴 그림은 새 쪽 그림이 올 때까지
        setMode(mode, force = true)
    }

    private var keepView = false

    fun setMode(md: Mode, force: Boolean = false) {
        if (md == mode && !force) return
        val pageChanged = force
        mode = md
        val token = ++loadToken
        tile = null; tileMatrix = null
        val pdf = pdfFile; val scan = scanFile; val photo = photoFile
        val src = srcPdf; val si = srcIndex
        val vw = max(width, 800)
        bg {
            if (pageChanged) closeRenderer()
            var bmp: Bitmap? = null
            var w = pageW
            var h = pageH
            try {
                val vecFile = if (md == Mode.VECTOR) pdf else if (md == Mode.SCAN) src else null
                val vecIndex = if (md == Mode.VECTOR) 0 else si
                when {
                    md != Mode.PHOTO && vecFile != null && vecFile.exists() -> {
                        val r = openRenderer(vecFile)
                        r?.openPage(vecIndex.coerceIn(0, r.pageCount - 1))?.use { pg ->
                            val bw = min(2000, max(1200, (vw * 1.5f).toInt()))
                            val bh = (bw.toFloat() * pg.height / pg.width).toInt()
                            bmp = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888).also {
                                it.eraseColor(Color.WHITE)
                                pg.render(it, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
                            }
                        }
                    }
                    md == Mode.VECTOR -> {}
                    md == Mode.SCAN -> if (scan != null && scan.exists()) bmp = decode(scan, 3000)
                    md == Mode.PHOTO -> if (photo != null && photo.exists()) {
                        bmp = decode(photo, 3000)?.let { rotateByExif(photo, it) }
                        bmp?.let { w = it.width.toFloat(); h = it.height.toFloat() }
                    }
                }
            } catch (e: Throwable) {
                android.util.Log.w(Pipeline.TAG, "page load failed", e)
            }
            main.post {
                if (token != loadToken) { bmp?.recycle(); return@post }
                val old = base
                base = bmp
                if (old != null && old !== bmp) old.recycle()
                // 확대 타일을 그릴 보기면 타일이 올 때 지운다(아니면 타일은 오지 않으므로 지금)
                if (ghostWaitRender && !needsTile()) clearGhost()
                if (!needsTile()) releaseHeld()
                val was = if (fitted && !pageChanged) spot() else null      // 보던 곳과 확대 정도
                val size = viewW to viewH
                if (md == Mode.PHOTO) {
                    viewW = w; viewH = h
                } else {
                    viewW = pageW; viewH = pageH
                }
                baseRect.set(0f, 0f, viewW, viewH)
                if (keepView) keepView = false
                else if (!fitted || pageChanged) fit()
                else if (size != (viewW to viewH)) { if (was == null) fit() else look(was) }
                scheduleTile()
                invalidate()
            }
        }
        invalidate()
    }

    // 현재 보기의 좌표 크기(사진 보기에서는 사진 크기, 그 밖에는 쪽 크기)
    private var viewW = pageW
    private var viewH = pageH

    private fun decode(f: File, maxSide: Int): Bitmap? {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(f.absolutePath, o)
        var s = 1
        while (max(o.outWidth, o.outHeight) / s > maxSide) s *= 2
        return BitmapFactory.decodeFile(f.absolutePath, BitmapFactory.Options().apply { inSampleSize = s })
    }

    private var rendererFile: File? = null
    private var tileIndex = 0

    private fun openRenderer(f: File): PdfRenderer? {
        if (renderer != null && rendererFile == f) return renderer
        closeRenderer()
        return try {
            val fd = ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY)
            rendererFd = fd
            rendererFile = f
            PdfRenderer(fd).also { renderer = it }
        } catch (e: Exception) {
            null
        }
    }

    private fun closeRenderer() {
        try { renderer?.close() } catch (e: Exception) {}
        try { rendererFd?.close() } catch (e: Exception) {}
        renderer = null; rendererFd = null; rendererFile = null
    }

    /** 확대 타일을 PDF로 다시 그릴 수 있는 보기인가(재구성 보기, 또는 불러온 PDF의 스캔 보기) */
    private fun vectorView() = mode == Mode.VECTOR || (mode == Mode.SCAN && srcPdf != null)

    fun release() {
        loadToken++
        released = true
        main.removeCallbacks(tileRunnable)
        bg { closeRenderer() }
        renderPool.shutdown()
    }

    // 화면을 닫은 뒤(release) 늦게 도착한 그리기 요청이 앱을 멈추지 않게
    @Volatile private var released = false
    private fun bg(work: () -> Unit) {
        if (released && renderPool.isShutdown) return
        try {
            renderPool.execute(work)
        } catch (e: java.util.concurrent.RejectedExecutionException) {
        }
    }

    // ───────────── 확대·이동 ─────────────

    fun fit() {
        if (width == 0 || height == 0) return
        val e = Ui.dp(context, 12f)     // 쪽 둘레로 바탕이 조금 보이게
        val s = min((width - 2 * e) / viewW, (height - 2 * e) / viewH).coerceAtLeast(0.01f)
        m.reset()
        m.postScale(s, s)
        m.postTranslate((width - viewW * s) / 2, max(0f, (height - viewH * s) / 2))
        fitted = true
        afterMove()
    }

    private fun wholeScale(): Float {
        val e = Ui.dp(context, 12f)
        return min((width - 2 * e) / viewW, (height - 2 * e) / viewH).coerceAtLeast(0.01f)
    }

    /** 화면 가운데가 그림의 어디인지(0~1)와 전체 보기의 몇 배인지. 전체 보기면 null */
    private fun spot(): FloatArray? {
        if (width == 0 || height == 0) return null
        val k = scale() / wholeScale()
        if (k < 1.03f) return null
        val c = toPage(width / 2f, height / 2f)
        return floatArrayOf(c[0] / viewW, c[1] / viewH, k)
    }

    /** 크기가 다른 그림(사진 ↔ 스캔·변환본)으로 바꿔도 보던 곳을 그대로: 전에는 사진을 누를 때마다 전체 보기로 돌아갔다 */
    private fun look(p: FloatArray) {
        val s = wholeScale() * p[2]
        m.reset()
        m.postScale(s, s)
        m.postTranslate(width / 2f - p[0] * viewW * s, height / 2f - p[1] * viewH * s)
        clampPan()
        afterMove()
    }

    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) {
        super.onSizeChanged(w, h, ow, oh)
        if (w != ow) parked = null
        else if (parked == null && h < oh * 0.8f && typing()) park(oh)
        parked?.let { k ->            // 자판이 떠 있는 동안은 쪽을 줄이지 않는다(1066: 적는 글이 깨알만 해졌다)
            if (h >= k.h * 0.97f && typeAt == null) unpark() else if (typeAt != null) settle() else { clampPan(); afterMove() }
            return
        }
        // 고르기 막대 같은 것이 위에 나타나 화면 높이만 조금 바뀐 때는 확대 상태를 그대로 둔다
        // (전에는 늘 '맞춤'으로 돌아가서, 글자를 누를 때마다 쪽 전체 보기로 튀었다)
        val wasFit = ow == 0 || oh == 0 || !fitted ||
            abs(scale() - min((ow - Ui.dp(context, 24f)) / viewW, (oh - Ui.dp(context, 24f)) / viewH)) < 0.02f * scale()
        if (wasFit) { fit(); return }
        // 화면 가운데에 있던 쪽의 점이 계속 가운데에 오도록 옮긴다
        m.postTranslate((w - ow) / 2f, (h - oh) / 2f)
        clampPan()
        afterMove()
    }

    private fun scale(): Float {
        val v = FloatArray(9)
        m.getValues(v)
        return v[Matrix.MSCALE_X]
    }

    private fun afterMove() {
        m.invert(inv)
        tile = null
        scheduleTile()
        invalidate()
        onViewChanged?.invoke()
    }

    private val tileRunnable = Runnable { renderTile() }
    private fun scheduleTile() {
        main.removeCallbacks(tileRunnable)
        if (vectorView()) main.postDelayed(tileRunnable, 220)
    }

    /** 확대했을 때 보이는 영역만 화면 해상도로 다시 그린다. */
    private fun renderTile() {
        val b = base ?: return
        val s = scale()
        if (s * viewW <= b.width * 1.15f || width == 0 || height == 0) return
        val mm = Matrix(m)
        val token = loadToken
        val w = width; val h = height
        val pw = pageW
        val idx = if (mode == Mode.VECTOR) 0 else srcIndex
        bg {
            val r = renderer ?: return@bg
            try {
                r.openPage(idx.coerceIn(0, r.pageCount - 1)).use { pg ->
                    val k = pw / pg.width  // PDF 포인트 → 쪽 좌표
                    val t = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                    t.eraseColor(Color.TRANSPARENT)
                    val pm = Matrix()
                    pm.postScale(k, k)
                    pm.postConcat(mm)
                    // 쪽 밖은 흰색으로 칠하지 않도록, 흰 바탕은 onDraw의 종이가 맡는다
                    pg.render(t, null, pm, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
                    main.post {
                        if (token == loadToken && mm == m) {
                            tile = t; tileMatrix = mm
                            if (ghostWaitRender) clearGhost()
                            releaseHeld()
                            invalidate()
                        } else t.recycle()
                    }
                }
            } catch (e: Throwable) {
                android.util.Log.w(Pipeline.TAG, "tile failed", e)
            }
        }
    }

    private fun fitScale() = if (width == 0) 1f else min(width / viewW, height / viewH)

    private val gestureDet = GestureDetector(ctx, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDoubleTap(e: MotionEvent): Boolean {
            // 고르기 도구에서는 톡톡 눌러 고르는 일이 잦다: 두 번 톡으로 쪽 전체 보기로 바뀌지 않게(두 번 톡은 selectTouch가 직접 잡는다)
            if (tool == TOOL_SELECT || locked) return false
            // 필기 도구로 쓰는 동안에는 손바닥이 두 번 닿아도 확대되지 않게
            if (inkTool() && System.currentTimeMillis() - lastStylus < 3000) return false
            if (scale() > fitScale() * 1.3f) fit() else {
                m.postScale(2.2f, 2.2f, e.x, e.y); afterMove()
            }
            return true
        }
    })

    private var panX = 0f
    private var panY = 0f
    private var panPointers = 0
    // 손짓이 '정말 시작됐는지': 기준점(손가락 수가 바뀔 때마다 새로)에서 충분히 움직여야 켜진다
    private var baseX = 0f
    private var baseY = 0f
    private var baseSpan = 0f
    private var lastSpan = 0f
    private var panOn = false
    private var zoomOn = false
    private var turning = false       // 쪽을 옆으로 밀어 넘기는 중(쪽이 손가락을 따라온다)
    private var turnX = 0f            // 민 거리(화면에서 잰 것: 밀리는 동안 이 View도 함께 움직이므로)
    private var turnBase = 0f
    private var turnAt = 0L
    private var wasMulti = false      // 두 손가락을 쓴 뒤 한 손가락만 남은 것은 이동으로 보지 않는다
    private var palm = false          // 넓게 닿은 것(손바닥)
    private var ignoreSeq = false     // 펜을 쓰는 중에 닿은 손: 뗄 때까지 무시
    private var stylusSeen = false    // 이 화면에서 펜을 쓴 적이 있다

    private fun inkTool() = tool != TOOL_SELECT && mode != Mode.PHOTO

    // ───────────── 터치 ─────────────

    override fun onGenericMotionEvent(e: MotionEvent): Boolean {
        if (e.getToolType(0) == MotionEvent.TOOL_TYPE_STYLUS || e.getToolType(0) == MotionEvent.TOOL_TYPE_ERASER) {
            lastStylus = System.currentTimeMillis()  // 펜이 화면 위에 떠 있으면 손바닥 터치를 무시하기 위해
            if (e.actionMasked == MotionEvent.ACTION_HOVER_MOVE && (tool == TOOL_ERASER || isEraserEvent(e))) {
                eraserAt = toPage(e.x, e.y); invalidate()
            } else if (e.actionMasked == MotionEvent.ACTION_HOVER_EXIT) {
                eraserAt = null; invalidate()
            }
        }
        return super.onGenericMotionEvent(e)
    }

    private fun isEraserEvent(e: MotionEvent) =
        e.getToolType(0) == MotionEvent.TOOL_TYPE_ERASER || (e.buttonState and MotionEvent.BUTTON_STYLUS_PRIMARY) != 0

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        val stylus = e.getToolType(0) == MotionEvent.TOOL_TYPE_STYLUS || e.getToolType(0) == MotionEvent.TOOL_TYPE_ERASER
        val draws = inkEnabled && mode != Mode.PHOTO && (stylus || (fingerDraws && e.pointerCount == 1 && panPointers == 0))
        if (stylus) {
            lastStylus = System.currentTimeMillis()
            stylusSeen = true
            stylusDown = e.actionMasked != MotionEvent.ACTION_UP && e.actionMasked != MotionEvent.ACTION_CANCEL
            ignoreSeq = false
        } else {
            // 펜을 쓰는 중의 손바닥: 이때 닿은 손은 뗄 때까지 모두 무시한다
            // (전에는 0.4초 뒤부터 다시 받아, 가만히 둔 손바닥이 쪽을 끌고 갔다). 두 손가락을 새로 대면 다시 받는다
            val busy = stylusDown || System.currentTimeMillis() - lastStylus < 400
            if (e.actionMasked == MotionEvent.ACTION_DOWN) ignoreSeq = busy
            else if (busy) ignoreSeq = true
            else if (e.actionMasked == MotionEvent.ACTION_POINTER_DOWN) ignoreSeq = false
            if (ignoreSeq) { panPointers = 0; panOn = false; zoomOn = false; return true }
        }
        if (e.actionMasked == MotionEvent.ACTION_DOWN) { tapAt = System.currentTimeMillis(); fingers = 1; grab = false } else fingers = max(fingers, e.pointerCount)
        if (ruler.on && !stylus && inkEnabled && (ruler.held || e.actionMasked == MotionEvent.ACTION_DOWN && ruler.inside(e.x, e.y))) return ruler.touch(e)
        if (showing) return showTouch(e)
        if (tool == TOOL_SELECT && mode != Mode.PHOTO) return selectTouch(e, stylus)
        if (hideInk && stylus && tool != TOOL_SELECT && mode != Mode.PHOTO) {
            if (e.actionMasked == MotionEvent.ACTION_DOWN) callback?.onInkBlocked()
            return gesture(e)
        }
        if (!stylus && inkEnabled && tool == TOOL_LASSO && e.actionMasked == MotionEvent.ACTION_DOWN && mode != Mode.PHOTO) {
            val p = toPage(e.x, e.y); grab = knobAt(e.x, e.y) != 0 || selectionBounds()?.contains(p[0], p[1]) == true
        }
        if (grab) { if (e.pointerCount > 1) { grab = false; cancelDrawing(); return gesture(e) }; draw(e, false); return true }
        if (draws && (from != null || twist != 0 || beam.isNotEmpty() && tool == TOOL_LASER || cur != null || erasing || lasso != null || moving || e.actionMasked == MotionEvent.ACTION_DOWN)) {
            if (e.pointerCount > 1 && !stylus) { cancelDrawing(); return gesture(e) }
            draw(e, stylus)
            return true
        }
        return gesture(e)
    }

    private var lastTapUp = 0L
    private val lastTapXY = FloatArray(2)
    private var selDoubleDown = false
    private fun markTapUp(e: MotionEvent) { lastTapUp = System.currentTimeMillis(); lastTapXY[0] = e.x; lastTapXY[1] = e.y }

    private fun selectTouch(e: MotionEvent, stylus: Boolean): Boolean {
        if (e.pointerCount > 1) {
            selPending = false; selExtending = false; guide = null
            if (selDragging || selTurning) cancelDrag()
            return gesture(e)
        }
        val p = toPage(e.x, e.y)
        if (selDoubleDown) {   // 두 번 톡의 두 번째 누름: 뗄 때까지 다른 일은 하지 않는다
            if (e.actionMasked == MotionEvent.ACTION_UP || e.actionMasked == MotionEvent.ACTION_CANCEL) selDoubleDown = false
            return true
        }
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val now = System.currentTimeMillis()
                if (now - lastTapUp < 320 && hypot(e.x - lastTapXY[0], e.y - lastTapXY[1]) < Ui.dp(context, 28f)) {
                    lastTapUp = 0L; selDoubleDown = true
                    callback?.onSelectDoubleTap(p[0], p[1])
                    return true
                }
                selDown = p; selDownScreen = floatArrayOf(e.x, e.y); selDownTime = now
                guide = guideAt(e.x, e.y); guideD = 0f
                if (guide != null) { invalidate(); return true }
                val hc = handleCenter()
                val sc = sizeCenter()
                val tc = turnCenter()
                if (tc != null && hypot(e.x - tc[0], e.y - tc[1]) < Ui.dp(context, 24f)) {
                    val u = marksBox(); turnC[0] = u.centerX(); turnC[1] = u.centerY()
                    lift(); selTurning = true
                    invalidate()
                } else if (sc != null && hypot(e.x - sc[0], e.y - sc[1]) < Ui.dp(context, 26f) &&
                    (hc == null || hypot(e.x - sc[0], e.y - sc[1]) < hypot(e.x - hc[0], e.y - hc[1]))) {
                    selScaling = true; scaleK = 1f
                    invalidate()
                } else if (hc != null && hypot(e.x - hc[0], e.y - hc[1]) < Ui.dp(context, 30f)) {
                    // 손잡이를 눌렀을 때만 끌기(고른 것 안을 눌러도 옮겨지지 않는다)
                    lift()
                    selDragging = true
                    invalidate()
                } else {
                    selPending = true; selHeld = false
                    removeCallbacks(holdRun); postDelayed(holdRun, 450)
                    gesture(e)
                }
            }
            MotionEvent.ACTION_MOVE -> when {
                guide != null -> { guideD = if (guide!!.row) p[1] - selDown[1] else p[0] - selDown[0]; invalidate() }
                selScaling -> {
                    val u = marksBox()
                    // 대각선 쪽으로 끈 만큼(가로세로 비율은 그대로)
                    val w = u.width(); val h = u.height()
                    val t = ((p[0] - selDown[0]) * w + (p[1] - selDown[1]) * h) / max(1f, w * w + h * h)
                    scaleK = (1f + t).coerceIn(0.2f, 6f)
                    invalidate()
                }
                selTurning -> {
                    fun at(x: Float, y: Float) = Math.toDegrees(kotlin.math.atan2(y - turnC[1], x - turnC[0]).toDouble()).toFloat()
                    val to = Notes.magnet(marksDeg + at(p[0], p[1]) - at(selDown[0], selDown[1]))
                    if (to % 90f == 0f && (marksDeg + turnDeg) % 90f != 0f) performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
                    turnDeg = to - marksDeg
                    invalidate()
                }
                selDragging -> {
                    ghostD[0] = p[0] - selDown[0]; ghostD[1] = p[1] - selDown[1]
                    markOffset[0] = dragBase[0] + ghostD[0]; markOffset[1] = dragBase[1] + ghostD[1]
                    invalidate()
                }
                selExtending -> callback?.onSelectDrag(selDown[0], selDown[1], p[0], p[1], false)
                selPending -> {
                    val moved = hypot(e.x - selDownScreen[0], e.y - selDownScreen[1]) > Ui.dp(context, 8f)
                    if (moved) {
                        if (stylus || System.currentTimeMillis() - selDownTime > 450) {
                            selExtending = true; selPending = false
                            callback?.onSelectDrag(selDown[0], selDown[1], p[0], p[1], false)
                        } else {
                            selPending = false
                            gesture(e)
                        }
                    }
                }
                else -> gesture(e)
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val up = e.actionMasked == MotionEvent.ACTION_UP
                when {
                    guide != null -> {
                        val g = guide!!; val d = guideD
                        guide = null; guideD = 0f; invalidate()
                        if (up && kotlin.math.abs(d) * scale() > Ui.dp(context, 5f)) callback?.onGuide(g.row, g.i, d)
                        else if (up) { callback?.onSelectTap(p[0], p[1]); markTapUp(e) }
                    }
                    selScaling -> {
                        selScaling = false
                        val u = marksBox(); val k = scaleK
                        scaleK = 1f
                        invalidate()
                        if (up && kotlin.math.abs(k - 1f) > 0.02f) callback?.onSelectScaled(k, u.left, u.top) else callback?.onSelectMoved(0f, 0f)
                    }
                    selTurning -> {
                        val t = ((turnDeg % 360) + 360) % 360
                        if (up && t > 0.4f && t < 359.6f) { selTurning = false; holdGhost(); callback?.onSelectTurned(t, turnC[0], turnC[1]) } else { cancelDrag(); callback?.onSelectMoved(0f, 0f) }
                        invalidate()
                    }
                    selDragging -> {
                        val dx = ghostD[0]; val dy = ghostD[1]
                        if (up && hypot(dx, dy) * scale() > Ui.dp(context, 4f)) {
                            selDragging = false
                            holdGhost()
                            callback?.onSelectMoved(dx, dy)
                        } else cancelDrag()
                    }
                    selExtending -> {
                        selExtending = false
                        if (up) callback?.onSelectDrag(selDown[0], selDown[1], p[0], p[1], true)
                    }
                    selPending -> {
                        selPending = false
                        gesture(e)
                        removeCallbacks(holdRun)
                        if (up && !selHeld) { callback?.onSelectTap(p[0], p[1]); markTapUp(e) }
                    }
                    else -> gesture(e)
                }
            }
            else -> gesture(e)
        }
        return true
    }

    private fun gesture(e: MotionEvent): Boolean {
        gestureDet.onTouchEvent(e)
        val act = e.actionMasked
        if (act == MotionEvent.ACTION_UP || act == MotionEvent.ACTION_CANCEL) {
            panPointers = 0
            if (act == MotionEvent.ACTION_UP && !turning && !panOn && !zoomOn && System.currentTimeMillis() - tapAt < 280) {
                if (fingers > 1) callback?.onFingers(fingers)
                else if (!showing && !hideInk && System.currentTimeMillis() - lastStylus > 600) { val p = toPage(e.x, e.y); if (!tapTape(p[0], p[1])) callback?.onPageTap(p[0], p[1]) }
            }
            if (turning) { endTurn(act == MotionEvent.ACTION_UP); panOn = false; zoomOn = false; return true }
            // 맞춤 크기에 거의 맞게 놓았으면 딱 맞춘다
            if (zoomOn || wasMulti && panOn) { val r = scale() / fitScale(); if (r in 0.9f..1.06f) fit() }
            panOn = false; zoomOn = false
            return true
        }
        val skip = if (act == MotionEvent.ACTION_POINTER_UP) e.actionIndex else -1
        var sx = 0f; var sy = 0f; var c = 0
        for (i in 0 until e.pointerCount) if (i != skip) { sx += e.getX(i); sy += e.getY(i); c++ }
        sx /= max(1, c); sy /= max(1, c)
        var span = 0f
        for (i in 0 until e.pointerCount) if (i != skip) span += hypot(e.getX(i) - sx, e.getY(i) - sy)
        span = 2 * span / max(1, c)
        val rawX = sx + translationX
        if (turning) {
            if (act == MotionEvent.ACTION_MOVE && c == panPointers) { turnX = rawX - turnBase; follow() }
            else { turnBase = rawX - turnX; panPointers = c }      // 손가락 수가 바뀌어도 쪽이 튀지 않게
            return true
        }
        if (act != MotionEvent.ACTION_MOVE) {
            if (act == MotionEvent.ACTION_DOWN) { turnAt = System.currentTimeMillis(); wasMulti = false; palm = e.touchMajor > Ui.dp(context, 42f) }
            if (c > 1) wasMulti = true
            baseX = sx; baseY = sy; baseSpan = span; panOn = false; zoomOn = false; panPointers = c
            return true
        }
        if (locked) return true
        val writing = inkTool() && System.currentTimeMillis() - lastStylus < 1500
        var moved = false
        // 옆으로 밀어 쪽 넘기기(1064, 사용자): 쪽 너비가 다 보일 때, 뚜렷이 옆으로 갈 때만(위아래로 옮기기·확대와 섞이지 않게)
        if (!panOn && !zoomOn && !palm && !writing && (c > 1 || !wasMulti) && widthShown()) {
            val dx = sx - baseX
            if (abs(dx) > Ui.dp(context, if (c > 1) 32f else 20f) && abs(dx) > 1.8f * abs(sy - baseY) &&
                (c == 1 || abs(span / max(1f, baseSpan) - 1f) < 0.1f) && callback?.canTurn(if (dx < 0) 1 else -1) != null) {
                turning = true; turnBase = rawX; turnX = 0f; panPointers = c
                parent?.requestDisallowInterceptTouchEvent(true)
                return true
            }
        }
        if (c > 1) {
            if (zoomOn) {
                val s = scale()
                val f = (s * span / max(1f, lastSpan)).coerceIn(fitScale() * 0.6f, fitScale() * 12f) / s
                m.postScale(f, f, sx, sy)
                lastSpan = span
                moved = true
            } else {
                // 두 손가락 사이가 15% 넘게(쓰는 중이면 40%) 변해야 확대·축소가 시작된다
                val r = span / max(1f, baseSpan)
                if (max(r, 1 / max(r, 0.01f)) > (if (writing) 1.4f else 1.15f) && abs(span - baseSpan) > Ui.dp(context, if (writing) 60f else 26f)) {
                    zoomOn = true; lastSpan = span
                    if (!panOn) { panOn = true; panX = sx; panY = sy }
                }
            }
            if (!panOn && hypot(sx - baseX, sy - baseY) > Ui.dp(context, if (writing) 44f else 14f)) { panOn = true; panX = sx; panY = sy }
        } else if (!panOn && !wasMulti && !palm && !writing && !wholePageShown()) {
            // 한 손가락: 쪽이 화면보다 클 때만. 펜을 쓰던 화면이면 더 크게 끌어야 움직인다
            if (hypot(sx - baseX, sy - baseY) > Ui.dp(context, if (inkTool() && stylusSeen) 32f else 14f)) { panOn = true; panX = sx; panY = sy }
        }
        if (panOn) {
            m.postTranslate(sx - panX, sy - panY)
            panX = sx; panY = sy
            moved = true
        }
        if (moved) { clampPan(); afterMove() }
        return true
    }

    private fun widthShown(): Boolean {
        val r = RectF(0f, 0f, viewW, viewH)
        m.mapRect(r)
        return r.width() <= width + 1
    }

    /** 쪽이 손가락을 따라온다. 넘길 쪽이 없으면 조금만 따라오다 만다 */
    private fun follow() {
        val ok = callback?.canTurn(if (turnX < 0) 1 else -1) == true
        translationX = if (ok) turnX else turnX * 0.2f
    }

    private fun endTurn(up: Boolean) {
        turning = false
        val dir = if (turnX < 0) 1 else -1
        val quick = abs(turnX) > Ui.dp(context, 36f) && System.currentTimeMillis() - turnAt < 350
        if (up && (quick || abs(turnX) > width * 0.25f) && callback?.canTurn(dir) == true) {
            animate().translationX(-dir * width.toFloat()).setDuration(110).withEndAction {
                callback?.onTurn(dir)
                translationX = dir * width * 0.3f; alpha = 0f
                animate().translationX(0f).alpha(1f).setDuration(170).start()
            }.start()
        } else animate().translationX(0f).alpha(1f).setDuration(140).start()
    }

    /** 쪽 전체가 화면에 다 보이는가(그러면 한 손가락으로 옮길 일이 없다) */
    private fun wholePageShown(): Boolean {
        val r = RectF(0f, 0f, viewW, viewH)
        m.mapRect(r)
        return r.width() <= width + 1 && r.height() <= height + 1
    }

    /** 쪽이 화면 밖으로 밀려나지 않게: 화면보다 작은 쪽은 가운데, 큰 쪽은 가장자리가 화면의 12%까지만 들어온다 */
    private fun clampPan() {
        val r = RectF(0f, 0f, viewW, viewH)
        m.mapRect(r)
        fun d(lo: Float, hi: Float, size: Float): Float {
            if (hi - lo <= size) return (size - (lo + hi)) / 2
            val k = size * 0.12f
            return if (lo > k) k - lo else if (hi < size - k) size - k - hi else 0f
        }
        m.postTranslate(d(r.left, r.right, width.toFloat()), d(r.top, r.bottom, height - room))
    }

    /** 글을 고치는 동안 자판과 막대가 아래에서 가리는 높이(px): 그만큼 쪽을 더 올릴 수 있다 */
    private var room = 0f
    fun give(px: Float) {
        if (abs(px - room) < 1f) return
        room = px; clampPan(); afterMove()
    }

    // ───── 자판이 떠 있는 동안: 쪽을 줄이지 않고, 적는 자리를 읽을 만한 크기로 보여 준다(1066) ─────
    private class Parked(val m: Matrix, val fitted: Boolean, val h: Int)
    private var parked: Parked? = null
    private var typeAt: FloatArray? = null       // 적는 자리 x, y, 글자 크기(쪽 좌표)
    private var myScale = 0f                       // 내가 맞춘 배율(손으로 바꿨으면 되돌리지 않는다)

    private fun typing(): Boolean = typeAt != null || android.os.Build.VERSION.SDK_INT < 30 ||
        (rootWindowInsets?.isVisible(android.view.WindowInsets.Type.ime()) ?: false)

    private fun park(h: Int) { parked = Parked(Matrix(m), fitted, h); myScale = scale() }

    /** 자판이 내려갔다: 적기 전의 자리로 */
    private fun unpark() {
        val k = parked ?: return
        parked = null; room = 0f
        if (abs(scale() - myScale) < 0.02f * myScale) { if (k.fitted) { fit(); return }; m.set(k.m) }
        clampPan(); afterMove()
    }

    private fun settle() {
        val f = typeAt ?: return
        room = height * 0.8f
        val k = (Ui.dp(context, 15f) / max(1f, f[2]) / scale()).coerceIn(1f, 5f)
        val p = floatArrayOf(f[0], f[1]); m.mapPoints(p)
        if (k > 1.01f) m.postScale(k, k, p[0], p[1])
        m.postTranslate(if (k > 1.01f || p[0] !in 0f..width * 0.6f) width * 0.1f - p[0] else 0f, height * 0.2f - p[1])
        myScale = scale()
        clampPan(); afterMove()
    }

    /** 아래에서 글을 적는 창이 떴다: 쪽의 (x, y)가 화면 위쪽에, [size] 크기의 글자가 읽히게 */
    fun lookAt(x: Float, y: Float, size: Float) {
        if (parked == null) park(height)
        typeAt = floatArrayOf(x, y, size); settle()
    }

    fun lookAway() {
        typeAt = null
        val k = parked ?: return
        if (height >= k.h * 0.97f) unpark()
    }

    /** 쪽을 위아래로 옮긴다(고치는 줄이 가려지지 않게) */
    fun nudge(dy: Float) { if (abs(dy) >= 1f) { m.postTranslate(0f, dy); clampPan(); afterMove() } }

    private fun toPage(x: Float, y: Float): FloatArray {
        val p = floatArrayOf(x, y)
        inv.mapPoints(p)
        return p
    }

    private var tapAt = 0L
    private var fingers = 1

    /** 가림 테이프를 톡: 떼었다 붙였다 한다. 테이프가 있었으면 true */
    /** 되돌리기에 남기지 않고 획 하나를 바꾼다. 순서에 들어 있으면 거기서도 같은 획이 되게 */
    private fun trade(i: Int, new: Stroke) {
        val old = strokes[i]; strokes[i] = new
        fun m(l: List<Stroke>) = l.map { if (it === old) new else it }
        if (tracks.isNotEmpty()) tracks = tracks.map { t -> t.with(looks = t.looks.map(::m)) }
        ord = ord?.let { Ordering(m(it.before), it.edit, it.id, it.recent) }
    }

    fun tapTape(x: Float, y: Float): Boolean {
        val i = strokes.indices.reversed().firstOrNull { strokes[it].tool == Stroke.TOOL_TAPE && Ink.hits(strokes[it], x, y, 1f) } ?: return false
        trade(i, strokes[i].let { it.with(x = if (Notes.isOpen(it)) "" else "open") })
        performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
        callback?.onInkChanged(); invalidate()
        return true
    }

    /** 이 쪽의 테이프를 모두 떼거나 붙인다 */
    fun allTapes(open: Boolean) { for ((i, s) in strokes.withIndex()) if (s.tool == Stroke.TOOL_TAPE) trade(i, s.with(x = if (open) "open" else "")); callback?.onInkChanged(); invalidate() }
    /** 글상자 하나만 골랐으면 그것 */
    val oneText get() = selection.singleOrNull()?.let { strokes.getOrNull(it) }?.takeIf { it.tool == Stroke.TOOL_TEXT }
    val hasTape get() = strokes.any { it.tool == Stroke.TOOL_TAPE }

    /** 필기 하나를 더하거나(old = null) 바꾸거나(둘 다) 뺀다(new = null) */
    fun putNote(old: Stroke?, new: Stroke?, select: Boolean = false) {
        val before = strokes.toList()
        val i = if (old == null) -1 else strokes.indexOfFirst { it === old }
        if (old != null && i < 0) return
        clearSelection()
        if (i >= 0) { if (new != null) strokes[i] = new else strokes.removeAt(i) } else if (new != null) strokes.add(new) else return
        pushUndo(before)
        if (select && new != null) { selection = setOf(if (i >= 0) i else strokes.size - 1); callback?.onSelectionChanged(1) }
        invalidate()
    }

    /** 사진을 지금 보이는 곳 가운데에 넣고 골라 둔다 */
    fun putPicture(name: String) {
        val b = Notes.picture(name) ?: return
        val c = toPage(width / 2f, height / 2f)
        var w = min(viewW * 0.5f, width / scale() * 0.6f); var h = w * b.height / b.width
        val top = viewH * 0.6f; if (h > top) { w *= top / h; h = top }
        val x = (c[0] - w / 2).coerceIn(0f, max(0f, viewW - w)); val y = (c[1] - h / 2).coerceIn(0f, max(0f, viewH - h))
        putNote(null, Stroke(Stroke.TOOL_PIC, Color.BLACK, 1f, Notes.ring(x, y, w, h), x = name, at = System.currentTimeMillis()), select = true)
    }

    /** 도형·테이프·글상자를 끌어 만든다 */
    private fun dragNote(e: MotionEvent) {
        val p = toPage(e.x, e.y)
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> { clearSelection(); from = p; made = null; rulerSide = 0 }
            MotionEvent.ACTION_MOVE -> {
                val a = from ?: return
                val far = hypot(p[0] - a[0], p[1] - a[1]) * scale() > Ui.dp(context, 8f)
                made = if (!far && made == null) null else when (tool) {
                    TOOL_SHAPE -> Notes.shape(shapeKind, a[0], a[1], p[0], p[1], shapeColor, shapeWidth, shapeFill, shapeDash, shapeEven, angleSnap)
                    TOOL_TAPE -> { val q = Notes.straight(a[0], a[1], p[0], p[1]); Stroke(Stroke.TOOL_TAPE, tapeColor, tapeWidth, floatArrayOf(a[0], a[1], 1f, q[0], q[1], 1f), at = System.currentTimeMillis()) }
                    else -> Stroke(Stroke.TOOL_SHAPE, Ui.KEY, 1.5f / scale(), Notes.ring(min(a[0], p[0]), min(a[1], p[1]), abs(p[0] - a[0]), abs(p[1] - a[1])), x = "{\"d\":\"dash\"}")
                }
                invalidate()
            }
            MotionEvent.ACTION_UP -> {
                val a = from ?: return; val s = made
                from = null; made = null
                when {
                    tool == TOOL_TEXT -> {
                        val hit = if (s == null) strokes.lastOrNull { it.tool == Stroke.TOOL_TEXT && Ink.hits(it, p[0], p[1], 4f) } else null
                        if (hit != null) callback?.onNoteText(hit, 0f, 0f, 0f)
                        else if (s != null) callback?.onNoteText(null, min(a[0], p[0]), min(a[1], p[1]), max(textSize * 3, abs(p[0] - a[0])))
                        else callback?.onNoteText(null, a[0], a[1], max(textSize * 6, min(viewW * 0.5f, viewW * 0.96f - a[0])))
                    }
                    s != null -> putNote(null, s)
                    else -> tapTape(p[0], p[1])
                }
                invalidate()
            }
            else -> { from = null; made = null; invalidate() }
        }
    }

    private fun laser(e: MotionEvent) {
        val now = android.os.SystemClock.uptimeMillis().toFloat() % 1e6f
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                val first = e.actionMasked == MotionEvent.ACTION_DOWN
                for (h in 0 until e.historySize) toPage(e.getHistoricalX(h), e.getHistoricalY(h)).let { beam += floatArrayOf(it[0], it[1], now, 0f) }
                toPage(e.x, e.y).let { beam += floatArrayOf(it[0], it[1], now, if (first) 1f else 0f) }
            }
        }
        postInvalidateOnAnimation()
    }

    /** 레이저 자국: 1.1초에 걸쳐 사라진다 */
    private fun drawBeam(c: Canvas) {
        if (beam.isEmpty()) return
        val now = android.os.SystemClock.uptimeMillis().toFloat() % 1e6f
        val gone = beam.count { abs(now - it[2]) > 1100f }
        if (gone > 0) beam.subList(0, gone).clear()
        val w = Ui.dp(context, 4f) / scale()
        for ((color, k) in listOf(0xFFE03131.toInt() to 2.6f, Color.WHITE to 0.8f)) {
            beamPaint.color = color; beamPaint.strokeWidth = w * k
            for (i in 1 until beam.size) { val a = beam[i - 1]; val b = beam[i]; if (b[3] == 1f) continue
                beamPaint.alpha = ((1 - (now - b[2]) / 1100f).coerceIn(0f, 1f) * (if (k > 1) 150 else 255)).toInt(); c.drawLine(a[0], a[1], b[0], b[1], beamPaint) }
        }
        postInvalidateOnAnimation()
    }

    // ───── 고른 필기의 손잡이: 위 = 돌리기, 오른쪽 아래 = 키우기, 오른쪽(글상자 하나) = 너비 ─────

    private fun knobs(): Array<FloatArray?>? {
        if (tool != TOOL_LASSO || !inkEnabled || moving) return null
        val b = selectionBounds() ?: return null
        m.mapRect(b)
        val gap = Ui.dp(context, 34f)
        val up = if (b.top - gap > Ui.dp(context, 70f)) b.top - gap else b.bottom + gap
        val one = selection.singleOrNull()?.let { strokes.getOrNull(it) }
        return arrayOf(floatArrayOf(b.centerX(), up), floatArrayOf(b.right, b.bottom), if (one?.tool == Stroke.TOOL_TEXT) { val q = one.pts; floatArrayOf((q[3] + q[6]) / 2, (q[4] + q[7]) / 2).also { m.mapPoints(it) } } else null)
    }
    private fun knobAt(x: Float, y: Float): Int {
        val k = knobs() ?: return 0
        return k.withIndex().filter { it.value != null }.map { it.index + 1 to hypot(x - it.value!![0], y - it.value!![1]) }.filter { it.second < Ui.dp(context, 24f) }.minByOrNull { it.second }?.first ?: 0
    }

    private fun startTwist(k: Int, p: FloatArray) {
        twist = k
        val b = selectionBounds()!!
        twC = if (k == 1) floatArrayOf(b.centerX(), b.centerY()) else floatArrayOf(b.left + 8f, b.top + 8f)
        twFrom = if (k == 1) Math.toDegrees(kotlin.math.atan2(p[1] - twC[1], p[0] - twC[0]).toDouble()).toFloat() else hypot(p[0] - twC[0], p[1] - twC[1])
        // 하나만 골랐고 기울기를 아는 것이면 그 기울기가 0·90·180·270도에 붙는다
        twBase = selection.singleOrNull()?.let { strokes[it] }?.let { s -> if ((s.isBox || s.tool == Stroke.TOOL_TAPE || s.tool == Stroke.TOOL_SHAPE && Regex("\"k\":\"(rect|line|arrow|both|axes)\"").containsMatchIn(s.x)) && s.n > 1)
            Math.toDegrees(kotlin.math.atan2(s.pts[4] - s.pts[1], s.pts[3] - s.pts[0]).toDouble()).toFloat() else null } ?: 0f
        twDeg = twBase
    }
    private fun moveTwist(p: FloatArray) {
        live = when (twist) {
            1 -> {
                val a = Math.toDegrees(kotlin.math.atan2(p[1] - twC[1], p[0] - twC[0]).toDouble()).toFloat()
                val to = Notes.magnet(twBase + a - twFrom)
                if (to % 90f == 0f && twDeg % 90f != 0f) performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
                twDeg = to
                selection.associateWith { strokes[it].turned(twC[0], twC[1], to - twBase) }
            }
            2 -> { val k = (hypot(p[0] - twC[0], p[1] - twC[1]) / max(1f, twFrom)).coerceIn(0.1f, 10f); selection.associateWith { strokes[it].scaled(twC[0], twC[1], k) } }
            else -> selection.associateWith { i -> strokes[i].let { s ->
                val d = max(1e-3f, Notes.textWidth(s)); val ux = (s.pts[3] - s.pts[0]) / d; val uy = (s.pts[4] - s.pts[1]) / d
                Notes.text(s, Notes.words(s), w = max(s.width * 1.5f, (p[0] - s.pts[0]) * ux + (p[1] - s.pts[1]) * uy)) } }
        }
        invalidate()
    }
    private fun endTwist(ok: Boolean) {
        val l = live; twist = 0; live = null
        if (ok && l != null) { val before = strokes.toList(); for ((i, s) in l) strokes[i] = s; pushUndo(before) }
        invalidate()
    }

    /** 돌리는 중: 가운데에 지금 각도 */
    private fun angleBadge(c: Canvas, at: FloatArray, deg: Float) {
        val p = floatArrayOf(at[0], at[1]); m.mapPoints(p)
        val d = Ui.dp(context, 1f); val a = ((Math.round(deg) % 360) + 360) % 360
        handlePaint.color = if (a % 90 == 0) Ui.SELECT else 0xFF4A4742.toInt(); c.drawRoundRect(p[0] - 26 * d, p[1] - 15 * d, p[0] + 26 * d, p[1] + 15 * d, 15 * d, 15 * d, handlePaint)
        handlePaint.color = Color.WHITE; handlePaint.textSize = 14 * d; handlePaint.textAlign = Paint.Align.CENTER; c.drawText("$a°", p[0], p[1] + 5 * d, handlePaint)
    }

    private fun drawKnobs(c: Canvas) {
        if (twist == 1) {          // 돌리는 중: 지금 각도
            angleBadge(c, twC, twDeg)
        }
        if (twist != 0) return
        val k = knobs() ?: return
        val d = Ui.dp(context, 1f)
        for ((i, q) in k.withIndex()) { q ?: continue
            handlePaint.color = Ui.SELECT; c.drawCircle(q[0], q[1], 12 * d, handlePaint)
            handleLine.color = Color.WHITE; handleLine.strokeWidth = 2 * d
            val x = q[0]; val y = q[1]; val r = 5.5f * d
            when (i) {
                0 -> { c.drawArc(x - r, y - r, x + r, y + r, -40f, 290f, false, handleLine); val ax = x + r * 0.77f; val ay = y - r * 0.64f; c.drawLine(ax, ay, ax + d, ay - 4.5f * d, handleLine); c.drawLine(ax, ay, ax - 4.5f * d, ay - 0.5f * d, handleLine) }
                1 -> { c.drawLine(x - r * .8f, y - r * .8f, x + r * .8f, y + r * .8f, handleLine); c.drawLine(x + r * .8f, y + r * .8f, x, y + r * .8f, handleLine); c.drawLine(x + r * .8f, y + r * .8f, x + r * .8f, y, handleLine) }
                else -> { c.drawLine(x - r, y, x + r, y, handleLine); for (g in listOf(-1, 1)) { c.drawLine(x + g * r, y, x + g * r * .4f, y - r * .6f, handleLine); c.drawLine(x + g * r, y, x + g * r * .4f, y + r * .6f, handleLine) } }
            }
        }
    }

    private val snapRunnable = Runnable { trySnap() }
    private var holdX = 0f
    private var holdY = 0f

    private val tapDown = FloatArray(2)
    private var tapTime = 0L

    /** 재생하는 중: 확대·옮기기·쪽 넘기기는 그대로 되고, 톡 누르면 다음 모습으로 넘어간다 */
    private fun showTouch(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> { tapDown[0] = e.x; tapDown[1] = e.y; tapTime = System.currentTimeMillis() }
            MotionEvent.ACTION_POINTER_DOWN -> tapTime = 0
            MotionEvent.ACTION_UP -> if (System.currentTimeMillis() - tapTime < 400 && hypot(e.x - tapDown[0], e.y - tapDown[1]) < Ui.dp(context, 12f)) {
                gesture(e)
                val p = toPage(e.x, e.y)
                if (tapTape(p[0], p[1])) return true
                callback?.onShowTap(if (e.x < width * 0.3f) -1 else 1)
                return true
            }
        }
        return gesture(e)
    }

    private fun draw(e: MotionEvent, stylus: Boolean) {
        if (show != null) { show = null; invalidate() }      // 움직이는 중에 펜을 대면 바로 다음 모습에서 쓴다
        val effTool = when {
            stylus && isEraserEvent(e) -> TOOL_ERASER
            else -> tool
        }
        if (effTool == TOOL_LASER) { laser(e); return }
        if (from != null || effTool == TOOL_SHAPE || effTool == TOOL_TAPE || effTool == TOOL_TEXT) { dragNote(e); return }
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                when (effTool) {
                    TOOL_ERASER -> if (areaErase && !(stylus && tool != TOOL_ERASER)) {
                        lassoErase = true
                        lasso = FloatArray(512); lassoN = 0
                        addLasso(toPage(e.x, e.y))
                    } else {
                        erasing = true
                        eraseBefore = strokes.toList()
                        eraseAt(e.x, e.y)
                    }
                    TOOL_LASSO -> {
                        val p = toPage(e.x, e.y)
                        val b = selectionBounds()
                        val k = knobAt(e.x, e.y)
                        if (k != 0) startTwist(k, p)
                        else if (b != null && b.contains(p[0], p[1])) {
                            moving = true; moveFrom = p; moveD = floatArrayOf(0f, 0f)
                        } else {
                            clearSelection()
                            lassoErase = false
                            lasso = FloatArray(512); lassoN = 0
                            addLasso(p)
                        }
                    }
                    else -> {
                        clearSelection()
                        curTool = effTool
                        cur = FloatArray(768); curN = 0; snapped = null
                        rub = emptySet(); rubN = 0
                        rulerSide = ruler.side(e.x, e.y)
                        val plain = rulerSide == 0 && !(if (effTool == TOOL_HL) straightHl else straightPen)
                        rubOn = plain && effTool != TOOL_HL && strokes.isNotEmpty() && Settings.rubErase(context)
                        addPoint(e.x, e.y, pressure(e, stylus))
                        holdX = e.x; holdY = e.y
                        if (plain) main.postDelayed(snapRunnable, SNAP_MS)
                    }
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (erasing) {
                    for (h in 0 until e.historySize) eraseAt(e.getHistoricalX(h), e.getHistoricalY(h))
                    eraseAt(e.x, e.y)
                } else if (twist != 0) moveTwist(toPage(e.x, e.y))
                else if (moving) {
                    val p = toPage(e.x, e.y)
                    moveD = floatArrayOf(p[0] - moveFrom[0], p[1] - moveFrom[1])
                    invalidate()
                } else if (lasso != null) {
                    for (h in 0 until e.historySize) addLasso(toPage(e.getHistoricalX(h), e.getHistoricalY(h)))
                    addLasso(toPage(e.x, e.y))
                    invalidate()
                } else if (cur != null && snapped == null) {
                    for (h in 0 until e.historySize) {
                        addPoint(e.getHistoricalX(h), e.getHistoricalY(h),
                            if (stylus) e.getHistoricalPressure(h) else FINGER_PRESSURE)
                    }
                    addPoint(e.x, e.y, pressure(e, stylus))
                    if (hypot(e.x - holdX, e.y - holdY) > HOLD_SLOP) {
                        holdX = e.x; holdY = e.y
                        main.removeCallbacks(snapRunnable)
                        if (rulerSide == 0 && !(if (curTool == TOOL_HL) straightHl else straightPen)) main.postDelayed(snapRunnable, SNAP_MS)
                    }
                    if (rubOn && curN >= rubN + 6) lookRub()
                    invalidate()
                }
            }
            MotionEvent.ACTION_UP -> {
                main.removeCallbacks(snapRunnable)
                when {
                    twist != 0 -> endTwist(true)
                    erasing -> {
                        erasing = false
                        val before = eraseBefore
                        eraseBefore = null
                        if (before != null && (before.size != strokes.size || before.indices.any { before[it] !== strokes[it] })) pushUndo(before)
                    }
                    moving -> {
                        moving = false
                        if (abs(moveD[0]) + abs(moveD[1]) > 0.5f) {
                            val before = strokes.toList()
                            for (i in selection) strokes[i] = strokes[i].moved(moveD[0], moveD[1])
                            pushUndo(before)
                        }
                        moveD = floatArrayOf(0f, 0f)
                    }
                    lasso != null -> {
                        val poly = lasso!!.copyOf(lassoN * 2)
                        lasso = null
                        if (lassoErase) eraseArea(poly)
                        else {
                            selection = if (smallLasso(poly)) tapSelect(poly) else Ink.lassoSelect(strokes, poly)
                            callback?.onSelectionChanged(selection.size)
                        }
                    }
                    cur != null -> commitStroke()
                }
                invalidate()
            }
            MotionEvent.ACTION_CANCEL -> cancelDrawing()
        }
    }

    private fun pressure(e: MotionEvent, stylus: Boolean) = if (stylus) e.pressure else FINGER_PRESSURE

    private fun addPoint(x: Float, y: Float, p: Float) {
        var a = cur ?: return
        val w = (if (curTool == TOOL_HL) hlWidth else penWidth) * scale() / 2
        val q = if (rulerSide != 0) ruler.stick(x, y, rulerSide, w).let { toPage(it[0], it[1]) } else toPage(x, y)
        if (if (curTool == TOOL_HL) straightHl else straightPen) {       // 곧게: 시작점과 지금 점만
            if (curN == 0) { a[0] = q[0]; a[1] = q[1]; a[2] = 0.7f; curN = 1; return }
            val t = if (angleSnap && rulerSide == 0) Notes.straight(a[0], a[1], q[0], q[1]) else q
            a[3] = t[0]; a[4] = t[1]; a[5] = 0.7f; curN = 2
            return
        }
        if (curN > 0) {
            val dx = q[0] - a[3 * curN - 3]
            val dy = q[1] - a[3 * curN - 2]
            if (dx * dx + dy * dy < 0.04f) return
        }
        if (3 * curN + 3 > a.size) { a = a.copyOf(a.size * 2); cur = a }
        a[3 * curN] = q[0]; a[3 * curN + 1] = q[1]; a[3 * curN + 2] = p.coerceIn(0f, 1f)
        curN++
    }

    private fun addLasso(p: FloatArray) {
        var a = lasso ?: return
        if (2 * lassoN + 2 > a.size) { a = a.copyOf(a.size * 2); lasso = a }
        a[2 * lassoN] = p[0]; a[2 * lassoN + 1] = p[1]; lassoN++
    }

    private fun currentStroke(): Stroke? {
        val a = cur ?: return null
        if (curN == 0) return null
        return if (curTool == TOOL_HL) Stroke(Stroke.TOOL_HL, hlColor, hlWidth, a.copyOf(curN * 3), 0.4f, at = System.currentTimeMillis())
        else Stroke(penType, penColor, penWidth, a.copyOf(curN * 3), x = if (penType == Stroke.TOOL_DASH) dashKind else "", at = System.currentTimeMillis())
    }

    /** 문질러 지우는 중인가: 지워질 획은 미리 흐리게 보여 준다 */
    private fun lookRub() {
        rubN = curN
        val was = rub.isEmpty()
        rub = Rub.find(cur ?: return, curN, strokes, Ui.dp(context, 1f) / fitScale())
        if (was && rub.isNotEmpty()) performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
    }

    private fun trySnap() {
        if (rub.isNotEmpty()) return
        val s = currentStroke() ?: return
        val r = Ink.recognize(s) ?: return
        snapped = r
        performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
        invalidate()
    }

    private fun commitStroke() {
        if (rubOn && snapped == null && cur != null) lookRub()
        val s = snapped ?: currentStroke()
        val out = rub
        cur = null; curN = 0; snapped = null; rub = emptySet()
        if (s == null) return
        // 테이프를 펜으로 톡: 점을 찍지 않고 떼었다 붙인다
        if (out.isEmpty() && s.n > 0 && max(s.bounds.width(), s.bounds.height()) - 2 * s.width < Ui.dp(context, 3f) / scale() && tapTape(s.pts[0], s.pts[1])) return
        val before = strokes.toList()
        if (out.isNotEmpty()) {
            strokes = strokes.filterIndexedTo(ArrayList()) { i, _ -> i !in out }
            pushUndo(before)
            return
        }
        strokes.add(s)
        pushUndo(before)
    }

    private fun cancelDrawing() {
        main.removeCallbacks(snapRunnable)
        cur = null; curN = 0; snapped = null; rub = emptySet()
        if (erasing) {
            eraseBefore?.let { strokes = it.toMutableList() }
            erasing = false; eraseBefore = null
        }
        lasso = null; moving = false; from = null; made = null
        if (twist != 0) endTwist(false)
        invalidate()
    }

    /** 올가미를 그리지 않고 톡 눌렀나 */
    private fun smallLasso(poly: FloatArray): Boolean {
        val r = RectF(poly[0], poly[1], poly[0], poly[1])
        for (i in 0 until poly.size / 2) r.union(poly[2 * i], poly[2 * i + 1])
        return max(r.width(), r.height()) * scale() < Ui.dp(context, 10f)
    }

    /** 톡 누른 자리에서 가장 가까운(12dp 안) 획 하나를 고른다 */
    private fun tapSelect(poly: FloatArray): Set<Int> {
        val r = Ui.dp(context, 12f) / scale()
        for (q in listOf(r / 3, r)) for (i in strokes.indices.reversed()) if (Ink.hits(strokes[i], poly[0], poly[1], q)) return setOf(i)
        return emptySet()
    }

    /** 범위 지우개: 둘러싼 안쪽의 필기를 지운다(걸친 획은 안쪽만 잘라 낸다. 거의 다 들어왔으면 통째로) */
    private fun eraseArea(poly: FloatArray) {
        if (poly.size < 6 || smallLasso(poly)) return
        val b = RectF(poly[0], poly[1], poly[0], poly[1])
        for (i in 0 until poly.size / 2) b.union(poly[2 * i], poly[2 * i + 1])
        val next = mutableListOf<Stroke>()
        var changed = false
        for (s in strokes) {
            if (!RectF.intersects(b, s.bounds)) { next += s; continue }
            if (Ink.insideShare(s, poly) >= 0.9f) { changed = true; continue }
            if (s.isThing) { next += s; continue }
            val parts = if (s.tool == Stroke.TOOL_SHAPE) Notes.loosen(s).map { q -> Ink.cut(q, max(1.5f, q.width / 2)) { x, y -> Ink.inside(poly, x, y) } to q }.let { l -> if (l.all { it.first == null }) null else l.flatMap { it.first ?: listOf(it.second) } }
                else Ink.cut(s, max(1.5f, s.width / 2)) { x, y -> Ink.inside(poly, x, y) }
            if (parts == null) next += s else { next += parts; changed = true }
        }
        if (!changed) return
        val before = strokes.toList()
        strokes = next
        pushUndo(before)
        invalidate()
    }

    private fun eraseAt(x: Float, y: Float) {
        val p = toPage(x, y)
        eraserAt = p
        val r = ERASER_PX / scale()
        var changed = false
        if (partialErase) {
            val next = mutableListOf<Stroke>()
            for (s in strokes) {
                if (!s.isThing && Ink.hits(s, p[0], p[1], r)) { next += splitStroke(s, p[0], p[1], r); changed = true } else next += s
            }
            if (changed) { strokes.clear(); strokes.addAll(next) }
        } else {
            val it = strokes.iterator()
            while (it.hasNext()) if (it.next().let { s -> !s.isThing && Ink.hits(s, p[0], p[1], r) }) { it.remove(); changed = true }
        }
        if (changed) callback?.onInkChanged()
        invalidate()
    }

    // ───────────── 되돌리기·선택 ─────────────

    private fun pushUndo(before: List<Stroke>) {
        undoStack.addLast(Past(before, tracks, ord))
        if (ord == null) tracks = Tracks.sync(tracks, before, strokes)
        trim()
    }

    private fun trim() {
        if (undoStack.size > 200) undoStack.removeFirst()
        redoStack.clear()
        callback?.onInkChanged()
    }

    fun canUndo() = undoStack.isNotEmpty()
    fun canRedo() = redoStack.isNotEmpty()

    fun undo() {
        val prev = undoStack.removeLastOrNull() ?: return
        redoStack.addLast(now())
        back(prev)
        callback?.onInkChanged()
        invalidate()
    }

    fun redo() {
        val next = redoStack.removeLastOrNull() ?: return
        undoStack.addLast(now())
        back(next)
        callback?.onInkChanged()
        invalidate()
    }

    private fun now() = Past(strokes.toList(), tracks, ord)

    private fun back(p: Past) {
        show = null
        strokes = p.strokes.toMutableList(); tracks = p.tracks; ord = p.ord
        clearSelection()
        callback?.onOrder()
    }

    // ───────────── 순서 ─────────────

    /** 저장할 필기. 순서를 적는 중이면 여기서 끝냈을 때의 것 */
    fun state(): Inked = Inked(strokes.toList(), tracks).let { p -> ord?.let { Tracks.finish(it, p, viewW * 0.04f) } ?: p }

    private fun setInk(p: Inked, o: Ordering? = null) {
        undoStack.addLast(now())
        strokes = p.strokes.toMutableList(); tracks = p.tracks; ord = o
        clearSelection(); trim(); callback?.onOrder(); invalidate()
    }

    /** 순서 적기: 이제부터 지우고 쓰는 것이 다음 모습이 된다 */
    fun startOrder() {
        if (ord != null) return
        ord = Ordering(strokes.toList())
        callback?.onOrder(); invalidate()
    }

    /** 지금까지 적은 것을 한 모습으로 마친다. more면 이어서 다음 모습을 적는다. 바뀐 것이 있었으면 true */
    fun endOrder(more: Boolean = false): Boolean {
        val o = ord ?: return false
        cancelDrawing()
        val was = Tracks.same(o.before)
        val changed = o.before.size != strokes.size || strokes.any { it !in was }
        if (changed || o.edit >= 0) {
            val p = state()
            val made = p.tracks.filter { t -> tracks.none { it === t } }.map { it.id }
            setInk(p, if (more) Ordering(p.strokes, recent = o.recent + made) else null)
        } else { ord = if (more) o else null; callback?.onOrder(); invalidate() }
        return changed
    }

    /** 고른 필기가 들어 있는 순서 요소 */
    fun trackOfSelection(): Track? = Tracks.same(picked()).let { s -> tracks.firstOrNull { t -> t.last.any { it in s } } }

    /** 이미 쓴 것에 순서 붙이기: 나중에 나타나거나(appear) 나중에 사라진다 */
    fun wrapSelection(appear: Boolean) {
        val s = picked(); if (s.isEmpty()) return
        if (ord != null) endOrder()
        val t = Track(Stroke.newId(), if (appear) listOf(emptyList(), s) else listOf(s, emptyList()))
        setInk(Inked(if (appear) strokes.toList() else Tracks.swapped(strokes, s, emptyList()), tracks + t))
    }

    /** k째 모습을 쪽에 꺼내 고친다 */
    fun editLook(id: Long, k: Int) {
        if (ord != null) endOrder()
        val t = tracks.firstOrNull { it.id == id } ?: return
        val l = Tracks.swapped(strokes, t.last, t.looks[k])
        setInk(Inked(l, tracks), Ordering(l, k, id))
    }

    /** 모습을 빼거나 차례를 바꾼다. 모습이 하나만 남으면 순서가 없는 보통 필기가 된다 */
    fun setTrack(id: Long, looks: List<List<Stroke>>, fx: Int) {
        if (ord != null) endOrder()
        val t = tracks.firstOrNull { it.id == id } ?: return
        setInk(Inked(Tracks.swapped(strokes, t.last, looks.last()), Tracks.tidy(tracks.map { if (it === t) t.with(looks, fx) else it })))
    }

    /** 전체 재생에서 몇째로 나올지 */
    fun moveTrack(from: Int, to: Int) {
        if (ord != null) endOrder()
        setInk(Inked(strokes.toList(), tracks.toMutableList().apply { add(to, removeAt(from)) }))
    }

    /** 재생을 시작한다. id가 0이면 이 쪽의 모든 순서를 차례로, 아니면 그 요소만 */
    fun startRun(id: Long) {
        if (ord != null) endOrder()
        val l = tracks.filter { id == 0L || it.id == id }
        runIds = l.map { it.id }; runAt.clear(); for (t in l) runAt[t.id] = 0
        veil = Tracks.same(l.flatMap { it.last }); step = 0; show = null
        showing = true
        callback?.onOrder(); invalidate()
    }

    fun endRun() {
        if (!showing) return
        show = null; runIds = emptyList(); runAt.clear(); veil = emptySet(); step = 0; showSpeed = 1f
        showing = false
        callback?.onOrder(); invalidate()
    }

    /** k번 넘긴 모습으로 간다. 한 걸음이면 움직이며 */
    fun goStep(k: Int) {
        if (!showing || k !in 0..steps) return
        var left = k; val from = HashMap(runAt); val moved = ArrayList<Track>()
        for (t in tracks) if (t.id in runIds) {
            val q = min(left, t.looks.size - 1); left -= q
            if (runAt[t.id] != q) moved += t
            runAt[t.id] = q
        }
        show = null
        moved.singleOrNull()?.let { t ->
            val a = from[t.id]!!; val b = runAt[t.id]!!
            show = SceneShow(t.looks[a], t.looks[b], if (t.fx == Tracks.FX_NONE || b > a) t.fx else Tracks.FX_FADE, pageW).takeIf { it.length > 0f }
            showId = t.id; showAt = android.os.SystemClock.uptimeMillis()
        }
        step = k
        callback?.onOrder(); invalidate()
    }

    /** 움직이는 중인가, 얼마나 남았나(ms) */
    fun moving() = showLeft() > 0
    fun showLeft(): Long = show?.let { (it.length / showSpeed - (android.os.SystemClock.uptimeMillis() - showAt)).toLong().coerceAtLeast(0) } ?: 0L
    var showSpeed = 1f

    /** 움직이는 중이면 끝까지 보여 준다. 움직이고 있었으면 true */
    fun endShow(): Boolean { val on = show != null; show = null; invalidate(); return on }

    /** 보기에서 누른 자리의 순서 요소를 고른다. 2 = 표시를 눌렀다, 1 = 요소를 눌렀다, 0 = 없다 */
    fun tapTrack(x: Float, y: Float): Int {
        val q = floatArrayOf(x, y); m.mapPoints(q)
        badges.minByOrNull { hypot(it.second - q[0], it.third - q[1]) }?.let { if (hypot(it.second - q[0], it.third - q[1]) < Ui.dp(context, 22f)) { chosen = it.first; return 2 } }
        val r = Ui.dp(context, 14f) / scale()
        val t = tracks.lastOrNull { t -> t.last.any { Ink.hits(it, x, y, r) } }
            ?: tracks.filter { it.box.contains(x, y) && it.box.width() * it.box.height() < 0.15f * viewW * viewH }.minByOrNull { it.box.width() * it.box.height() }
        chosen = t?.id ?: 0
        return if (t != null) 1 else 0
    }

    /** 순서가 있는 요소의 오른쪽 위에 작은 재생 표시. 누른 요소에는 테두리 */
    private fun drawMarks(c: Canvas) {
        badges = emptyList()
        val look = !inkEnabled && !hideInk && mode != Mode.PHOTO
        if (tracks.isEmpty() || showing || !look && ord == null) return
        val d = Ui.dp(context, 1f); val page = RectF(0f, 0f, viewW, viewH).also { m.mapRect(it) }
        val out = ArrayList<Triple<Long, Float, Float>>()
        for (t in tracks) {
            val b = RectF(t.box); m.mapRect(b)
            if (look && t.id == chosen) {
                val g = RectF(b).apply { inset(-6 * d, -6 * d) }
                handleLine.color = Ui.KEY; handleLine.strokeWidth = 2 * d; c.drawRoundRect(g, 8 * d, 8 * d, handleLine)
            }
            if (look && !showMarks && t.id != chosen) continue
            var x = (b.right + 7 * d).coerceIn(page.left + 11 * d, max(page.left + 11 * d, page.right - 11 * d)); val y = (b.top - 7 * d).coerceAtLeast(page.top + 11 * d)
            while (out.any { hypot(it.second - x, it.third - y) < 23 * d } && x > page.left + 30 * d) x -= 24 * d
            handlePaint.color = Ui.KEY; c.drawCircle(x, y, 10 * d, handlePaint)
            handlePaint.color = Ui.ON_ACCENT
            c.drawPath(android.graphics.Path().apply { moveTo(x - 3 * d, y - 4.6f * d); lineTo(x + 5 * d, y); lineTo(x - 3 * d, y + 4.6f * d); close() }, handlePaint)
            out += Triple(t.id, x, y)
        }
        badges = out
    }

    /** 이 쪽의 필기를 모두 지운다(되돌리기 가능) */
    fun clearInk() = setInk(Inked(emptyList()))

    fun clearSelection() {
        if (selection.isNotEmpty()) {
            selection = emptySet()
            callback?.onSelectionChanged(0)
        }
        invalidate()
    }

    fun deleteSelection() {
        if (selection.isEmpty()) return
        val before = strokes.toList()
        strokes = strokes.filterIndexed { i, _ -> i !in selection }.toMutableList()
        selection = emptySet()
        pushUndo(before)
        callback?.onSelectionChanged(0)
        invalidate()
    }

    fun duplicateSelection() {
        if (selection.isEmpty()) return
        val before = strokes.toList()
        val start = strokes.size
        for (i in selection.sorted()) strokes.add(strokes[i].moved(24f, 24f).fresh())
        selection = (start until strokes.size).toSet()
        pushUndo(before)
        callback?.onSelectionChanged(selection.size)
        invalidate()
    }

    fun scaleSelection(f: Float) {
        val b = selectionBounds() ?: return
        val before = strokes.toList()
        for (i in selection) strokes[i] = strokes[i].scaled(b.centerX(), b.centerY(), f)
        pushUndo(before)
        invalidate()
    }

    fun recolorSelection(color: Int) {
        if (selection.isEmpty()) return
        val before = strokes.toList()
        for (i in selection) {
            val s = strokes[i]
            strokes[i] = s.with(color = color)
        }
        pushUndo(before)
        invalidate()
    }

    private fun selectionBounds(): RectF? {
        if (selection.isEmpty()) return null
        val r = RectF()
        var first = true
        for (i in selection) {
            if (i >= strokes.size) continue
            if (first) { r.set(strokes[i].bounds); first = false } else r.union(strokes[i].bounds)
        }
        if (first) return null
        r.inset(-8f, -8f)
        return r
    }

    // ───────────── 그리기 ─────────────

    /** 쪽 그림(종이·쪽 비트맵·확대 타일·옮기는 그림)을 화면 좌표로. 끌기 시작 때 그 자리를 떠 올 때도 쓴다 */
    private fun drawPageContent(c: Canvas) {
        val vr = RectF(0f, 0f, viewW, viewH)
        m.mapRect(vr)
        c.drawRect(vr, paperPaint)
        val b = base
        if (b != null && !b.isRecycled) c.drawBitmap(b, null, vr, bmpPaint)
        val t = tile
        if (t != null && tileMatrix == m && !t.isRecycled) {
            c.save(); c.clipRect(vr); c.drawBitmap(t, 0f, 0f, null); c.restore()
        }
        if (mode == Mode.VECTOR) for (h in held) { val d = RectF(h.at); m.mapRect(d); c.drawBitmap(h.bmp, null, d, bmpPaint) }
        if (mode == Mode.PHOTO || (covers.isEmpty() && ghostBmp == null)) return
        c.save(); c.clipRect(vr)
        for (cv in covers) {   // 원래 자리들을 비우고(고른 요소의 픽셀만, 또는 상자째)
            val r = RectF(cv.r); m.mapRect(r)
            val mk = cv.mask
            if (mk != null && !mk.isRecycled) c.drawBitmap(mk, null, r, coverPaint) else c.drawRect(r, paperPaint)
        }
        ghostBmp?.let { g ->
            if (!g.isRecycled) {
                val d = RectF(ghostSrc); d.offset(ghostD[0], ghostD[1]); m.mapRect(d)   // 떠 둔 그림을 옮긴 곳에
                if (turnDeg != 0f) { val q = floatArrayOf(turnC[0], turnC[1]); m.mapPoints(q); c.rotate(turnDeg, q[0], q[1]) }
                c.drawBitmap(g, null, d, bmpPaint)
            }
        }
        c.restore()
    }

    override fun onDraw(c: Canvas) {
        val page = RectF(0f, 0f, viewW, viewH)
        val vr = RectF(page)
        m.mapRect(vr)
        // 둘레로 번지는 옅은 그림자(빛은 위에서)
        val u = Ui.dp(context, 1f)
        for (k in 1..6) { val q = k * 1.4f * u; c.drawRoundRect(vr.left - q, vr.top - q + 2 * u, vr.right + q, vr.bottom + q + 2 * u, q, q, shadowPaint) }
        drawPageContent(c)
        if (mode == Mode.PHOTO) return

        c.save()
        c.concat(m)
        c.clipRect(page)
        if (paper.isNotEmpty() && paper != "plain") Papers.draw(c, paper, viewW, viewH)
        if (marks.isNotEmpty()) {
            c.save()
            var k = 1 / scale()
            if (selScaling) { val u = marksBox(); c.scale(scaleK, scaleK, u.left, u.top); k /= scaleK }
            if (turnDeg != 0f) c.rotate(turnDeg, turnC[0], turnC[1])
            c.translate(markOffset[0], markOffset[1])
            val o = outline; val cs = markCells
            if (o != null) ring(c, o, k)
            else if (cs != null) { c.drawPath(cs, markFill); ring(c, cs, k) }
            else { val rr = Ui.dp(context, 3f) * k; for (r in marks) c.drawRoundRect(r, rr, rr, markFill) }   // 글: 테두리 없이 옅은 바탕만
            c.restore()
        }
        val sel = selection
        // 가만히 있는 획은 한 장으로 묶어 둔 것을 쓴다(쓰는 중·재생 중·고른 것을 옮기는 중)
        var done = 0
        val calm = !hideInk && rub.isEmpty() && heardTo <= 0 && (sel.isEmpty() || moving)
        val quiet = if (!calm) emptyList() else if (veil.isEmpty() && sel.isEmpty() && draftOf == null && live == null) strokes
            else strokes.filterIndexed { i, s -> s !== draftOf && s !in veil && i !in sel && live?.get(i) == null }
        if (calm) layer.take(quiet, m, width, height, page, 0)?.let { (b, n) ->
            c.restore(); c.drawBitmap(b, 0f, 0f, null)
            c.save(); c.concat(m); c.clipRect(page)
            for (k in n until quiet.size) Ink.draw(c, quiet[k])
            done = 1
        }
        if (!hideInk) for ((i, s) in strokes.withIndex()) {
            if (s === draftOf || s in veil) continue
            if (done == 1 && i !in sel && live?.get(i) == null) continue
            val now = live?.get(i)
            if (now != null) Ink.draw(c, now)
            else if (heardTo > 0 && s.at > heardTo && s.at in heardFrom..heardEnd) SceneShow.faint(c, s, 0.18f)
            else if (i in rub) SceneShow.faint(c, s, 0.25f)
            else if (i in sel) {
                c.save(); if (moving) c.translate(moveD[0], moveD[1])
                Ink.glow(c, s, Ui.dp(context, 4f) / scale()); Ink.draw(c, s); c.restore()
            } else Ink.draw(c, s)
        }
        if (showing && !hideInk) for (t in tracks) if (t.id in runIds) {
            val sh = show
            if (sh != null && t.id == showId) {
                val u = (android.os.SystemClock.uptimeMillis() - showAt) * showSpeed
                sh.draw(c, u)
                if (u >= sh.length) show = null
                postInvalidateOnAnimation()
            } else for (s in t.looks[runAt[t.id] ?: 0]) Ink.draw(c, s)
        }
        (snapped ?: currentStroke())?.let { if (rub.isEmpty()) Ink.draw(c, it) else SceneShow.faint(c, it, 0.3f) }
        if (!hideInk) { made?.let { Ink.draw(c, it) }; draft?.let { Ink.draw(c, it); if (it.isBox) drawFrame(c, it) }; drawBeam(c) }
        lasso?.let {
            if (lassoN > 1) {
                val p = Path()
                p.moveTo(it[0], it[1])
                for (k in 1 until lassoN) p.lineTo(it[2 * k], it[2 * k + 1])
                // 점선 간격도 화면 크기에 맞춘다. 범위 지우개는 붉은 선 + 옅은 칠
                val k = 1 / scale()
                lassoPaint.pathEffect = android.graphics.DashPathEffect(floatArrayOf(Ui.dp(context, 6f) * k, Ui.dp(context, 4f) * k), 0f)
                lassoPaint.color = if (lassoErase) 0xFFC0392B.toInt() else Ui.SELECT
                lassoPaint.strokeWidth = Ui.dp(context, 1.5f) * k
                lassoFill.color = if (lassoErase) 0x22C0392B else 0x181F7A6B
                c.drawPath(p, lassoFill)
                c.drawPath(p, lassoPaint)
            }
        }
        eraserAt?.let {
            if (erasing || tool == TOOL_ERASER && !areaErase) {
                eraserPaint.strokeWidth = 1.5f / scale()
                c.drawCircle(it[0], it[1], ERASER_PX / scale(), eraserPaint)
            }
        }
        c.restore()
        if (inkEnabled) ruler.draw(c, viewW * scale() / 210f)
        drawMarks(c)
        drawKnobs(c)
        sizeCenter()?.let { (hx, hy) ->
            val r = Ui.dp(context, 11f)
            handlePaint.color = Ui.SELECT
            c.drawCircle(hx, hy, r, handlePaint)
            handleLine.color = Color.WHITE; handleLine.strokeWidth = Ui.dp(context, 2f)
            val a = r * 0.45f; val h = r * 0.55f
            c.drawLine(hx - a, hy - a, hx + a, hy + a, handleLine)
            c.drawLine(hx + a, hy + a, hx + a - h, hy + a, handleLine); c.drawLine(hx + a, hy + a, hx + a, hy + a - h, handleLine)
            c.drawLine(hx - a, hy - a, hx - a + h, hy - a, handleLine); c.drawLine(hx - a, hy - a, hx - a, hy - a + h, handleLine)
        }
        turnCenter()?.let { (hx, hy) ->
            val r = Ui.dp(context, 5.5f); val u1 = Ui.dp(context, 1f)
            handlePaint.color = Ui.SELECT; c.drawCircle(hx, hy, 2 * r, handlePaint)
            handleLine.color = Color.WHITE; handleLine.strokeWidth = 2 * u1
            c.drawArc(hx - r, hy - r, hx + r, hy + r, -40f, 290f, false, handleLine)
            val ax = hx + r * 0.77f; val ay = hy - r * 0.64f
            c.drawLine(ax, ay, ax + u1, ay - 4.5f * u1, handleLine); c.drawLine(ax, ay, ax - 4.5f * u1, ay - 0.5f * u1, handleLine)
        }
        if (selTurning) angleBadge(c, turnC, marksDeg + turnDeg)
        drawGuides(c)
        // 옮기기 손잡이(✥): 이것을 눌러 끌어야 옮겨진다
        handleCenter()?.let { (hx, hy) ->
            val r = Ui.dp(context, 15f)
            handlePaint.color = Ui.SELECT
            c.drawCircle(hx, hy, r, handlePaint)
            handleLine.color = Color.WHITE; handleLine.strokeWidth = Ui.dp(context, 2f)
            val a = r * 0.62f; val h = r * 0.22f
            c.drawLine(hx - a, hy, hx + a, hy, handleLine); c.drawLine(hx, hy - a, hx, hy + a, handleLine)
            for ((dx, dy) in listOf(1f to 0f, -1f to 0f, 0f to 1f, 0f to -1f)) {   // 네 방향 화살촉
                val ex = hx + dx * a; val ey = hy + dy * a
                c.drawLine(ex, ey, ex - dx * h + dy * h, ey - dy * h + dx * h, handleLine)
                c.drawLine(ex, ey, ex - dx * h - dy * h, ey - dy * h - dx * h, handleLine)
            }
        }
    }

    /** 적는 중인 글상자의 둘레 */
    private fun drawFrame(c: Canvas, s: Stroke) { handleLine.color = Ui.SELECT; handleLine.strokeWidth = Ui.dp(context, 1.5f) / scale(); c.drawPath(s.path, handleLine) }

    private val paperLine = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val paperDot = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFA9B6C6.toInt() }

    // ───────────── 부분 지우개·복사·붙여넣기 ─────────────

    /** true: 지우개가 닿은 부분만 지운다(획을 나눔). false: 닿은 획을 통째로 지운다 */
    var partialErase = false

    /** true: 둘러싼 범위 안의 필기를 지운다(범위 지우개). 켜져 있으면 partialErase보다 먼저 */
    var areaErase = false

    /** 획에서 (x, y) 반지름 r 안의 점을 빼고 남은 조각들 */
    private fun splitStroke(s: Stroke, x: Float, y: Float, r: Float): List<Stroke> {
        if (s.tool == Stroke.TOOL_SHAPE) return Notes.loosen(s).flatMap { splitStroke(it, x, y, r) }
        val rr = r + s.width / 2
        return Ink.cut(s, max(1f, rr / 3)) { px, py -> hypot(px - x, py - y) <= rr } ?: listOf(s)
    }

    fun copySelection(): Int {
        if (selection.isEmpty()) return 0
        clipboard = selection.sorted().mapNotNull { strokes.getOrNull(it) }
        return clipboard.size
    }

    fun canPaste() = clipboard.isNotEmpty()

    fun picked(): List<Stroke> = selection.sorted().mapNotNull { strokes.getOrNull(it) }

    /** 모아 둔 필기를 보이는 자리의 가운데에 붙이고 골라 둔다. 쪽보다 크면 줄인다 */
    fun place(l: List<Stroke>) {
        if (l.isEmpty()) return
        val b = Stamps.bounds(l); val at = toPage(width / 2f, height / 2f)
        val before = strokes.toList(); val start = strokes.size
        val dx = at[0].coerceIn(min(b.width() / 2, viewW / 2), max(viewW - b.width() / 2, viewW / 2)) - b.centerX()
        val dy = at[1].coerceIn(min(b.height() / 2, viewH / 2), max(viewH - b.height() / 2, viewH / 2)) - b.centerY()
        for (s in l) strokes.add(s.moved(dx, dy).fresh())
        selection = (start until strokes.size).toSet()
        pushUndo(before)
        val k = min(viewW * 0.9f / max(1f, b.width()), viewH * 0.9f / max(1f, b.height()))
        if (k < 1f) scaleSelection(k)
        callback?.onSelectionChanged(selection.size)
        invalidate()
    }

    /** 복사한 필기를 이 쪽에 붙인다(같은 쪽이면 조금 비켜서). 붙인 것을 골라 둔다. */
    fun paste() {
        if (clipboard.isEmpty()) return
        val before = strokes.toList()
        val start = strokes.size
        val same = clipboard.any { c -> strokes.any { it.pts.contentEquals(c.pts) } }
        for (s in clipboard) strokes.add(if (same) s.moved(30f, 30f).fresh() else s.fresh())
        selection = (start until strokes.size).toSet()
        pushUndo(before)
        callback?.onSelectionChanged(selection.size)
        invalidate()
    }

    companion object {
        /** 사진 파일에 적힌 방향(EXIF)대로 돌린 그림 */
        fun rotateByExif(f: File, b: Bitmap): Bitmap {
            if (!f.name.endsWith(".jpg", true) && !f.name.endsWith(".jpeg", true)) return b
            val deg = try {
                when (ExifInterface(f.absolutePath).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1)) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                    ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                    ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                    else -> 0f
                }
            } catch (e: Exception) { 0f }
            if (deg == 0f) return b
            val r = Bitmap.createBitmap(b, 0, 0, b.width, b.height, Matrix().apply { postRotate(deg) }, true)
            if (r !== b) b.recycle()
            return r
        }

        /** 쪽·묶음을 넘어 붙일 수 있게 앱 안에서 하나 */
        var clipboard: List<Stroke> = emptyList()
        const val TOOL_PEN = 0
        const val TOOL_HL = 1
        const val TOOL_ERASER = 2
        const val TOOL_LASSO = 3
        const val TOOL_SELECT = 4
        const val TOOL_SHAPE = 5
        const val TOOL_TAPE = 6
        const val TOOL_TEXT = 7
        const val TOOL_LASER = 8
        const val FINGER_PRESSURE = 0.6f
        const val SNAP_MS = 650L
        const val HOLD_SLOP = 6f
        const val ERASER_PX = 14f
    }
}
