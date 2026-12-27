package app.scanote

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.view.View
import android.view.ViewGroup
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/**
 * 화면 바탕의 그물: 물결치는 얇은 천을 바로 위에서 본 것처럼 선과 점을 잇는다(솟은 곳이 조금 굵고 진하다).
 * 1051부터 화면 전체에 고르게 깔린다(전에는 비스듬히 내려다봐서 위는 비고 아래만 빽빽하고 진했다).
 * 글자가 있는 자리([quiet]에 넣은 것들의 위아래 띠)에서는 옅어진다. 움직이지 않으므로 한 번 그려 두고 겹친다.
 */
class NetView(ctx: Context, private val seed: Int) : View(ctx) {
    /** 글자가 있어 그물을 옅게 할 띠(이 화면 좌표, 위·아래) */
    var quiet: () -> List<Pair<Float, Float>> = { emptyList() }

    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val dot = Paint(Paint.ANTI_ALIAS_FLAG)
    private var px = FloatArray(0); private var py = FloatArray(0); private var pz = FloatArray(0)
    private var ea = IntArray(0); private var eb = IntArray(0)

    init {
        setLayerType(LAYER_TYPE_HARDWARE, null)
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    override fun onSizeChanged(w: Int, h: Int, ow: Int, oh: Int) {
        if (w <= 0 || h <= 0) return
        val den = resources.displayMetrics.density
        val wd = w / den; val hd = h / den
        // 한 칸 50dp 안팎의 고른 격자를 흔들고, 물결의 기울기만큼 밀어 입체로 보이게 한다. 화면 밖까지 한 칸 넘치게
        val nx = (wd / 50f).toInt().coerceIn(6, 34) + 2; val ny = (hd / 50f).toInt().coerceIn(6, 34) + 2
        val n = (nx + 1) * (ny + 1)
        val rnd = java.util.Random(seed.toLong())
        fun jit() = (rnd.nextFloat() - 0.5f) * 0.62f
        px = FloatArray(n); py = FloatArray(n); pz = FloatArray(n)
        val cx = wd / (nx - 2); val cy = hd / (ny - 2)
        // 물결 셋의 합: 마루가 비스듬히 여러 번 지나가 위아래·좌우 어디나 진하기가 비슷하다
        val wave = arrayOf(floatArrayOf(.0135f, .0105f, seed * 1.3f, 1f), floatArrayOf(-.0092f, .0158f, seed * .7f, .8f),
            floatArrayOf(.0215f, -.0068f, seed * 2.1f, .55f))
        for (i in 0..nx) for (j in 0..ny) {
            val x = (i - 1 + jit()) * cx; val y = (j - 1 + jit()) * cy
            var z = 0f; var gx = 0f; var gy = 0f
            for ((a, b, f, w0) in wave) {
                val t = a * x + b * y + f
                z += w0 * sin(t); gx += w0 * cos(t) * a; gy += w0 * cos(t) * b
            }
            val a = i * (ny + 1) + j
            px[a] = (x + gx * 620f) * den; py[a] = (y + gy * 620f) * den; pz[a] = z
        }
        val lo = pz.min(); val hi = pz.max()
        for (a in pz.indices) pz[a] = (pz[a] - lo) / (hi - lo + 1e-6f)      // 1 = 솟은 곳
        val s = ArrayList<Int>(); val t = ArrayList<Int>()
        fun edge(a: Int, b: Int) { s += a; t += b }
        for (i in 0..nx) for (j in 0..ny) {
            val a = i * (ny + 1) + j
            if (i < nx) edge(a, a + ny + 1)
            if (j < ny) edge(a, a + 1)
            if (i < nx && j < ny) {          // 네모마다 짧은 쪽 대각선 → 삼각형 그물
                val b = a + ny + 2; val c = a + ny + 1; val d = a + 1
                if (hypot(px[a] - px[b], py[a] - py[b]) < hypot(px[c] - px[d], py[c] - py[d])) edge(a, b) else edge(c, d)
            }
        }
        ea = s.toIntArray(); eb = t.toIntArray()
    }

    override fun onDraw(c: Canvas) {
        val den = resources.displayMetrics.density
        val bands = quiet()
        fun fade(y: Float): Float {
            var v = 1f
            for ((a, b) in bands) {
                val d = maxOf(a - y, y - b, 0f) / (35f * den)
                v = minOf(v, 0.08f + 0.92f * minOf(1f, d))
            }
            return v
        }
        val max = if (Ui.NIGHT) 0.22f else 0.15f
        line.color = Ui.ON; dot.color = Ui.ON
        for (k in ea.indices) {
            val a = ea[k]; val b = eb[k]; val m = (pz[a] + pz[b]) / 2
            val al = (0.05f + (max - 0.05f) * m) * fade((py[a] + py[b]) / 2)
            if (al < 0.012f) continue
            line.alpha = (al * 255).toInt(); line.strokeWidth = (0.45f + 0.3f * m) * den
            c.drawLine(px[a], py[a], px[b], py[b], line)
        }
        for (a in px.indices) {
            val al = (0.08f + (max * 1.5f - 0.08f) * pz[a]) * fade(py[a])
            if (al < 0.02f) continue
            val r = (0.9f + 1.0f * pz[a]) * den
            if (Ui.NIGHT && a % 3 == 0) {     // 어두울 때는 점 몇 개가 은은하게 번진다
                dot.alpha = (al * 26).toInt(); c.drawCircle(px[a], py[a], r * 4.5f, dot)
                dot.alpha = (al * 46).toInt(); c.drawCircle(px[a], py[a], r * 2.6f, dot)
            }
            dot.alpha = (al * 255).toInt(); c.drawCircle(px[a], py[a], r, dot)
        }
    }

    companion object {
        /** [v]가 [root] 안에서 차지하는 위아래 자리 */
        fun band(root: ViewGroup, v: View, pad: Float = 0f): Pair<Float, Float> {
            val r = android.graphics.Rect(0, 0, v.width, v.height)
            root.offsetDescendantRectToMyCoords(v, r)
            return (r.top - pad) to (r.bottom + pad)
        }
    }
}
