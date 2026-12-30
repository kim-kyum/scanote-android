package app.scanote

import android.graphics.Path

/** 고른 것의 실제 모양을 따라가는 윤곽선(1061, 사용자: 파란 상자 대신 "실질적인 테두리를 감싸든가") */
object Outline {
    private const val D = 1.41421f

    /** 켜진 칸까지의 거리(가로세로 1, 대각선 √2) */
    private fun far(on: BooleanArray, w: Int, h: Int): FloatArray {
        val d = FloatArray(w * h) { if (on[it]) 0f else 1e6f }
        for (y in 0 until h) for (x in 0 until w) {
            val i = y * w + x
            var v = d[i]
            if (x > 0) v = minOf(v, d[i - 1] + 1f)
            if (y > 0) {
                v = minOf(v, d[i - w] + 1f)
                if (x > 0) v = minOf(v, d[i - w - 1] + D)
                if (x < w - 1) v = minOf(v, d[i - w + 1] + D)
            }
            d[i] = v
        }
        for (y in h - 1 downTo 0) for (x in w - 1 downTo 0) {
            val i = y * w + x
            var v = d[i]
            if (x < w - 1) v = minOf(v, d[i + 1] + 1f)
            if (y < h - 1) {
                v = minOf(v, d[i + w] + 1f)
                if (x < w - 1) v = minOf(v, d[i + w + 1] + D)
                if (x > 0) v = minOf(v, d[i + w - 1] + D)
            }
            d[i] = v
        }
        return d
    }

    /**
     * on(w×h)을 bridge 안의 틈은 메우고 off만큼 띄워 두른 선. 속의 구멍은 메운다. 둘레에 bridge보다 넓은 빈 칸이 있어야 한다.
     * 칸 좌표를 (x / s + dx, y / s + dy)로 옮겨 돌려준다.
     */
    fun trace(on: BooleanArray, w: Int, h: Int, bridge: Float, off: Float, s: Float, dx: Float, dy: Float): Path? {
        val near = far(on, w, h)
        val out = far(BooleanArray(w * h) { near[it] > bridge }, w, h)
        val keep = BooleanArray(w * h) { out[it] > bridge - off }
        // 바깥에서 물을 부어 닿지 않는 곳이 속이다
        val wet = BooleanArray(w * h)
        val stack = IntArray(w * h)
        var n = 0
        fun pour(i: Int) { if (!wet[i] && !keep[i]) { wet[i] = true; stack[n++] = i } }
        for (x in 0 until w) { pour(x); pour((h - 1) * w + x) }
        for (y in 0 until h) { pour(y * w); pour(y * w + w - 1) }
        while (n > 0) {
            val i = stack[--n]; val x = i % w; val y = i / w
            if (x > 0) pour(i - 1); if (x < w - 1) pour(i + 1); if (y > 0) pour(i - w); if (y < h - 1) pour(i + w)
        }
        fun inside(x: Int, y: Int) = x in 0 until w && y in 0 until h && !wet[y * w + x]
        val seen = BooleanArray(w * h)
        val path = Path()
        var any = false
        for (y in 0 until h) for (x in 0 until w) {
            if (!inside(x, y) || inside(x, y - 1) || seen[y * w + x]) continue
            // 속을 오른쪽에 두고 칸의 가장자리를 따라 한 바퀴
            val px = ArrayList<Float>(); val py = ArrayList<Float>()
            var vx = x; var vy = y; var dir = 0
            do {
                if (dir == 0) seen[vy * w + vx] = true
                px += vx.toFloat(); py += vy.toFloat()
                when (dir) { 0 -> vx++; 1 -> vy++; 2 -> vx--; else -> vy-- }
                val nw = inside(vx - 1, vy - 1); val ne = inside(vx, vy - 1); val se = inside(vx, vy); val sw = inside(vx - 1, vy)
                val left = when (dir) { 0 -> ne; 1 -> se; 2 -> sw; else -> nw }
                val right = when (dir) { 0 -> se; 1 -> sw; 2 -> nw; else -> ne }
                dir = if (left) (dir + 3) % 4 else if (right) dir else (dir + 1) % 4
            } while (vx != x || vy != y || dir != 0)
            any = smooth(path, px.toFloatArray(), py.toFloatArray(), s, dx, dy) || any
        }
        return if (any) path else null
    }

    /** 계단을 고르게 펴서 부드러운 닫힌 선으로 */
    private fun smooth(path: Path, x0: FloatArray, y0: FloatArray, s: Float, dx: Float, dy: Float): Boolean {
        val n = x0.size
        if (n < 8) return false
        var x = x0; var y = y0
        val r = minOf(3, n / 8)
        repeat(2) {
            val a = FloatArray(n); val b = FloatArray(n)
            for (i in 0 until n) {
                var sx = 0f; var sy = 0f
                for (k in -r..r) { val j = (i + k + n) % n; sx += x[j]; sy += y[j] }
                a[i] = sx / (2 * r + 1); b[i] = sy / (2 * r + 1)
            }
            x = a; y = b
        }
        val m = maxOf(4, n / 4)
        val ix = IntArray(m) { it * n / m }
        fun gx(i: Int) = x[ix[i % m]] / s + dx
        fun gy(i: Int) = y[ix[i % m]] / s + dy
        path.moveTo((gx(0) + gx(1)) / 2, (gy(0) + gy(1)) / 2)
        for (i in 1..m) path.quadTo(gx(i), gy(i), (gx(i) + gx(i + 1)) / 2, (gy(i) + gy(i + 1)) / 2)
        path.close()
        return true
    }
}
