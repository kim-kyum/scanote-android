package app.scanote

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.RectF

/**
 * 가만히 있는 획들을 화면 크기의 그림 한 장으로 묶어 둔다: 획이 수백 개인 쪽에서도 쓰는 동안에는 새 획만 그린다.
 * 쪽을 밀거나 확대하는 동안, 지우는 동안에는 묶지 않는다(같은 모습이 두 번 이어질 때만 만든다).
 */
class InkLayer {
    private var bmp: Bitmap? = null
    private val at = FloatArray(9); private val now = FloatArray(9)
    private var held = ArrayList<Stroke>()          // 그림에 든 획들(차례대로)
    private var seen: List<Stroke> = emptyList(); private val seenAt = FloatArray(9)
    private var stamp = 0; private var seenStamp = 0

    private fun starts(a: List<Stroke>, b: List<Stroke>): Boolean { if (a.size > b.size) return false; for (i in a.indices) if (a[i] !== b[i]) return false; return true }

    fun clear() { bmp = null; held = ArrayList(); seen = emptyList() }

    /** [l]을 그릴 그림과 아직 안 든 획의 첫 번호. 묶을 것이 못 되면 null(하나씩 그린다). [look]: 모양을 바꾸는 다른 것(테이프 열림 등)의 표 */
    fun take(l: List<Stroke>, m: Matrix, w: Int, h: Int, page: RectF, look: Int): Pair<Bitmap, Int>? {
        if (l.size < LEAST || w <= 0 || h <= 0) { if (bmp != null) clear(); return null }
        m.getValues(now)
        val b = bmp
        if (b != null && b.width == w && b.height == h && stamp == look && at.contentEquals(now) && held.isNotEmpty() && starts(held, l)) {
            if (l.size - held.size > EXTRA) { paint(b, l.subList(held.size, l.size), m, page); held = ArrayList(l) }
            return b to held.size
        }
        val again = seenStamp == look && seenAt.contentEquals(now) && seen.size == l.size && starts(seen, l)
        if (!again) { seen = ArrayList(l); now.copyInto(seenAt); seenStamp = look; return null }
        val n = try { if (b != null && b.width == w && b.height == h) b.also { it.eraseColor(0) } else Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888) } catch (e: OutOfMemoryError) { clear(); return null }
        paint(n, l, m, page)
        bmp = n; held = ArrayList(l); now.copyInto(at); stamp = look
        return n to l.size
    }

    private fun paint(b: Bitmap, l: List<Stroke>, m: Matrix, page: RectF) {
        val c = Canvas(b); c.concat(m); c.clipRect(page)
        for (s in l) Ink.draw(c, s)
    }

    companion object { const val LEAST = 40; const val EXTRA = 24 }
}
