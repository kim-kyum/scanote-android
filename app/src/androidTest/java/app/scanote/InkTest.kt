package app.scanote

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** 문질러서 지우기와 필기 장면(1066). 좌표는 1dp = 3칸으로 본다 */
@RunWith(AndroidJUnit4::class)
class InkTest {
    private val unit = 3f
    private fun st(vararg p: Pair<Float, Float>) = Stroke(Stroke.TOOL_BALL, 0xFF000000.toInt(), 4f, p.flatMap { listOf(it.first, it.second, 0.5f) }.toFloatArray())
    private fun curve(n: Int, f: (Float) -> Pair<Float, Float>) = st(*Array(n) { f(it / (n - 1f)) })

    /** 꺾은선을 잘게 나눠 손으로 그은 것처럼(조금씩 떨림) */
    private fun zig(vararg p: Pair<Float, Float>): Stroke {
        val r = java.util.Random(7); val out = ArrayList<Pair<Float, Float>>()
        for (i in 1 until p.size) for (k in 0 until 12) {
            val t = k / 12f
            out += (p[i - 1].first + (p[i].first - p[i - 1].first) * t + r.nextGaussian().toFloat()) to (p[i - 1].second + (p[i].second - p[i - 1].second) * t + r.nextGaussian().toFloat())
        }
        out += p.last()
        return st(*out.toTypedArray())
    }

    private fun find(s: Stroke, l: List<Stroke>) = Rub.find(s.pts, s.n, l, unit)

    // 글자 세 개 크기의 획들: (100..400, 100..180)
    private val word = listOf(st(110f to 110f, 160f to 110f, 160f to 170f), st(210f to 120f, 250f to 120f, 210f to 170f, 255f to 168f), st(320f to 110f, 320f to 175f), st(350f to 140f, 380f to 140f))
    private val far = st(110f to 400f, 300f to 420f)

    @Test fun rubErases() {
        val side = zig(95f to 105f, 395f to 110f, 98f to 125f, 400f to 130f, 96f to 145f, 402f to 155f, 100f to 180f, 395f to 182f)
        assertEquals("옆으로 문지르기", setOf(0, 1, 2, 3), find(side, word + far))
        val p = ArrayList<Pair<Float, Float>>()
        for (k in 0..22) p += (95f + k * 14f) to (if (k % 2 == 0) 95f else 188f)
        assertEquals("위아래로 문지르며 옆으로", setOf(0, 1, 2, 3), find(zig(*p.toTypedArray()), word + far))
        val one = zig(312f to 105f, 332f to 118f, 308f to 124f, 334f to 138f, 309f to 146f, 333f to 160f, 308f to 166f, 334f to 180f)
        assertEquals("한 획만 좁게", setOf(2), find(one, word + far))
    }

    @Test fun writingStays() {
        val axis = st(90f to 140f, 420f to 140f)
        val wave = curve(160) { t -> 100f + 300f * t to 140f + 40f * sin(t * 8 * PI.toFloat()) }
        assertTrue("사인 곡선 밑의 축", find(wave, listOf(axis)).isEmpty())
        assertTrue("ㄹ", find(zig(100f to 100f, 160f to 100f, 160f to 130f, 102f to 130f, 102f to 165f, 165f to 165f), word).isEmpty())
        val spiral = curve(200) { t -> 250f + 90f * t * cos(t * 30f) to 140f + 90f * t * sin(t * 30f) }
        assertTrue("소용돌이", find(spiral, word).isEmpty())
        val box = st(90f to 90f, 410f to 90f, 410f to 190f, 90f to 190f, 90f to 90f)
        val hatch = ArrayList<Pair<Float, Float>>()
        for (k in 0..24) hatch += (100f + k * 12.5f) to (if (k % 2 == 0) 96f else 184f)
        val h1 = zig(*hatch.toTypedArray())
        assertTrue("상자 안 빗금: 상자가 남는다", find(h1, listOf(box)).isEmpty())
        val h2 = zig(100f to 98f, 400f to 104f, 102f to 116f, 400f to 124f, 100f to 138f, 402f to 146f, 100f to 160f, 400f to 170f, 100f to 182f)
        assertTrue("겹친 빗금", find(h2, listOf(box, h1)).isEmpty())
        assertTrue("취소선", find(st(95f to 140f, 400f to 142f), word).isEmpty())
        assertTrue("두 번 그은 밑줄", find(zig(95f to 190f, 400f to 190f, 95f to 196f), word).isEmpty())
        assertTrue("빈 곳의 용수철", find(h1, listOf(far)).isEmpty())
    }

    private fun ids(l: List<Stroke>) = l.map { it.id }

    @Test fun orderKeepsErased() {
        val f = File(InstrumentationRegistry.getInstrumentation().targetContext.cacheDir, "order_test.json")
        val (a, b, c, d) = word
        // a를 지우고 c를 씀 → 한 요소 두 모습, b는 그대로
        val o = Ordering(listOf(a, b))
        val p = Tracks.finish(o, Inked(listOf(b, c)), 40f)
        assertEquals(1, p.tracks.size); assertEquals(listOf(listOf(a), listOf(c)), p.tracks[0].looks)
        Tracks.save(f, p)
        assertEquals("내보내기는 보이는 것만", 2, JSONObject(f.readText()).getJSONArray("strokes").length())
        val l = Tracks.load(f)
        assertEquals(listOf(a.id), ids(l.tracks[0].looks[0])); assertEquals(listOf(c.id), ids(l.tracks[0].last))
        assertSame("마지막 모습은 쪽의 획", l.strokes[1], l.tracks[0].last[0])
        assertEquals(listOf(listOf(a.id, b.id).toSet(), listOf(b.id, c.id).toSet()), Tracks.frames(l).map { ids(it).toSet() })
        // 이어서 c를 지우고 d → 같은 요소의 셋째 모습
        val q = Tracks.finish(Ordering(p.strokes, recent = setOf(p.tracks[0].id)), Inked(listOf(b, d), p.tracks), 40f)
        assertEquals(listOf(listOf(a), listOf(c), listOf(d)), q.tracks.single().looks)
        // 바뀐 것이 없으면 그대로
        assertEquals(q.tracks, Tracks.finish(Ordering(q.strokes), q, 40f).tracks)
        // 다른 것을 지우면 따로 재생되는 새 요소
        assertEquals(2, Tracks.finish(Ordering(q.strokes), Inked(listOf(d), q.tracks), 40f).tracks.size)
        // 첫 모습을 고쳐도 보이는 필기는 그대로
        val e = Tracks.finish(Ordering(listOf(b, a), 0, q.tracks[0].id), Inked(listOf(b, a, c.fresh()), q.tracks), 40f)
        assertEquals(ids(listOf(b, d)), ids(e.strokes)); assertEquals(2, e.tracks[0].looks[0].size); assertEquals(3, e.tracks[0].looks.size)
        // 예전 파일(순서 없음), 깨진 파일
        f.writeText("""{"version":1,"strokes":[{"t":"pen","c":"#112233","w":3,"a":1,"pts":[1,2,0.5,3,4,0.5]}]}""")
        assertEquals(1, Tracks.load(f).strokes.size); assertEquals(1, Ink.load(f).size)
        f.writeText("깨진 파일"); assertTrue(Tracks.load(f).blank)
        f.delete()
    }

    @Test fun looksMoveTogether() {
        val (a, b, c, d) = word
        val t = listOf(Track(1, listOf(listOf(a, b), listOf(b, c))))
        // 통째로 옮기면 앞 모습도 따라온다
        val m = listOf(b, c).map { it.moved(50f, 20f) }
        val s = Tracks.sync(t, listOf(b, c, d), m + d)[0]
        assertEquals(m, s.last); assertSame(m[0], s.looks[0][1])
        assertEquals(a.pts[0] + 50f, s.looks[0][0].pts[0], 0.05f); assertEquals(a.pts[1] + 20f, s.looks[0][0].pts[1], 0.05f)
        // 키우고 돌려도
        val g = listOf(b, c).map { it.scaled(10f, 10f, 2f).turned(0f, 0f, 30f) }
        val w = a.scaled(10f, 10f, 2f).turned(0f, 0f, 30f); val x = Tracks.sync(t, listOf(b, c), g)[0].looks[0][0]
        assertEquals(w.pts[0], x.pts[0], 0.1f); assertEquals(w.pts[w.pts.size - 2], x.pts[w.pts.size - 2], 0.1f); assertEquals(w.width, x.width, 0.01f)
        // 색만 바꾸면 앞 모습은 그 자리에
        assertSame(a, Tracks.sync(t, listOf(b, c), listOf(b.with(color = 1), c.with(color = 1)))[0].looks[0][0])
        // 보이는 것을 다 지우면 요소도 없어진다. 상관없는 것을 지우면 그대로
        assertTrue(Tracks.sync(t, listOf(b, c, d), listOf(d)).isEmpty())
        assertSame(t[0], Tracks.sync(t, listOf(b, c, d), listOf(b, c))[0])
    }

    @Test fun showEndsAtNext() {
        val (a, b, c, d) = word
        val w = SceneShow(listOf(a, b), listOf(a.moved(40f, 0f), c, d), Tracks.FX_WRITE, 1000f)
        assertTrue("길이 ${w.length}", w.length in 500f..3300f)
        assertEquals(0f, SceneShow(listOf(a), listOf(a), Tracks.FX_WRITE, 1000f).length)
        assertEquals(0f, SceneShow(listOf(a), listOf(b), Tracks.FX_NONE, 1000f).length)
        assertEquals(40f, SceneShow.between(a, a.moved(80f, 0f), 0.5f).pts[0] - a.pts[0], 0.01f)
        assertEquals(SceneShow.lengthOf(b) / 2, SceneShow.lengthOf(SceneShow.part(b, 0.5f)), 0.5f)
        val bm = android.graphics.Bitmap.createBitmap(500, 250, android.graphics.Bitmap.Config.ARGB_8888)
        for (t in listOf(0f, 100f, 600f, w.length)) w.draw(android.graphics.Canvas(bm), t)
    }
}
