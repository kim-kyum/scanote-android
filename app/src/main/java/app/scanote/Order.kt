package app.scanote

import android.graphics.Canvas
import android.graphics.RectF
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Collections
import java.util.IdentityHashMap
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * 순서가 있는 요소(1066, 사용자: "열심히 필기했는데 순서가 나타나야 해서 오히려 지워지는 경우", "요소 개별 재생의 형태로 재설계").
 * 한 자리에 차례로 나타나는 모습들이다. 마지막 모습이 쪽에 보이는 필기이고(strokes 안의 같은 획), 앞 모습들은 여기에만 있다.
 * 요소마다 따로 재생할 수 있어서, 뒤에 쓴 것을 보려고 앞의 것을 다 돌리지 않아도 된다.
 */
class Track(val id: Long, val looks: List<List<Stroke>>, val fx: Int = Tracks.FX_WRITE) {
    val last get() = looks.last()
    val box: RectF by lazy { Tracks.box(looks.flatten()) }
    fun with(looks: List<List<Stroke>> = this.looks, fx: Int = this.fx) = Track(id, looks, fx)
}

/** 한 쪽의 필기: 지금 보이는 획과 순서가 있는 요소들 */
class Inked(val strokes: List<Stroke>, val tracks: List<Track> = emptyList()) {
    val blank get() = strokes.isEmpty() && tracks.isEmpty()
}

/**
 * 순서를 적는 중. before는 적기 시작했을 때의 필기라서, 끝낼 때 그 사이에 지운 것과 쓴 것만 비교하면 한 모습이 된다.
 * edit이 0 이상이면 id번 요소의 그 모습을 고치는 중이다. recent는 이번에 만든 요소들.
 */
class Ordering(val before: List<Stroke>, val edit: Int = -1, val id: Long = 0, val recent: Set<Long> = emptySet())

object Tracks {
    const val FX_WRITE = 0      // 쓴 차례대로 써진다
    const val FX_FADE = 1       // 서서히 나타난다
    const val FX_NONE = 2       // 바로 바뀐다

    fun same(l: Collection<Stroke>): MutableSet<Stroke> =
        Collections.newSetFromMap(IdentityHashMap<Stroke, Boolean>(l.size * 2)).apply { addAll(l) }

    fun box(l: List<Stroke>) = RectF().apply { for ((i, s) in l.withIndex()) if (i == 0) set(s.bounds) else union(s.bounds) }

    fun load(f: File): Inked {
        try {
            if (f.exists()) {
                val o = JSONObject(f.readText())
                fun read(k: String) = o.optJSONArray(k)?.let { a -> List(a.length()) { Stroke.fromJson(a.getJSONObject(it)) } } ?: emptyList()
                val now = read("strokes")
                val tr = o.optJSONArray("tracks") ?: return Inked(now)
                val all = now + read("past")
                val l = ArrayList<Track>()
                for (k in 0 until tr.length()) {
                    val q = tr.getJSONObject(k); val a = q.getJSONArray("l")
                    val no = List(a.length()) { i -> a.getJSONArray(i).let { r -> List(r.length()) { r.getInt(it) } } }
                    val end = no.last().filter { it < now.size }          // 마지막 모습은 언제나 쪽에 보이는 것
                    if (no.size < 2 || end.isEmpty() && no.last().isNotEmpty()) continue
                    l += Track(q.optLong("i"), no.mapIndexed { i, r -> (if (i == no.size - 1) end else r).map { all[it] } }, q.optInt("fx"))
                }
                return Inked(now, l)
            }
        } catch (e: Exception) {
            android.util.Log.e(Pipeline.TAG, "ink unreadable: $f", e)
        }
        return Inked(emptyList())
    }

    /** strokes = 지금 보이는 필기(내보내기·미리보기는 이것만 본다), past = 앞 모습에만 있는 획, tracks = 요소마다 모습별 획 번호 */
    fun save(f: File, p: Inked) {
        val o = JSONObject().put("version", 1)
        val many = p.tracks.isNotEmpty()
        fun put(l: List<Stroke>) = JSONArray().apply { l.forEach { put(it.toJson(many)) } }
        o.put("strokes", put(p.strokes))
        if (many) {
            val no = IdentityHashMap<Stroke, Int>()
            for ((i, s) in p.strokes.withIndex()) no[s] = i
            val past = ArrayList<Stroke>()
            val arr = JSONArray()
            for (t in p.tracks) {
                val a = JSONArray()
                for (l in t.looks) a.put(JSONArray().apply { for (s in l) put(no.getOrPut(s) { past += s; p.strokes.size + past.size - 1 }) })
                arr.put(JSONObject().put("i", t.id).put("fx", t.fx).put("l", a))
            }
            o.put("past", put(past)).put("tracks", arr)
        }
        val tmp = File(f.parentFile, f.name + ".tmp")
        tmp.writeText(o.toString())
        tmp.renameTo(f)
    }

    /** 모든 획을 바꾼다(null이면 뺀다). 앞 모습에도 같이 하고, 같은 획은 바꾼 뒤에도 같은 획이다 */
    fun map(p: Inked, f: (Stroke) -> Stroke?): Inked {
        val memo = IdentityHashMap<Stroke, Stroke?>()
        fun m(l: List<Stroke>) = l.mapNotNull { s -> if (memo.containsKey(s)) memo[s] else f(s).also { memo[s] = it } }
        return Inked(m(p.strokes), tidy(p.tracks.map { it.with(looks = it.looks.map(::m)) }))
    }

    /** 바뀌는 것이 없어진 요소는 뺀다 */
    fun tidy(l: List<Track>) = l.filter { t -> t.looks.size > 1 && t.looks.any { it.isNotEmpty() } }

    private fun List<Stroke>.trade(gone: Set<Stroke>, heirs: Map<Long, List<Stroke>>): List<Stroke> {
        if (none { it in gone }) return this
        val put = HashSet<Long>()
        return flatMap { s -> if (s !in gone) listOf(s) else if (put.add(s.id)) heirs[s.id] ?: emptyList() else emptyList() }
    }

    /**
     * 순서를 적지 않을 때 before가 after로 바뀌었다 → 요소들도 따라간다.
     * 옮기거나 돌리거나 키우면 앞 모습들도 같이 움직이고, 보이는 모습을 다 지우면 그 요소가 없어진다.
     */
    fun sync(tracks: List<Track>, before: List<Stroke>, after: List<Stroke>): List<Track> {
        if (tracks.isEmpty()) return tracks
        val now = same(after); val old = same(before)
        val gone = same(before.filter { it !in now })
        if (gone.isEmpty()) return tracks
        val heirs = after.filter { it !in old }.groupBy { it.id }
        return tidy(tracks.mapNotNull { t ->
            if (t.last.none { it in gone }) return@mapNotNull t
            val end = t.last.trade(gone, heirs)
            if (end.isEmpty()) return@mapNotNull null
            val go = if (t.last.all { it in gone }) fit(t.last, heirs) else null
            t.with(looks = t.looks.mapIndexed { i, l -> if (i == t.looks.size - 1) end else {
                val m = l.trade(gone, heirs)
                if (go == null) m else { val fresh = same(m); m.map { s -> if (s in fresh && l.any { it === s }) go(s) else s } }
            } })
        })
    }

    /** 통째로 옮기고 돌리고 키운 것인가 → 같은 움직임. 색만 바꿨거나 저마다 달리 움직였으면 null */
    private fun fit(from: List<Stroke>, heirs: Map<Long, List<Stroke>>): ((Stroke) -> Stroke)? {
        val pair = from.map { s -> s to (heirs[s.id]?.singleOrNull()?.takeIf { it.pts.size == s.pts.size } ?: return null) }
        var n = 0; var ax = 0.0; var ay = 0.0; var bx = 0.0; var by = 0.0
        for ((p, q) in pair) for (i in 0 until p.n) { ax += p.pts[3 * i]; ay += p.pts[3 * i + 1]; bx += q.pts[3 * i]; by += q.pts[3 * i + 1]; n++ }
        if (n == 0) return null
        ax /= n; ay /= n; bx /= n; by /= n
        var re = 0.0; var im = 0.0; var d = 0.0
        for ((p, q) in pair) for (i in 0 until p.n) {
            val x = p.pts[3 * i] - ax; val y = p.pts[3 * i + 1] - ay; val u = q.pts[3 * i] - bx; val v = q.pts[3 * i + 1] - by
            re += x * u + y * v; im += x * v - y * u; d += x * x + y * y
        }
        val a = if (d < 1e-6) 1.0 else re / d; val b = if (d < 1e-6) 0.0 else im / d
        if (abs(a - 1) < 1e-4 && abs(b) < 1e-4 && hypot(bx - ax, by - ay) < 1e-3) return null
        var off = 0.0
        for ((p, q) in pair) for (i in 0 until p.n) {
            val x = p.pts[3 * i] - ax; val y = p.pts[3 * i + 1] - ay
            off = max(off, hypot(bx + a * x - b * y - q.pts[3 * i], by + b * x + a * y - q.pts[3 * i + 1]))
        }
        if (off > 2 + 0.02 * kotlin.math.sqrt(d / n)) return null
        val k = hypot(a, b).toFloat()
        return { s ->
            val q = s.pts.copyOf()
            for (i in 0 until s.n) {
                val x = s.pts[3 * i] - ax; val y = s.pts[3 * i + 1] - ay
                q[3 * i] = (bx + a * x - b * y).toFloat(); q[3 * i + 1] = (by + b * x + a * y).toFloat()
            }
            s.with(width = s.width * k, pts = q)
        }
    }

    /** 두 상자 사이의 거리. 겹치면 0 */
    private fun apart(a: RectF, b: RectF) = hypot(max(0f, max(a.left - b.right, b.left - a.right)), max(0f, max(a.top - b.bottom, b.top - a.bottom)))

    /**
     * 순서를 적는 동안 before가 now로 바뀌었다 → 한 모습이 늘어난다.
     * 지운 것이 있던 요소는 다음 모습이 생기고, 아니면 새 요소가 된다. 쓰기만 했으면 가까이 있는 방금 요소에 이어지고, 떨어져 있으면 새 요소다.
     */
    fun step(o: Ordering, tracks: List<Track>, now: List<Stroke>, near: Float): List<Track> {
        val inNow = same(now); val old = same(o.before)
        val gone = same(o.before.filter { it !in inNow }); val come = now.filter { it !in old }
        if (gone.isEmpty() && come.isEmpty()) return tracks
        val goneIds = gone.mapTo(HashSet()) { it.id }
        val heirs = come.filter { it.id in goneIds }.groupBy { it.id }
        val fresh = come.filter { it.id !in goneIds }
        val mine = tracks.flatMapTo(same(emptyList())) { it.last }
        val extra = o.before.filter { it in gone && it !in mine }
        val out = tracks.toMutableList()
        val hit = tracks.indices.filter { k -> tracks[k].last.any { it in gone } }
        if (hit.isEmpty() && extra.isNotEmpty()) return out.apply { add(Track(Stroke.newId(), listOf(extra, now.filter { s -> come.any { it === s } }))) }
        val to = hit.ifEmpty { tracks.indices.filter { k -> tracks[k].id in o.recent && fresh.any { apart(it.bounds, tracks[k].box) < near } } }
        if (to.isEmpty()) return out.apply { add(Track(Stroke.newId(), listOf(emptyList(), fresh))) }
        fun own(s: Stroke) = to.minByOrNull { apart(s.bounds, tracks[it].box) }!!
        val more = extra.groupBy { own(it) }; val add = fresh.groupBy { own(it) }
        for (k in to) {
            val e = more[k] ?: emptyList()
            out[k] = tracks[k].let { t -> t.with(looks = t.looks.map { it + e } + listOf((t.last + e).trade(gone, heirs) + (add[k] ?: emptyList()))) }
        }
        return out
    }

    /** 적던 것을 마친 모습. 저장할 때도 이것을 쓴다(적는 도중에 앱이 꺼져도 잃지 않게) */
    fun finish(o: Ordering, p: Inked, near: Float): Inked {
        if (o.edit < 0) return Inked(p.strokes, tidy(step(o, p.tracks, p.strokes, near)))
        val t = p.tracks.firstOrNull { it.id == o.id } ?: return p
        val inNow = same(p.strokes); val old = same(o.before)
        val look = t.looks[o.edit]; val mine = same(look)
        val gone = same(look.filter { it !in inNow })
        val ids = gone.mapTo(HashSet()) { it.id }
        val away = o.before.filter { it !in inNow && it !in mine }.mapTo(HashSet()) { it.id }
        val come = p.strokes.filter { it !in old && it.id !in away }
        val next = look.trade(gone, come.filter { it.id in ids }.groupBy { it.id }) + come.filter { it.id !in ids }
        val looks = t.looks.toMutableList().also { it[o.edit] = next }
        val keep = same(next)
        val rest = p.strokes.filter { it !in keep }
        val l = sync(p.tracks.filter { it !== t }, o.before, p.strokes)
        val at = p.tracks.indexOf(t)
        return Inked(rest + looks.last(), tidy(l.toMutableList().apply { add(min(at, size), t.with(looks = looks)) }))
    }

    /** 요소의 마지막 모습이 바뀌었을 때 쪽의 필기 */
    fun swapped(strokes: List<Stroke>, from: List<Stroke>, to: List<Stroke>): List<Stroke> {
        val a = same(from); val b = same(to); val here = same(strokes)
        return strokes.filter { it !in a || it in b } + to.filter { it !in here }
    }

    /** 처음부터 차례로 넘겼을 때의 쪽들: 처음 모습, 그다음 한 번 누를 때마다 한 장 */
    fun frames(p: Inked): List<List<Stroke>> {
        val out = ArrayList<List<Stroke>>()
        val at = IntArray(p.tracks.size)
        fun shot() = p.tracks.foldIndexed(p.strokes) { k, l, t -> swapped(l, t.last, t.looks[at[k]]) }
        out += shot()
        for ((k, t) in p.tracks.withIndex()) for (i in 1 until t.looks.size) { at[k] = i; out += shot() }
        return out
    }
}

/** 한 모습에서 다음 모습으로 넘어가는 움직임: 지운 것은 흐려지고, 옮긴 것은 미끄러져 가고, 새로 쓴 것은 쓴 차례대로 써진다 */
class SceneShow(a: List<Stroke>, b: List<Stroke>, private val fx: Int, pageW: Float) {
    private class Step(val s: Stroke, val from: Stroke?, val t0: Float, val t1: Float)

    private val out: List<Stroke>
    private val steps = ArrayList<Step>()
    /** 걸리는 시간(ms). 0이면 바로 바꾼다 */
    val length: Float

    init {
        val inA = Tracks.same(a); val inB = Tracks.same(b)
        val gone = a.filter { it !in inB }
        val come = b.filter { it !in inA }
        val goneBy = gone.groupBy { it.id }; val comeBy = come.groupBy { it.id }
        fun partner(s: Stroke) = goneBy[s.id]?.singleOrNull()?.takeIf { comeBy[s.id]!!.size == 1 && it.pts.size == s.pts.size && it.tool == s.tool }
        val pairs = IdentityHashMap<Stroke, Stroke>()
        for (s in come) partner(s)?.let { pairs[s] = it }
        out = gone.filter { g -> pairs.values.none { it === g } }
        val fresh = come.filter { it.id !in goneBy }
        val wait = if (pairs.isNotEmpty()) MORPH else if (out.isNotEmpty()) FADE * 0.7f else 0f
        // 쓰는 데 걸리는 시간: 길수록 오래, 그래도 한 번에 2.6초를 넘지 않게
        val cost = fresh.map { lengthOf(it) / max(1f, pageW) * 620f + 45f }
        val sum = cost.sum()
        val k = if (sum > 2600f) 2600f / sum else 1f
        var t = wait
        val at = IdentityHashMap<Stroke, Pair<Float, Float>>()
        for ((i, s) in fresh.withIndex()) {
            if (fx == Tracks.FX_WRITE) { at[s] = t to t + cost[i] * k; t += cost[i] * k } else at[s] = wait to wait + FADE
        }
        for (s in b) {
            val p = at[s]
            val q = pairs[s]
            steps += if (p != null) Step(s, null, p.first, p.second) else if (q != null) Step(s, q, 0f, MORPH) else Step(s, null, -1f, -1f)
        }
        length = if (fx == Tracks.FX_NONE || gone.isEmpty() && come.isEmpty()) 0f
            else max(if (out.isNotEmpty()) FADE else 0f, max(if (pairs.isNotEmpty()) MORPH else 0f, steps.maxOfOrNull { it.t1 } ?: 0f))
    }

    fun draw(c: Canvas, t: Float) {
        for (s in out) faint(c, s, 1f - t / FADE)
        for (q in steps) {
            val u = if (q.t1 <= q.t0) 1f else ((t - q.t0) / (q.t1 - q.t0)).coerceIn(0f, 1f)
            when {
                u >= 1f -> Ink.draw(c, q.s)
                q.from != null -> Ink.draw(c, between(q.from, q.s, u * u * (3 - 2 * u)))
                u <= 0f -> {}
                fx == Tracks.FX_WRITE && !q.s.isThing && q.s.tool != Stroke.TOOL_SHAPE -> Ink.draw(c, part(q.s, u))
                else -> faint(c, q.s, u)
            }
        }
    }

    companion object {
        private const val FADE = 320f
        private const val MORPH = 520f

        fun lengthOf(s: Stroke): Float {
            var l = 0f
            for (i in 1 until s.n) l += hypot(s.pts[3 * i] - s.pts[3 * i - 3], s.pts[3 * i + 1] - s.pts[3 * i - 2])
            return l
        }

        /** 흐리게(0~1) */
        fun faint(c: Canvas, s: Stroke, a: Float) {
            if (a <= 0f) return
            val b = RectF(s.bounds).apply { inset(-2f - s.width, -2f - s.width) }
            val k = if (android.os.Build.VERSION.SDK_INT >= 21) c.saveLayerAlpha(b, (255 * min(1f, a)).toInt()) else c.save()
            Ink.draw(c, s)
            c.restoreToCount(k)
        }

        /** 앞에서부터 길이로 u만큼 쓴 모습 */
        fun part(s: Stroke, u: Float): Stroke {
            if (s.n < 2) return s
            var left = lengthOf(s) * u
            for (i in 1 until s.n) {
                val d = hypot(s.pts[3 * i] - s.pts[3 * i - 3], s.pts[3 * i + 1] - s.pts[3 * i - 2])
                if (d >= left && d > 0f) {
                    val q = s.pts.copyOf(3 * i + 3)
                    for (k in 0 until 3) q[3 * i + k] = q[3 * i - 3 + k] + (q[3 * i + k] - q[3 * i - 3 + k]) * (left / d)
                    return s.with(pts = q)
                }
                left -= d
            }
            return s
        }

        fun between(a: Stroke, b: Stroke, u: Float): Stroke {
            val q = FloatArray(b.pts.size) { a.pts[it] + (b.pts[it] - a.pts[it]) * u }
            var c = 0
            for (k in listOf(24, 16, 8, 0)) {
                val x = a.color ushr k and 255; val y = b.color ushr k and 255
                c = c or ((x + (y - x) * u).toInt().coerceIn(0, 255) shl k)
            }
            return b.with(color = c, width = a.width + (b.width - a.width) * u, pts = q, alpha = a.alpha + (b.alpha - a.alpha) * u)
        }
    }
}

/** 문질러서 지우기: 펜으로 쓴 것 위를 좁게 여러 번 왔다 갔다 했나 */
object Rub {
    private class Zig(val passes: Int, val hull: FloatArray)

    /**
     * 왔다 갔다 한 획인가. unit = 1dp에 드는 쪽 좌표.
     * 글씨(ㄹ·를), 용수철, 파동(사인 곡선)은 아니어야 한다 → 같은 방향으로 다섯 번 넘게, 사이가 촘촘하게.
     */
    private fun zig(pts: FloatArray, n: Int, unit: Float): Zig? {
        if (n < 10) return null
        var c2 = 0f; var s2 = 0f; var len = 0f
        for (i in 1 until n) {
            val dx = pts[3 * i] - pts[3 * i - 3]; val dy = pts[3 * i + 1] - pts[3 * i - 2]
            val l = hypot(dx, dy)
            if (l <= 0f) continue
            c2 += (dx * dx - dy * dy) / l; s2 += 2 * dx * dy / l; len += l
        }
        if (len < 45 * unit) return null
        val th = kotlin.math.atan2(s2, c2) / 2        // 문지르는 방향
        val ux = kotlin.math.cos(th); val uy = kotlin.math.sin(th)
        var go = 0f
        var a0 = Float.MAX_VALUE; var a1 = -Float.MAX_VALUE; var b0 = Float.MAX_VALUE; var b1 = -Float.MAX_VALUE
        val u = FloatArray(n)
        for (i in 0 until n) {
            val x = pts[3 * i]; val y = pts[3 * i + 1]
            u[i] = x * ux + y * uy
            val v = -x * uy + y * ux
            if (i > 0) go += abs(u[i] - u[i - 1])
            a0 = min(a0, u[i]); a1 = max(a1, u[i]); b0 = min(b0, v); b1 = max(b1, v)
        }
        if (len > 1.4f * go) return null              // 둥글게 돌린 것(소용돌이, 동그라미)
        val h = max(3 * unit, 0.12f * (a1 - a0))
        val run = ArrayList<Float>()
        var top = u[0]; var from = u[0]; var dir = 0
        for (i in 1 until n) {
            val d = u[i] - top
            if (dir == 0) { if (abs(u[i] - from) > h) { dir = if (u[i] > from) 1 else -1; top = u[i] } }
            else if (d * dir > 0) top = u[i]
            else if (abs(d) > h) { run += abs(top - from); from = top; top = u[i]; dir = -dir }
        }
        run += abs(top - from)
        if (run.size < 5) return null
        val mid = run.sorted()[run.size / 2]
        if (mid < 7 * unit) return null
        val k = run.count { it >= 0.5f * mid }
        if (k < 5 || (b1 - b0) * mid / run.sum() > 0.42f * mid) return null      // 촘촘함: 양 끝의 짧은 토막은 그만큼만 센다(사인 곡선은 양 끝이 반 토막)
        return Zig(k, hull(pts, n))
    }

    /** 이 획(pts의 앞 n점)으로 문질러 지울 획의 번호들. 문지른 것이 아니면 비어 있다 */
    fun find(pts: FloatArray, n: Int, strokes: List<Stroke>, unit: Float): Set<Int> {
        if (strokes.isEmpty()) return emptySet()
        val z = zig(pts, n, unit) ?: return emptySet()
        val b = RectF(z.hull[0], z.hull[1], z.hull[0], z.hull[1])
        for (i in 0 until z.hull.size / 2) b.union(z.hull[2 * i], z.hull[2 * i + 1])
        val out = LinkedHashSet<Int>()
        for ((i, s) in strokes.withIndex()) if (!s.isThing && RectF.intersects(b, s.bounds) && Ink.insideShare(s, z.hull) >= 0.6f) out += i
        // 빗금을 겹쳐 칠하는 중: 아래에 있는 것도 다 빗금이면 지우는 것이 아니다
        if (out.all { zig(strokes[it].pts, strokes[it].n, unit) != null }) return emptySet()
        return out
    }

    /** 볼록한 둘레 [x, y, …] */
    private fun hull(pts: FloatArray, n: Int): FloatArray {
        val p = (0 until n).map { pts[3 * it] to pts[3 * it + 1] }.sortedWith(compareBy({ it.first }, { it.second }))
        fun turn(o: Pair<Float, Float>, a: Pair<Float, Float>, b: Pair<Float, Float>) =
            (a.first - o.first) * (b.second - o.second) - (a.second - o.second) * (b.first - o.first)
        fun half(l: List<Pair<Float, Float>>): List<Pair<Float, Float>> {
            val h = ArrayList<Pair<Float, Float>>()
            for (q in l) { while (h.size >= 2 && turn(h[h.size - 2], h[h.size - 1], q) <= 0) h.removeAt(h.size - 1); h += q }
            return h.dropLast(1)
        }
        return (half(p) + half(p.reversed())).flatMap { listOf(it.first, it.second) }.toFloatArray()
    }
}
