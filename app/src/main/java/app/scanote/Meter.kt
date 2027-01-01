package app.scanote

import android.content.Context
import org.json.JSONObject
import kotlin.math.exp

/**
 * 변환 진행 막대(1063, 사용자: "각 구간의 작업의 평균적인 양과 시간을 고려해서 게이지가 좀 더 연속적으로 올라가면").
 * 엔진은 단계가 바뀔 때만 알려 주고, 전에는 그 숫자를 그대로 보여서 92%에 닿은 채 전체 시간의 3분의 1을 서 있었다.
 * 여기서는 단계마다 걸린 시간의 평균(이 폰에서 변환할 때마다 익힌다)으로 '지난 시간 / 다 걸릴 시간'을 잰다.
 * 한 단계가 평균보다 길어져도 멈추지 않고 느려지기만 하며, 뒤로 가지 않는다.
 */
class Meter(private val avg: LinkedHashMap<String, Double>, private val now: () -> Double = { System.nanoTime() / 1e9 }) {
    private val took = LinkedHashMap<String, Double>()
    private var stage = "준비"
    private var since = now()
    private val start = since
    private var inner = 0.0            // 이 단계 안에서 엔진이 알려 준 진행(0~1)
    private var shown = 0.0
    private var drawn = since
    var label = "준비"; private set

    /** 엔진의 소식: 전체 진행도와 단계 이름 */
    fun news(frac: Double, name: String) {
        val t = now()
        if (name != stage) {
            took[stage] = (took[stage] ?: 0.0) + t - since
            stage = name; since = t; inner = 0.0; label = name
        }
        SPAN[name]?.let { inner = ((frac - it.first) / (it.second - it.first)).coerceIn(0.0, 1.0) }
    }

    /** 이 쪽이 평균보다 얼마나 오래 걸리고 있나: 끝난 단계로 어림한다. 처음에는 평균을 믿는다 */
    private fun pace(el: Double): Double {
        var b = took.keys.sumOf { avg[it] ?: 0.0 }
        var a = took.entries.sumOf { if (it.key in avg) it.value else 0.0 }
        avg[stage]?.let { if (el > it) { a += el; b += it } }          // 지금 단계가 벌써 평균을 넘겼으면 그것도
        return ((a + 15) / (b + 15)).coerceIn(0.4, 12.0)
    }

    private fun target(t: Double): Double {
        val el = t - since
        val k = pace(el)
        val e = maxOf(0.3, (avg[stage] ?: 3.0) * k)
        var left = if (el < 0.7 * e) e - el else 0.3 * e * exp(-(el - 0.7 * e) / e)
        if (inner > 0.04) left = el * (1 - inner) / inner
        val names = avg.keys.toList()
        val i = names.indexOf(stage)
        val rest = names.drop(i + 1).filter { it !in took }.sumOf { avg[it]!! } * k
        val past = t - start
        return past / maxOf(0.5, past + left + rest)
    }

    /** 지금 보일 진행도(0~1). 자주 부를수록 부드럽다 */
    fun value(): Double {
        val t = now()
        val dt = t - drawn
        drawn = t
        val g = target(t).coerceAtMost(0.995)
        shown = if (g > shown) shown + (g - shown) * (1 - exp(-dt / 1.2)) else minOf(0.995, shown + (1 - shown) * dt * 0.0008)
        return shown
    }

    /** 이 쪽에서 단계마다 실제로 걸린 시간(초) */
    fun spent(): Map<String, Double> = took + (stage to (took[stage] ?: 0.0) + now() - since)

    /** 다 끝났다: 이 쪽에서 걸린 시간을 평균에 섞어 돌려준다 */
    fun learned(): LinkedHashMap<String, Double> {
        took[stage] = (took[stage] ?: 0.0) + now() - since
        val out = LinkedHashMap(avg)
        for ((k, v) in took) out[k]?.let { out[k] = it * 0.7 + v.coerceIn(it * 0.1, maxOf(1.0, it * 5)) * 0.3 }
        return out
    }

    companion object {
        /** 엔진이 안에서 몇 번째인지까지 알려 주는 단계: 처음 수와 끝 수 */
        private val SPAN = mapOf("수식" to (0.14 to 0.30), "다시 읽기" to (0.62 to 0.80))

        /** 처음 쓰는 폰의 값(초): 2027-01-01 갤럭시 Z 폴드 7에서 변환한 17쪽의 평균. 차례가 곧 변환하는 차례다 */
        private val FIRST = linkedMapOf("준비" to 3.0, "용지 펴기" to 8.0, "수식" to 13.0, "색 나누기" to 9.0, "글자 읽기" to 23.0, "글꼴 맞추기" to 1.5,
            "다시 읽기" to 2.5, "문맥 검사" to 5.0, "도형·그림" to 2.0, "조각 모으기" to 3.0, "빠진 글" to 10.0, "마지막 대조" to 6.0, "글꼴 판정" to 7.0, "저장" to 4.0)

        fun load(c: Context): LinkedHashMap<String, Double> {
            val out = LinkedHashMap(FIRST)
            try {
                val o = JSONObject(c.getSharedPreferences("meter", Context.MODE_PRIVATE).getString("avg", "{}")!!)
                for (k in FIRST.keys) if (o.has(k)) out[k] = o.getDouble(k).coerceIn(0.05, 600.0)
            } catch (_: Exception) {}
            return out
        }

        fun save(c: Context, m: Map<String, Double>) =
            c.getSharedPreferences("meter", Context.MODE_PRIVATE).edit().putString("avg", JSONObject(m).toString()).apply()
    }
}
