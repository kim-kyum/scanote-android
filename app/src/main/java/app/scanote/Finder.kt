package app.scanote

import org.json.JSONArray
import org.json.JSONObject

/** 문서함 검색(1066): 제목뿐 아니라 변환한 글과 글상자에 적은 글에서도 찾는다. 띄어쓰기와 대소문자는 따지지 않는다 */
object Finder {
    private val kept = HashMap<String, Pair<String, String>>()       // 쪽 → (그림 표, 글)

    fun plain(s: String) = s.filterNot { it.isWhitespace() }.lowercase()

    private fun walk(o: Any?, b: StringBuilder) {
        when (o) {
            is JSONObject -> for (k in o.keys()) { val v = o.opt(k); if (k == "text" && v is String) b.append(v).append('\n') else if (v is JSONObject || v is JSONArray) walk(v, b) }
            is JSONArray -> for (i in 0 until o.length()) walk(o.opt(i), b)
        }
    }

    private fun text(d: Doc, p: Page): String {
        val key = Thumbs.key(d, p)
        synchronized(kept) { kept[p.id]?.let { if (it.first == key) return it.second } }
        val b = StringBuilder()
        try { java.io.File(p.dir(d), "elements.json").takeIf { it.exists() }?.let { walk(JSONObject(it.readText()), b) } } catch (_: Exception) {}
        try { if (p.ink(d).exists()) for (s in Ink.load(p.ink(d))) if (s.tool == Stroke.TOOL_TEXT) b.append(Notes.words(s)).append('\n') } catch (_: Exception) {}
        val t = plain(b.toString())
        synchronized(kept) { kept[p.id] = key to t }
        return t
    }

    /** 찾은 쪽의 차례. 제목만 맞으면 -1, 없으면 null. 오래 걸릴 수 있어 백그라운드에서 부른다 */
    fun find(d: Doc, what: String): Int? {
        val q = plain(what); if (q.isEmpty()) return null
        for ((i, p) in d.pages.toList().withIndex()) if (q in text(d, p)) return i
        return if (q in plain(d.title)) -1 else null
    }
}
