package app.scanote

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * 고치기의 지나온 모습을 잠깐 들고 있는 곳(1063, 사용자: "그냥 뒤로가기가 빠르면 좋겠음").
 * 엔진은 작업 목록 전체를 처음부터 다시 적용하므로 되돌리기도 고치기만큼 걸렸다. 방금 지나온 모습은 파일을 그대로 되돌려 놓기만 한다.
 * 쪽 하나에 하나씩 만들고, 뒤 스레드 하나에서만 부른다.
 */
class Steps(private val ctx: Context, private val dir: File) {
    private val files = listOf("result.svg", "elements.json", "idmap.bin", "page.pdf")
    private val mark = File(dir, "applied.txt")          // 지금 결과 파일이 어느 작업 목록의 것인지
    private val kept = LinkedHashMap<String, JSONObject>()
    private var n = 0
    private val box by lazy {
        File(ctx.cacheDir, "steps").let { root -> root.deleteRecursively(); File(root, dir.name).apply { mkdirs() } }
    }

    private fun sign(key: String): String {
        val h = java.security.MessageDigest.getInstance("SHA-1").digest(key.toByteArray()).joinToString("") { "%02x".format(it) }
        return "$h ${File(dir, files[0]).length()}"
    }

    /** 쪽을 연 뒤 처음 고칠 때: 지금 있는 결과가 [key] 목록의 것이 맞으면 그것부터 담아 둔다 */
    private fun seed(key: String) {
        val ok = if (mark.exists()) mark.readText() == sign(key) else key == "[]"
        if (ok) keep(key, JSONObject().put("ok", true))
    }

    private fun keep(key: String, r: JSONObject) {
        val to = File(box, "${n++}").apply { mkdirs() }
        try {
            for (f in files) File(dir, f).let { if (it.exists()) it.copyTo(File(to, f), true) }
        } catch (_: Exception) { to.deleteRecursively(); return }
        kept.remove(key)?.optString("at")?.let { File(it).deleteRecursively() }
        kept[key] = JSONObject(r.toString()).put("at", to.absolutePath)
        while (kept.size > 12) kept.remove(kept.keys.first())?.optString("at")?.let { File(it).deleteRecursively() }
    }

    fun apply(list: JSONArray, key: String, start: String): JSONObject {
        if (n == 0) try { seed(start) } catch (_: Exception) {}
        kept[key]?.let { r ->
            try {
                val from = File(r.getString("at"))
                for (f in files) {
                    val s = File(from, f)
                    if (!s.exists()) { File(dir, f).delete(); continue }
                    val t = File(dir, "$f.tmp"); s.copyTo(t, true)
                    if (!t.renameTo(File(dir, f))) { s.copyTo(File(dir, f), true); t.delete() }
                }
                mark.writeText(sign(key))
                return r
            } catch (_: Exception) {}
        }
        mark.delete(); if (key != "[]") mark.writeText("?")          // 만드는 도중에 꺼지면 이 쪽의 결과는 믿지 않는다
        val r = Pipeline.applyEdits(ctx, dir, list)
        if (r.optBoolean("ok")) { mark.writeText(sign(key)); keep(key, r) }
        return r
    }
}
