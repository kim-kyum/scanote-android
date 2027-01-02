package app.scanote

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

/**
 * 문서함: 스캔한 쪽들을 앱 안(앱 전용 저장공간)에 묶음 단위로 보관한다.
 *
 *  files/docs/<묶음 id>/doc.json            제목, 쪽 순서, 쪽별 상태
 *  files/docs/<묶음 id>/<쪽 id>/src.jpg     찍은(가져온) 사진 그대로
 *                               result.svg   재구성 결과
 *                               result_scan.jpg  펴고 보정한 사진(재구성과 같은 크기·좌표)
 *                               page.pdf     재구성 결과의 PDF 한 쪽(화면 표시용)
 *                               ink.json     필기
 */
class Page(
    val id: String,
    var status: String = STATUS_QUEUED,   // queued, running, ask, done, failed
    var bg: String = BG_VECTOR,           // 화면·PDF의 바탕: vector(재구성) 또는 scan(보정한 사진)
    var message: String = "",             // 마지막 진행 메시지나 오류
    var widthPx: Int = 0,
    var heightPx: Int = 0,
    var seconds: Double = 0.0,
    var textLines: Int = 0,
    var tries: Int = 0,                   // 변환을 시작했지만 끝을 보지 못한 횟수(변환 중 앱이 멈추면 늘어난다)
    var scanReady: Boolean = false,       // 펴고 보정한 사진(result_scan.jpg)이 있다: 재구성 전에도 열고 필기할 수 있다
    var kind: String = KIND_PHOTO,        // photo(찍은 사진), pdf(불러온 PDF의 한 쪽), note(빈 노트 쪽)
    var paper: String = "",               // 노트 쪽의 속지: plain, lined, grid, dot
    var pdfName: String = "",             // 불러온 PDF 파일(묶음 폴더 안) — 화면에는 이 PDF를 그대로(선명하게) 그린다
    var pdfIndex: Int = 0,
    var spread: Double = 0.0,             // 펼친 책 두 쪽으로 보이면 나눌 자리(스캔 가로 비율 0..1), 아니면 0
    var spreadAsked: Boolean = false,     // 나눌지 이미 물었다
    var quickW: Int = 0,                  // 먼저 보여 주는 빠른 스캔(result_quick.jpg)의 크기. 없으면 0
    var quickH: Int = 0,
    var onQuick: Boolean = false,         // 지금 스캔 보기와 필기가 빠른 스캔의 좌표다(다듬은 스캔으로 아직 옮기지 않음)
    var inkOnScan: Boolean = false,       // 변환이 끝난 뒤에도 스캔 보기에 필기를 보인다(더 보기에서 켠다)
    var quickTried: Boolean = false,      // 바로 스캔을 시작했는데 끝을 못 봤다(그 사이 앱이 꺼졌다) → 다시 돌리지 않는다
    var turn: Long = 0,                   // 이 쪽이 든 문서의 변환을 시작한 때(대기 차례). 다 변환하면 0
    var flat: Boolean = false,            // 이미 편 그림(두 쪽 나누기로 생긴 반쪽): 다시 종이를 찾아 펴지 않는다(안쪽 상자를 종이로 잡아 바깥이 잘리던 것)
    var kept: Boolean = false,            // 다시 변환하려고 줄을 선 쪽: 전에 변환한 결과가 아직 그대로 있다. 시작하기 전에 멈추면 그 모습으로 돌아간다(1065)
    var mark: Boolean = false,            // 책갈피(1066)
) {
    /** 변환하지 않고 그대로 쓰는 쪽(불러온 PDF, 빈 노트) */
    val isSheet get() = kind != KIND_PHOTO
    fun sourcePdf(doc: Doc): File? = if (pdfName.isNotEmpty()) File(doc.dir, pdfName) else null
    fun dir(doc: Doc) = File(doc.dir, id)
    fun src(doc: Doc) = File(dir(doc), "src.jpg")
    fun svg(doc: Doc) = File(dir(doc), "result.svg")
    fun scan(doc: Doc) = File(dir(doc), "result_scan.jpg")
    fun quick(doc: Doc) = File(dir(doc), "result_quick.jpg")
    fun inkMap(doc: Doc) = File(dir(doc), "ink_map.json")
    /** 스캔 보기에 띄울 그림과 그 크기(= 필기 좌표) */
    fun viewScan(doc: Doc) = if (onQuick) quick(doc) else scan(doc)
    val inkW get() = if (onQuick) quickW else widthPx
    val inkH get() = if (onQuick) quickH else heightPx
    fun pdf(doc: Doc) = File(dir(doc), "page.pdf")
    fun preview(doc: Doc) = File(dir(doc), "result_preview.png")
    fun ink(doc: Doc) = File(dir(doc), "ink.json")
    fun report(doc: Doc) = File(dir(doc), "result_report.json")
    val done get() = status == STATUS_DONE
    /** 스캔(펴고 보정한 사진)을 볼 수 있다 */
    val scannable get() = done || scanReady || onQuick
    /** 화면 갱신 판단용: 상태 + 스캔 준비 */
    val stage get() = status + (if (onQuick) "+quick" else "") + (if (scanReady) "+scan" else "")

    fun toJson(): JSONObject = JSONObject()
        .put("id", id).put("status", status).put("bg", bg).put("message", message)
        .put("w", widthPx).put("h", heightPx).put("sec", seconds).put("lines", textLines).put("tries", tries).put("scan", scanReady)
        .put("kind", kind).put("paper", paper).put("pdf", pdfName).put("pi", pdfIndex)
        .put("spread", spread).put("spreadAsked", spreadAsked).put("flat", flat).put("turn", turn).put("kept", kept)
        .put("qw", quickW).put("qh", quickH).put("onQuick", onQuick).put("inkOnScan", inkOnScan).put("qt", quickTried).put("mark", mark)

    companion object {
        const val STATUS_QUEUED = "queued"
        const val STATUS_RUNNING = "running"
        const val STATUS_ASK = "ask"          // 펼친 책으로 보여 두 쪽으로 나눌지 묻는 중(답할 때까지 변환하지 않는다)
        const val STATUS_DONE = "done"
        const val STATUS_FAILED = "failed"
        const val STATUS_SHEET = "sheet"      // 변환하지 않은 쪽(PDF·노트): 보고 필기만
        const val BG_VECTOR = "vector"
        const val BG_SCAN = "scan"
        const val KIND_PHOTO = "photo"
        const val KIND_PDF = "pdf"
        const val KIND_NOTE = "note"

        fun fromJson(o: JSONObject) = Page(
            o.getString("id"), o.optString("status", STATUS_QUEUED), o.optString("bg", BG_VECTOR),
            o.optString("message"), o.optInt("w"), o.optInt("h"), o.optDouble("sec", 0.0), o.optInt("lines"), o.optInt("tries"), o.optBoolean("scan"),
            o.optString("kind", KIND_PHOTO), o.optString("paper"), o.optString("pdf"), o.optInt("pi"),
            o.optDouble("spread", 0.0), o.optBoolean("spreadAsked"),
            o.optInt("qw"), o.optInt("qh"), o.optBoolean("onQuick"), o.optBoolean("inkOnScan"), o.optBoolean("qt"), o.optLong("turn"), o.optBoolean("flat"), o.optBoolean("kept"), o.optBoolean("mark"),
        )
    }
}

class Doc(val id: String, val dir: File, var title: String, val created: Long, val pages: MutableList<Page>) {
    /** 펼친 책 쪽을 이 문서에서는 늘 어떻게 할지: ""(물어본다), split(나눈다), keep(한 쪽으로 둔다) */
    var splitAll: String = ""
    /** 든 폴더의 이름. 없으면 "" (1066) */
    var folder: String = ""
    /** 휴지통에 넣은 때. 0이면 휴지통에 없다 */
    var trashed: Long = 0

    fun page(id: String) = pages.firstOrNull { it.id == id }

    /** 지운 문서다. 돌던 변환이 끝나며 저장해도 되살아나지 않는다 */
    @Volatile var gone = false

    fun save() {
        if (gone) return
        dir.mkdirs()
        val o = JSONObject().put("id", id).put("title", title).put("created", created).put("splitAll", splitAll).put("folder", folder).put("trashed", trashed)
            .put("pages", JSONArray().apply { pages.forEach { put(it.toJson()) } })
        val tmp = File(dir, "doc.json.tmp")
        tmp.writeText(o.toString(1))
        tmp.renameTo(File(dir, "doc.json"))
    }
}

object Store {
    private val lock = Any()
    private val docs = LinkedHashMap<String, Doc>()
    private var loaded = false

    fun root(ctx: Context) = File(ctx.filesDir, "docs").apply { mkdirs() }

    fun all(ctx: Context): List<Doc> = synchronized(lock) {
        load(ctx)
        docs.values.filter { it.trashed == 0L }.sortedByDescending { it.created }
    }

    // ───── 폴더와 휴지통(1066) ─────
    const val KEEP_DAYS = 30
    private const val DAY = 86_400_000L

    fun trash(ctx: Context): List<Doc> = synchronized(lock) { load(ctx); docs.values.filter { it.trashed > 0 }.sortedByDescending { it.trashed } }

    fun toTrash(doc: Doc) = synchronized(lock) { doc.trashed = System.currentTimeMillis(); doc.save() }

    fun restore(ctx: Context, doc: Doc) = synchronized(lock) { doc.trashed = 0; if (doc.folder !in folders(ctx)) doc.folder = ""; doc.save() }

    fun daysLeft(doc: Doc) = (KEEP_DAYS - (System.currentTimeMillis() - doc.trashed) / DAY).toInt().coerceIn(1, KEEP_DAYS)

    /** 휴지통에 넣은 지 30일이 지난 문서를 지운다 */
    fun purge(ctx: Context) { for (d in trash(ctx)) if (System.currentTimeMillis() - d.trashed > KEEP_DAYS * DAY) delete(ctx, d) }

    private fun box(ctx: Context) = ctx.getSharedPreferences("library", Context.MODE_PRIVATE)
    /** 폴더들. 폴더 안의 폴더는 "수학/미분"처럼 적는다 */
    fun folders(ctx: Context): List<String> = (box(ctx).getString("folders", "") ?: "").split("\n").filter { it.isNotEmpty() }
    private fun setFolders(ctx: Context, l: List<String>) = box(ctx).edit().putString("folders", l.distinct().joinToString("\n")).apply()
    fun addFolder(ctx: Context, name: String) = setFolders(ctx, folders(ctx) + name)

    /** 이름을 바꾸거나([to]), 폴더만 없앤다(to = null: 안의 문서는 남는다) */
    fun editFolder(ctx: Context, name: String, to: String?) = synchronized(lock) {
        load(ctx)
        // 안의 폴더도 따라간다. 없애면 안에 있던 것은 바깥 폴더로 나온다
        val out = to ?: name.substringBeforeLast('/', "")
        fun go(f: String) = if (f == name) out else if (f.startsWith("$name/")) (if (out.isEmpty()) "" else "$out/") + f.substring(name.length + 1) else f
        setFolders(ctx, folders(ctx).map(::go).filter { it.isNotEmpty() })
        for (d in docs.values) go(d.folder).let { if (it != d.folder) { d.folder = it; d.save() } }
    }

    fun get(ctx: Context, id: String): Doc? = synchronized(lock) {
        load(ctx)
        docs[id]
    }

    private fun load(ctx: Context) {
        if (loaded) return
        loaded = true
        for (d in root(ctx).listFiles() ?: emptyArray()) {
            val f = File(d, "doc.json")
            if (!f.exists()) continue
            try {
                val o = JSONObject(f.readText())
                val arr = o.getJSONArray("pages")
                val pages = MutableList(arr.length()) { Page.fromJson(arr.getJSONObject(it)) }
                docs[o.getString("id")] = Doc(o.getString("id"), d, o.optString("title", "문서"), o.optLong("created"), pages)
                    .apply { splitAll = o.optString("splitAll"); folder = o.optString("folder"); trashed = o.optLong("trashed") }
            } catch (e: Exception) {
                android.util.Log.w(Pipeline.TAG, "문서 읽기 실패 $d", e)
            }
        }
    }

    /** 자동으로 붙는 이름: '노트 11월 30일 14:05' 같은 꼴. 사용자가 아직 이름을 안 바꿨는지 알아볼 때도 쓴다. */
    fun autoTitle(kind: String, now: Long = System.currentTimeMillis()) =
        "$kind " + SimpleDateFormat("M월 d일 HH:mm", Locale.KOREA).format(Date(now))

    fun isAutoTitle(t: String) = Regex("^(스캔|사진|PDF|노트|예시) \\d+월 \\d+일 \\d+:\\d+$").matches(t)

    fun create(ctx: Context, title: String? = null): Doc = synchronized(lock) {
        load(ctx)
        val id = newId()
        val now = System.currentTimeMillis()
        val t = title ?: autoTitle("스캔", now)
        val doc = Doc(id, File(root(ctx), id), t, now, mutableListOf())
        docs[id] = doc
        doc.save()
        doc
    }

    /** 사진 파일을 새 쪽으로 넣는다(복사). 변환은 Engine이 따로 한다. */
    fun addPage(doc: Doc, photo: File, at: Int = -1): Page {
        val p = Page(newId())
        p.dir(doc).mkdirs()
        photo.copyTo(p.src(doc), overwrite = true)   // 큰 사진을 옮기는 동안 다른 일이 기다리지 않게 잠그기 전에
        return synchronized(lock) {
            if (at in 0..doc.pages.size) doc.pages.add(at, p) else doc.pages.add(p)
            doc.save()
            p
        }
    }

    /** 앱 안에 이미 받아 둔 임시 파일을 새 쪽으로(복사하지 않고 옮긴다: 큰 사진 여러 장도 화면이 멈추지 않는다) */
    fun movePage(doc: Doc, photo: File): Page {
        val p = Page(newId())
        p.dir(doc).mkdirs()
        if (!photo.renameTo(p.src(doc))) photo.copyTo(p.src(doc), overwrite = true)
        return synchronized(lock) { doc.pages.add(p); doc.save(); p }
    }

    /** 빈 노트 쪽(A4 비율). 내보내기용 result.svg에 속지 줄을 그려 둔다. */
    fun addNotePage(doc: Doc, paper: String, at: Int = doc.pages.size): Page = synchronized(lock) {
        val w = 1700; val h = 2404
        val p = Page(newId(), status = Page.STATUS_SHEET, bg = Page.BG_VECTOR, message = "빈 노트", widthPx = w, heightPx = h,
            scanReady = true, kind = Page.KIND_NOTE, paper = paper)
        p.dir(doc).mkdirs()
        p.svg(doc).writeText(paperSvg(w, h, paper))
        doc.pages.add(at.coerceIn(0, doc.pages.size), p)
        doc.save()
        p
    }

    /** 불러온 PDF의 한 쪽. 화면에는 원본 PDF를 그대로 그리고, 내보내기·재구성용으로 그림(result_scan.jpg, src.jpg)도 만들어 둔다. */
    fun addPdfPage(doc: Doc, pdfName: String, index: Int, image: android.graphics.Bitmap, ptW: Int, ptH: Int): Page = synchronized(lock) {
        val p = Page(newId(), status = Page.STATUS_SHEET, bg = Page.BG_SCAN, message = "PDF ${index + 1}쪽",
            widthPx = image.width, heightPx = image.height, scanReady = true, kind = Page.KIND_PDF, pdfName = pdfName, pdfIndex = index)
        p.dir(doc).mkdirs()
        p.scan(doc).outputStream().use { image.compress(android.graphics.Bitmap.CompressFormat.JPEG, 92, it) }
        p.scan(doc).copyTo(p.src(doc), overwrite = true)
        p.svg(doc).writeText(paperSvg(image.width, image.height, "", "${ptW}pt", "${ptH}pt"))
        doc.pages.add(p)
        doc.save()
        p
    }

    /** 노트 쪽의 속지를 바꾼다(필기는 그대로) */
    fun setPaper(doc: Doc, p: Page, paper: String) = synchronized(lock) { p.paper = paper; p.svg(doc).writeText(paperSvg(p.widthPx, p.heightPx, paper)); doc.save() }

    /** 속지를 그린 SVG — PDF 내보내기 때 바탕이 된다. 무늬는 Papers에 있다. */
    fun paperSvg(w: Int, h: Int, paper: String, physW: String = "210mm", physH: String = "297mm"): String {
        val sb = StringBuilder("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"$physW\" height=\"$physH\" viewBox=\"0 0 $w $h\">")
        sb.append("<rect x=\"0\" y=\"0\" width=\"$w\" height=\"$h\" fill=\"#ffffff\"/>")
        sb.append(Papers.svg(paper, w, h))
        return sb.append("</svg>").toString()
    }

    const val PAPER_STEP = 68f   // 속지 줄 간격(쪽 좌표 px, 약 8mm)

    fun delete(ctx: Context, doc: Doc) = synchronized(lock) {
        docs.remove(doc.id)
        doc.gone = true
        doc.dir.deleteRecursively()
    }

    fun deletePage(doc: Doc, page: Page) = synchronized(lock) {
        doc.pages.remove(page)
        page.dir(doc).deleteRecursively()
        doc.save()
    }

    fun save(doc: Doc) = synchronized(lock) { doc.save() }

    fun newId(): String = UUID.randomUUID().toString().replace("-", "").substring(0, 12)

    /** 파일 이름으로 쓸 수 있게 다듬은 제목 */
    fun fileName(title: String): String =
        title.replace(Regex("[\\\\/:*?\"<>|\\n\\r\\t]"), " ").trim().ifEmpty { "scan" }.take(60)
}
