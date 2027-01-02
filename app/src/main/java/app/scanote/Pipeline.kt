package app.scanote

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

/** 사진 → SVG·PDF 변환. 실제 일은 앱에 들어 있는 파이썬(scan2svg.py, svg2pdf.py)이 한다. */
object Pipeline {
    const val TAG = "scan2svg"

    /** 파이썬이 부르는 쪽: 진행 메시지 전달과 OCR. */
    class Bridge(private val ctx: Context, private val onLog: (String) -> Unit,
                 private val onProgress: (Float, String) -> Unit = { _, _ -> },
                 private val onScan: (Int, Int) -> Unit = { _, _ -> }) {
        /** 1단계(펴기·보정)가 끝나 result_scan.jpg가 생겼다 */
        fun scanReady(w: Int, h: Int) = onScan(w, h)

        fun log(s: String) {
            Log.i(TAG, s)
            onLog(s)
        }

        /** 진행도(0~1)와 지금 하는 단계 이름 */
        fun progress(frac: Double, label: String) = onProgress(frac.toFloat(), label)

        fun ocr(path: String): String = Ocr.recognize(path)

        /** 수식 모델 실행(math_ocr.DeviceRunner가 부른다) */
        fun ort(request: String): String = Ort.run(ctx, request)
    }

    @Synchronized
    fun python(ctx: Context): Python {
        if (!Python.isStarted()) Python.start(AndroidPlatform(ctx.applicationContext))
        return Python.getInstance()
    }

    /** 사용자가 앱에 추가한 글꼴 */
    fun userFontDir(ctx: Context): File = File(ctx.filesDir, "fonts").apply { mkdirs() }

    /** 앱에 함께 넣은 글꼴(assets/fonts)을 파일로 풀어 둔 폴더. 파이썬은 파일 경로로만 글꼴을 읽을 수 있다. */
    fun bundledFontDir(ctx: Context): File {
        val dir = File(ctx.filesDir, "bundled_fonts").apply { mkdirs() }
        val stamp = File(dir, ".stamp")
        val version = try {
            ctx.packageManager.getPackageInfo(ctx.packageName, 0).lastUpdateTime.toString()
        } catch (e: Exception) {
            "0"
        }
        synchronized(this) {
            if (!stamp.exists() || stamp.readText() != version) {
                dir.listFiles()?.forEach { it.delete() }
                for (name in ctx.assets.list("fonts") ?: emptyArray()) {
                    ctx.assets.open("fonts/$name").use { i -> File(dir, name).outputStream().use { i.copyTo(it) } }
                }
                stamp.writeText(version)
            }
        }
        return dir
    }

    fun fontDirs(ctx: Context): Array<String> =
        arrayOf(userFontDir(ctx).absolutePath, bundledFontDir(ctx).absolutePath)

    /** 일꾼 프로세스의 번호(Crew.kt). 앱 프로세스는 0 */
    @Volatile var lane = 0

    /** 일꾼마다 따로: 그림·배열을 주고받는 임시 파일이 겹치지 않게. 글꼴 색인·사전처럼 함께 쓰는 것은 파이썬이 위 폴더에 둔다 */
    fun cacheDir(ctx: Context) = File(ctx.cacheDir, if (lane == 0) "scan2svg" else "scan2svg/w$lane").apply { mkdirs() }

    /** 검사·내보내기용 폴더(앱 외부 저장공간, 앱을 지우면 같이 지워진다) */
    fun outDir(ctx: Context): File = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "out").apply { mkdirs() }

    fun versions(ctx: Context): String =
        python(ctx).getModule("android_main").callAttr("versions").toString()

    /** 검사용: 글꼴 표본 그림을 out 폴더에 만들고 글꼴별 메모를 돌려준다. */
    fun fontProbe(ctx: Context, extraDirs: List<File>): String =
        python(ctx).getModule("android_main").callAttr(
            "font_probe",
            outDir(ctx).absolutePath,
            (listOf(bundledFontDir(ctx)) + extraDirs).map { it.absolutePath }.toTypedArray(),
        ).toString()

    /** 찍자마자 보여 줄 스캔(종이 찾기·펴기·밝기만). 변환과 다른 스레드에서 부른다. 못 만들면 null.
     *  spread: 펼친 책 두 쪽으로 보이면 나눌 자리(0..1), 아니면 0. large를 주면 나눌 때 쓸 큰 스캔을 그 파일에 만든다 */
    class Quick(val w: Int, val h: Int, val spread: Double)

    @Synchronized
    fun quickScan(ctx: Context, input: File, pageDir: File, flat: Boolean, large: File? = null): Quick? = try {
        val r = JSONObject(python(ctx).getModule("android_main").callAttr(
            "quick_scan", input.absolutePath, pageDir.absolutePath, flat, Settings.options(ctx),
            Bridge(ctx, {}), Ort.modelDir(ctx).absolutePath, cacheDir(ctx).absolutePath, large?.absolutePath ?: "").toString())
        Log.i(TAG, "quick scan $r")
        if (r.optBoolean("ok")) Quick(r.getInt("w"), r.getInt("h"), r.optDouble("spread", 0.0)) else null
    } catch (e: Throwable) {
        Log.e(TAG, "quick scan failed", e)
        null
    }

    /** 사진 한 장을 변환해 page_dir에 결과를 남긴다. 오래 걸린다(수십 초): 백그라운드 스레드에서만 부른다. */
    fun runPage(ctx: Context, input: File, pageDir: File, onLog: (String) -> Unit,
                onProgress: (Float, String) -> Unit = { _, _ -> }, onScan: (Int, Int) -> Unit = { _, _ -> },
                noRectify: Boolean = false, debug: Boolean = false, options: String? = null): JSONObject = try {
        pageDir.mkdirs()
        // 불러온 PDF 쪽은 이미 반듯한 종이 → 용지 찾기·펴기를 건너뛴다. debug: 시험용 중간 그림·OCR 원자료를 page_dir/debug에
        val opts = JSONObject(options ?: Settings.options(ctx)).apply {
            if (noRectify) put("no_rectify", true)
            if (debug) put("debug", true)
        }.toString()
        JSONObject(
            python(ctx).getModule("android_main").callAttr(
                "run_page", input.absolutePath, pageDir.absolutePath, fontDirs(ctx), cacheDir(ctx).absolutePath,
                Bridge(ctx, onLog, onProgress, onScan),
                if (Ort.available(ctx)) Ort.modelDir(ctx).absolutePath else "",
                opts,
            ).toString()
        )
    } catch (e: Throwable) {
        Log.e(TAG, "pipeline failed", e)
        JSONObject().put("ok", false).put("error", e.toString())
    }

    /** 되면 빈 글, 안 되면 까닭(null을 주면 Engine.background가 알리지 않는다) */
    fun retakeTry(ctx: Context, pageDir: File, shotDir: File, box: FloatArray): String = try {
        val r = JSONObject(python(ctx).getModule("android_main").callAttr("retake_try", pageDir.absolutePath, shotDir.absolutePath, boxJson(box)).toString())
        Log.i(TAG, "retake $r")
        if (r.optBoolean("ok")) "" else r.optString("error", "다시 찍은 사진을 넣지 못했어요")
    } catch (e: Throwable) {
        Log.e(TAG, "retake failed", e)
        "다시 찍은 사진을 넣지 못했어요"
    }

    fun retakeKeep(ctx: Context, pageDir: File, box: FloatArray) {
        python(ctx).getModule("android_main").callAttr("retake_keep", pageDir.absolutePath, boxJson(box))
    }

    private fun boxJson(b: FloatArray) = b.joinToString(",", "[", "]")

    /** 지금 도는 변환을 그 자리에서 그만두게 한다. 아무 스레드에서나 */
    fun stop(ctx: Context) {
        try {
            Log.i(TAG, "stop ${python(ctx).getModule("android_main").callAttr("stop")}")
        } catch (e: Throwable) {
            Log.e(TAG, "stop failed", e)
        }
    }

    /** 편집 작업 목록을 쪽에 처음부터 다시 적용한다(result.svg·page.pdf·elements.json 갱신). 백그라운드 스레드에서만. */
    fun applyEdits(ctx: Context, pageDir: File, edits: JSONArray): JSONObject = try {
        JSONObject(
            python(ctx).getModule("android_main").callAttr(
                "apply_edits", pageDir.absolutePath, edits.toString(), fontDirs(ctx), cacheDir(ctx).absolutePath,
            ).toString()
        )
    } catch (e: Throwable) {
        Log.e(TAG, "edit failed", e)
        JSONObject().put("ok", false).put("error", e.toString())
    }

    /** 수식 미리보기(고치기 창). 덜 쓴 식이면 null. 백그라운드 스레드에서만. */
    fun formula(ctx: Context, tex: String): JSONObject? = try {
        python(ctx).getModule("android_main").callAttr("formula_preview", tex).toString().takeIf { it.isNotEmpty() }?.let { JSONObject(it) }
    } catch (_: Throwable) { null }

    /** 고치기 준비(뒤에서): 쪽 PDF를 한 번 임시로 만들어 글꼴 자료를 파이썬에 기억시킨다. 실패해도 그만. */
    fun warmEdit(ctx: Context, pageDir: File) {
        try {
            python(ctx).getModule("android_main").callAttr("warm_edit", pageDir.absolutePath, fontDirs(ctx), cacheDir(ctx).absolutePath)
        } catch (_: Throwable) {}
    }

    /** 편 스캔에서 손글씨만 지운 그림을 out에 만든다. {"ok", "erased"(0이면 손글씨 없음)}. 백그라운드 스레드에서만. */
    fun removeHandwriting(ctx: Context, scan: File, out: File): JSONObject = try {
        JSONObject(
            python(ctx).getModule("android_main").callAttr(
                "remove_handwriting", scan.absolutePath, out.absolutePath, cacheDir(ctx).absolutePath,
                Bridge(ctx, {}), Ort.modelDir(ctx).absolutePath,
            ).toString()
        )
    } catch (e: Throwable) {
        Log.e(TAG, "remove handwriting failed", e)
        JSONObject().put("ok", false).put("error", e.toString())
    }

    /** 앱이 가진 글꼴 모음 이름들 [[이름, [굵기…]], …] */
    fun fontFamilies(ctx: Context): JSONArray = try {
        JSONArray(python(ctx).getModule("android_main").callAttr("font_families", fontDirs(ctx), cacheDir(ctx).absolutePath).toString())
    } catch (e: Throwable) {
        JSONArray()
    }

    /** 여러 쪽(필기 포함)을 PDF 하나로. 백그라운드 스레드에서만 부른다. */
    /** 파일을 만드는 동안 엔진이 '몇째 쪽'인지 알려 주는 곳(1064). 내보내기는 한 번에 하나씩만 돈다 */
    class Tell(private val f: (Int, Int) -> Unit) { fun page(i: Int, n: Int) = f(i, n) }
    @Volatile var tell: Tell? = null

    fun exportPdf(ctx: Context, doc: Doc, pages: List<Page>, out: File, forceVector: Boolean = false, each: Boolean = false): JSONObject =
        exportPdfMulti(ctx, pages.map { doc to it }, out, doc.title, forceVector, each)

    /** 이 쪽을 내보낼 때 얹을 필기: 보통은 마지막 모습 하나, each면 순서를 한 번 넘길 때마다 하나. 쓴 것이 없으면 [null] */
    private fun inks(ctx: Context, doc: Doc, p: Page, each: Boolean): List<String?> {
        val f = p.ink(doc)
        if (!f.exists()) return listOf(null)
        val s = if (each) Tracks.load(f) else Inked(emptyList())
        if (s.tracks.isEmpty()) return listOf(f.absolutePath)
        val dir = File(cacheDir(ctx), "order").apply { mkdirs() }
        return Tracks.frames(s).mapIndexed { k, l -> File(dir, "${p.id}_$k.json").also { Ink.save(it, l) }.absolutePath }
    }

    /** 쪽들을 워드 문서 하나로(wordfile.py). 변환한 쪽은 문단·표·수식으로, 빈 노트·PDF 쪽은 그림 한 장으로 */
    fun exportDocx(ctx: Context, doc: Doc, pages: List<Page>, out: File): JSONObject = try {
        val arr = JSONArray()
        out.parentFile?.mkdirs()
        for (p in pages) {
            if (p.done) {
                Ink.settle(doc, p)
                val o = JSONObject().put("dir", p.dir(doc).absolutePath).put("edits", File(p.dir(doc), "edits.json").absolutePath)
                if (p.ink(doc).exists() && p.widthPx > 0) File(out.parentFile, ".ink_${p.id}.png").let { if (Ink.toPng(p.ink(doc), p.widthPx, p.heightPx, it)) o.put("ink", it.absolutePath) }
                arr.put(o)
            } else if (p.svg(doc).exists()) {
                val pdf = File(out.parentFile, ".sheet_${p.id}.pdf")
                val jpg = File(out.parentFile, ".sheet_${p.id}.jpg")
                val r = exportPdf(ctx, doc, listOf(p), pdf)
                if (!r.optBoolean("ok")) throw RuntimeException(r.optString("error"))
                Saver.renderJpg(pdf, jpg, 1800)
                val b = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
                android.graphics.BitmapFactory.decodeFile(jpg.absolutePath, b)
                arr.put(JSONObject().put("image", jpg.absolutePath)
                    .put("mm", JSONArray().put(210.0).put(210.0 * b.outHeight / b.outWidth)))
            }
        }
        if (arr.length() == 0) throw RuntimeException("변환이 끝난 쪽이 없어요")
        val spec = JSONObject().put("title", doc.title).put("pages", arr)
        JSONObject(python(ctx).getModule("android_main").callAttr("export_docx", spec.toString(), out.absolutePath, fontDirs(ctx), cacheDir(ctx).absolutePath, tell).toString())
    } catch (e: Throwable) {
        Log.e(TAG, "docx failed", e)
        JSONObject().put("ok", false).put("error", e.toString())
    }

    /** 스캔본 그대로의 PDF(1063, 사용자: "pdf는 무조건 변환본인 게 마음에 안 드네"). 필기는 변환하기 전이거나 스캔에도 보이게 켠 쪽만 */
    fun exportScans(ctx: Context, doc: Doc, pages: List<Page>, out: File, each: Boolean = false): JSONObject = try {
        val arr = JSONArray()
        for (p in pages) {
            val jpg = if (p.scan(doc).exists()) p.scan(doc) else p.viewScan(doc)
            if (p.isSheet && !jpg.exists()) {          // 노트 쪽, 변환하지 않은 PDF 쪽: 있는 그대로
                if (!p.svg(doc).exists()) continue
                for (k in inks(ctx, doc, p, each)) arr.put(JSONObject().put("svg", p.svg(doc).absolutePath).also { if (k != null) it.put("ink", k) })
                continue
            }
            val b = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
            android.graphics.BitmapFactory.decodeFile(jpg.absolutePath, b)
            val w = if (p.inkW > 0) p.inkW else b.outWidth
            for (k in if (!p.done || p.inkOnScan) inks(ctx, doc, p, each) else listOf(null)) arr.put(JSONObject().put("scan", jpg.absolutePath).put("size", JSONArray().put(w).put(if (p.inkH > 0) p.inkH else b.outHeight))
                .also { if (k != null) it.put("ink", k) })
        }
        if (arr.length() == 0) throw RuntimeException("스캔이 있는 쪽이 없어요")
        out.parentFile?.mkdirs()
        val spec = JSONObject().put("title", doc.title).put("pages", arr).put("pics", Notes.picDir(ctx).absolutePath)
        JSONObject(python(ctx).getModule("android_main").callAttr("export_pdf", spec.toString(), out.absolutePath, fontDirs(ctx), cacheDir(ctx).absolutePath, tell).toString())
    } catch (e: Throwable) {
        Log.e(TAG, "scan pdf failed", e)
        JSONObject().put("ok", false).put("error", e.toString())
    }

    /** 여러 묶음의 쪽들을 PDF 하나로(문서함에서 여러 개를 골라 합쳐 내보낼 때) */
    fun exportPdfMulti(ctx: Context, pages: List<Pair<Doc, Page>>, out: File, title: String, forceVector: Boolean = false, each: Boolean = false): JSONObject = try {
        val arr = JSONArray()
        for ((doc, p) in pages) {
            if (!p.svg(doc).exists()) continue
            if (p.done) Ink.settle(doc, p)   // 아직 스캔에 있는 필기도 변환한 쪽의 자리로
            for (k in inks(ctx, doc, p, each)) {
                val o = JSONObject().put("svg", p.svg(doc).absolutePath)
                if (k != null) o.put("ink", k)
                if (!forceVector && p.bg == Page.BG_SCAN && p.scan(doc).exists()) o.put("scan", p.scan(doc).absolutePath)
                arr.put(o)
            }
        }
        if (arr.length() == 0) throw RuntimeException("내보낼 쪽이 없어요(변환이 끝난 쪽만 PDF로 만들 수 있어요)")
        out.parentFile?.mkdirs()
        val spec = JSONObject().put("title", title).put("pages", arr).put("pics", Notes.picDir(ctx).absolutePath)
        JSONObject(
            python(ctx).getModule("android_main").callAttr(
                "export_pdf", spec.toString(), out.absolutePath, fontDirs(ctx), cacheDir(ctx).absolutePath, tell,
            ).toString()
        )
    } catch (e: Throwable) {
        Log.e(TAG, "export failed", e)
        JSONObject().put("ok", false).put("error", e.toString())
    }
}

/**
 * 변환 대기열. 쪽을 하나씩 차례로 변환하고, 바뀔 때마다 화면에 알린다(메인 스레드).
 * 앱을 다시 열면 끝나지 않은 쪽을 이어서 변환한다.
 */
object Engine {
    private const val TAG = Pipeline.TAG
    private const val FAILED = "변환하지 못했어요. 눌러서 다시 해 보세요"

    /** 자세한 까닭은 화면이 아니라 쪽 폴더의 기록에 남긴다 */
    /** 변환하는 동안 지운 문서·쪽: 일꾼이 그 뒤에 써 놓은 파일을 마저 치운다 */
    private fun sweep(doc: Doc, page: Page) {
        if (doc.gone) doc.dir.deleteRecursively() else if (page !in doc.pages) page.dir(doc).deleteRecursively()
    }

    private fun note(dir: File, text: String) = runCatching { File(dir, "log.txt").appendText("\n[오류] $text\n") }
    interface Listener {
        fun onPageChanged(docId: String, pageId: String)
    }

    private val worker = Executors.newCachedThreadPool()
    private val main = Handler(Looper.getMainLooper())
    private val listeners = mutableSetOf<Listener>()
    private val queued = mutableSetOf<String>()
    private val progressMap = HashMap<String, Meter>()

    /** 변환 중인 쪽의 진행도(0~1)와 단계 이름. 변환 중이 아니면 null. */
    fun progress(docId: String, pageId: String): Pair<Float, String>? = synchronized(progressMap) { progressMap["$docId/$pageId"]?.let { it.value().toFloat() to it.label } }

    /** 문서 전체의 진행도(1063): (끝난 쪽, 변환할 쪽, 0~1). 변환하기로 한 쪽만 센다 */
    fun whole(doc: Doc): Triple<Int, Int, Float> {        // 멈춘 쪽은 끝난 것도 남은 것도 아니다(1064)
        val ps = doc.pages.filter { it.kind != Page.KIND_NOTE && it.status != Page.STATUS_SHEET && it.status != Page.STATUS_FAILED }
        val done = ps.count { it.status == Page.STATUS_DONE }
        val run = ps.sumOf { (progress(doc.id, it.id)?.first ?: 0f).toDouble() }
        return Triple(done, ps.size, if (ps.isEmpty()) 0f else ((done + run) / ps.size).toFloat())
    }

    // ── 멈추기(1057): 한 쪽이 멈춰도 뒤의 쪽이 막히지 않게 한다
    private val SLOW = if (android.os.Build.HARDWARE in setOf("ranchu", "goldfish")) 4 else 1   // 에뮬레이터는 폰보다 열 배쯤 느리다
    private val QUIET_MS = SLOW * 4 * 60_000L     // 이만큼 아무 소식이 없거나
    private val TOTAL_MS = SLOW * 12 * 60_000L    // 이만큼 걸리면 그 쪽은 그만두고 다음 쪽으로
    private val stopped = java.util.concurrent.ConcurrentHashMap<String, String>()   // 멈춘 쪽 → 보여 줄 말

    /** 지금 변환하는 쪽(1064부터 여럿): 시작한 때, 마지막 소식, 일꾼 번호(-1이면 앱 안에서) */
    private class Run(val doc: Doc, val lane: Int) { @Volatile var start = 0L; @Volatile var news = 0L; @Volatile var idle = false }
    private val runs = java.util.concurrent.ConcurrentHashMap<String, Run>()

    private fun watch(app: Context, doc: Doc, page: Page, key: String, run: Run) {
        main.postDelayed({
            if (runs[key] === run && !stopped.containsKey(key)) {
                val now = System.currentTimeMillis()
                if (now - run.news > QUIET_MS || now - run.start > TOTAL_MS) stop(app, doc, page, "너무 오래 걸려서 멈췄어요. '다시 변환'으로 다시 할 수 있어요")
                else watch(app, doc, page, key, run)
            }
        }, 15_000)
    }

    /** 이 쪽의 변환을 멈춘다(변환 중이든 기다리는 중이든). 다음 쪽은 이어서 변환한다 */
    fun stop(ctx: Context, doc: Doc, page: Page, why: String = "변환을 멈췄어요. '다시 변환'으로 다시 할 수 있어요") {
        val app = ctx.applicationContext
        val key = doc.id + "/" + page.id
        synchronized(queued) { if (key !in queued) return }
        stopped[key] = why
        // 앱을 껐다 켜도 이 쪽이 다시 맨 앞에서 막지 않게 바로 적어 둔다
        halt(page, why)
        Store.save(doc)
        notify(doc, page)
        val run = runs[key] ?: return
        if (run.start == 0L) return                        // 아직 시작 전: 일꾼이 스스로 그만둔다
        if (run.lane >= 0) Crew.stop(run.lane)
        else side.execute { if (runs[key] === run) Pipeline.stop(app) }   // 그 사이 다시 시작한 변환은 멈추지 않는다
    }

    /** 멈춘 쪽의 상태. 한 번도 바꾸지 않은 PDF 쪽을 사용자가 멈췄으면 실패가 아니라 넣었을 때의 모습(보고 필기하는 쪽)으로 돌아간다 */
    private fun halt(page: Page, why: String) {
        if (page.kept) {                                         // 다시 변환하기 전에 멈췄다: 전에 변환한 그대로
            page.kept = false
            if (page.onQuick && !page.scanReady) { page.onQuick = false; page.scanReady = true }   // 필기 자리도(빠른 스캔 자리에 둔 것은 그 스캔의 사본이었다)
            page.status = Page.STATUS_DONE
            page.message = "전에 변환한 그대로예요"
            page.turn = 0
        } else if (page.kind == Page.KIND_PDF && page.bg != Page.BG_VECTOR && !why.startsWith("너무 오래")) {
            page.status = Page.STATUS_SHEET
            page.message = "PDF ${page.pdfIndex + 1}쪽"
        } else {
            page.status = Page.STATUS_FAILED
            page.message = why
        }
    }

    /** 이 문서에서 변환 중이거나 기다리는 쪽을 모두 멈춘다. 기다리는 쪽부터(지금 쪽이 멈추자마자 다음 쪽이 시작되지 않게) */
    fun stopAll(ctx: Context, doc: Doc) {
        val busy = doc.pages.filter { it.status == Page.STATUS_QUEUED || it.status == Page.STATUS_RUNNING }
        for (p in busy.sortedBy { if (runs.containsKey(doc.id + "/" + it.id)) 1 else 0 }) stop(ctx, doc, p)
    }

    /** 대기 중인 쪽 수(문서 전체) */
    fun pending(): Int = synchronized(queued) { queued.size }

    /** 가장 먼저 줄을 선 쪽: (문서, 쪽) */
    fun first(): Pair<String, String>? = synchronized(queued) { queued.firstOrNull() }?.split("/")?.takeIf { it.size == 2 }?.let { it[0] to it[1] }
    private var resumed = false

    fun addListener(l: Listener) = synchronized(listeners) { listeners.add(l) }
    fun removeListener(l: Listener) = synchronized(listeners) { listeners.remove(l) }

    private fun notify(doc: Doc, page: Page) {
        val ls = synchronized(listeners) { listeners.toList() }
        main.post { ls.forEach { it.onPageChanged(doc.id, page.id) } }
    }

    /** 앱을 열 때 한 번: 지난번에 끝나지 않은 쪽을 다시 대기열에 넣는다. */
    fun resume(ctx: Context) {
        if (resumed) return
        resumed = true
        // 업데이트를 설치하면 변환하던 앱이 꺼진다. 그건 멈춘 것이 아니므로 새 버전으로 처음 켰을 때는 세지 않는다
        val pref = ctx.getSharedPreferences("engine", Context.MODE_PRIVATE)
        val code = Updater.installed(ctx)
        val updated = pref.getInt("version", 0) != code
        if (updated) pref.edit().putInt("version", code).putInt("quick_bad", 0).apply()
        // 바로 스캔을 하다 앱이 꺼졌다면 표시가 남아 있다. 거듭되면 이 기기에서는 바로 스캔을 쓰지 않는다(변환 때 나오는 스캔으로 본다)
        val left = quickMark(ctx)
        if (left.exists()) {
            left.delete()
            if (!updated) pref.edit().putInt("quick_bad", pref.getInt("quick_bad", 0) + 1).apply()
        }
        // 변환하다 끊긴 쪽도 제 차례 그대로 이어 간다. 다만 두 번째로 끊긴 것이면 아래에서 그만둔다
        val rest = Store.all(ctx).sortedWith(compareBy({ d -> d.pages.filter { it.turn > 0 && it.status != Page.STATUS_FAILED }.minOfOrNull { it.turn } ?: Long.MAX_VALUE }, { it.created })).flatMap { d -> d.pages.map { d to it } }
        for ((d, p) in rest) {
            if (p.status != Page.STATUS_QUEUED && p.status != Page.STATUS_RUNNING) continue
            if (updated) { p.tries = 0; p.quickTried = false }
            // 변환하다 앱이 두 번 멈춘 쪽은 다시 돌리지 않는다(열 때마다 다시 멈추는 일을 막는다)
            if (p.tries >= 2) {
                p.status = Page.STATUS_FAILED
                p.message = "변환 중 앱이 멈춰 중단했어요. 쪽 메뉴의 '다시 변환'으로 다시 시도할 수 있어요"
                p.tries = 0
                Store.save(d)
                continue
            }
            enqueue(ctx, d, p, manual = false)
        }
    }

    // 빠른 스캔은 변환과 따로 돈다: 앞 장을 변환하는 동안에도 새 쪽의 스캔이 바로 나와 필기할 수 있다
    private val quickPool = Executors.newSingleThreadExecutor()
    private val quickJobs = java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.Future<*>>()

    /** 바로 스캔을 하는 동안만 있는 파일: 그림 처리 코드가 앱째 꺼뜨리면 남는다 */
    fun quickMark(ctx: Context) = File(ctx.filesDir, "quick_running.txt")

    private fun quick(app: Context, doc: Doc, page: Page) {
        if (page.kind != Page.KIND_PHOTO || page.scannable || page.quickTried) return
        val pref = app.getSharedPreferences("engine", Context.MODE_PRIVATE)
        if (pref.getInt("quick_bad", 0) >= 2) return
        val key = doc.id + "/" + page.id
        quickJobs[key] = quickPool.submit {
            page.quickTried = true          // 여기서 앱이 꺼지면 다음에 열 때 이 쪽의 바로 스캔은 건너뛴다(열 때마다 다시 꺼지던 것)
            Store.save(doc)
            try { quickMark(app).writeText("바로 스캔: ${doc.pages.indexOf(page) + 1}쪽 (사진 ${page.src(doc).length() / 1024}KB)") } catch (_: Exception) {}
            val wh = Pipeline.quickScan(app, page.src(doc), page.dir(doc), page.flat)
            quickMark(app).delete()
            sweep(doc, page)
            page.quickTried = false
            if (pref.getInt("quick_bad", 0) != 0) pref.edit().putInt("quick_bad", 0).apply()
            if (wh != null && wh.spread > 0 && !page.spreadAsked) page.spread = wh.spread   // 변환 차례가 오기 전에 알아야 한다
            if (wh != null) main.post {
                if (Store.get(app, doc.id)?.page(page.id) != null && !page.scanReady && !page.done) {
                    page.quickW = wh.w; page.quickH = wh.h; page.onQuick = true
                    // 펼친 책이면 차례가 오기 전에 바로 묻는다
                    if (page.status == Page.STATUS_QUEUED && page.spread > 0 && !page.spreadAsked && doc.splitAll != "keep") {
                        page.status = Page.STATUS_ASK
                        page.message = "두 쪽으로 나눌지 알려 주세요"
                    }
                    Store.save(doc)
                    notify(doc, page)
                }
            }
        }
    }

    // 기다리는 변환 일. 일꾼은 차례가 올 때마다 여기서 가장 앞선 것을 고른다(1062): 먼저 시작한 문서가 먼저, 문서 안에서는 쪽 차례대로.
    // 멈췄다 다시 변환한 쪽, 두 쪽으로 나눈 쪽도 제 문서의 제자리로 돌아간다(줄 끝에 서거나 남의 문서 앞으로 끼어들지 않는다)
    private class Wait(val doc: Doc, val page: Page, val job: (Run) -> Unit)
    private val order = ArrayList<Wait>()
    private val again = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()      // 멈추는 중에 다시 변환을 누른 쪽

    private val first = compareBy<Wait>({ it.page.turn }, { it.doc.created }, { it.doc.id }, { it.doc.pages.indexOf(it.page) })
    private var crew = -1
    @Volatile private var camera = false

    /** 스캔 카메라가 열려 있는 동안은 일꾼 하나를 쉬게 한다: 종이 찾기와 미리보기가 버벅이지 않게 */
    fun shooting(ctx: Context, on: Boolean) {
        camera = on
        if (!on) pump(ctx.applicationContext)
    }

    /** 빈 일꾼에게 다음 쪽을 맡긴다. 여러 쪽을 함께 변환하는 것은 한 문서 안에서만: 먼저 시작한 문서가 반드시 먼저 끝나야 한다 */
    private fun pump(app: Context): Unit = synchronized(order) {
        if (crew < 0) crew = Crew.size(app)
        while (runs.size < maxOf(1, if (camera) crew - 1 else crew)) {
            val w = order.minWithOrNull(first)
            if (w == null) {
                if (runs.isEmpty()) Chip.rest(app)             // 모두 끝났다
                return
            }
            if (runs.isNotEmpty() && runs.values.none { it.doc.id == w.doc.id }) return
            order.remove(w)
            val run = Run(w.doc, if (crew == 0) -1 else (0 until crew).first { n -> runs.values.none { it.lane == n } })
            val key = w.doc.id + "/" + w.page.id
            runs[key] = run
            worker.execute {
                try { w.job(run) } finally {
                    runs.remove(key, run)
                    pump(app)
                }
            }
        }
    }

    /** 여럿을 함께 돌리다 일꾼이 꺼졌으면 메모리가 모자란 것이다: 함께 도는 수를 하나 줄이고, 자리가 날 때까지 기다린다(바로 다시 하면 번갈아 꺼지며 헛돈다) */
    private fun spare(page: Page, doc: Doc, key: String, run: Run) {
        synchronized(order) {
            if (runs.size < 2) return
            crew = minOf(crew, runs.size - 1).coerceAtLeast(1)
            run.idle = true
        }
        page.message = "앞쪽이 끝나면 이어서 변환해요"
        notify(doc, page)
        try {
            while (!stopped.containsKey(key)) {
                synchronized(order) {
                    if (runs.values.count { it !== run && (!it.idle || it.lane < run.lane) } < crew) { run.idle = false; return }
                }
                run.news = System.currentTimeMillis(); run.start = run.news
                Thread.sleep(500)
            }
        } finally { run.idle = false }
    }

    /** 문서가 변환을 시작한 때를 쪽마다 적어 둔다. 아직 끝나지 않은 쪽이 있는 문서에 더한 쪽은 그 문서의 차례를 따른다 */
    private fun turn(doc: Doc, page: Page) {
        if (page.turn > 0) return
        val busy = doc.pages.filter { it !== page && it.turn > 0 && (it.status == Page.STATUS_QUEUED || it.status == Page.STATUS_RUNNING || it.status == Page.STATUS_ASK) }
        page.turn = busy.minOfOrNull { it.turn } ?: System.currentTimeMillis()
    }

    fun enqueue(ctx: Context, doc: Doc, page: Page, manual: Boolean = true) {
        val key = doc.id + "/" + page.id
        turn(doc, page)
        val (fresh, late) = synchronized(queued) {
            if (queued.add(key)) true to false
            else false to (runs.containsKey(key) && stopped.containsKey(key)).also { if (it) again.add(key) }
        }
        if (!fresh) {
            if (late) {       // 아직 멈추는 중이다: 다 멈추면 제 차례에 다시
                page.status = Page.STATUS_QUEUED
                page.message = "변환 대기 중"
                Store.save(doc)
                notify(doc, page)
                return
            }
            if (!runs.containsKey(key) && (stopped.remove(key) != null || page.status == Page.STATUS_ASK)) {   // 기다리다 멈춘 쪽, 나눌지 답한 쪽: 줄에는 아직 서 있다
                page.status = Page.STATUS_QUEUED
                page.message = "변환 대기 중"
                Store.save(doc)
                notify(doc, page)
            }
            return
        }
        stopped.remove(key)
        if (page.status == Page.STATUS_DONE && page.svg(doc).exists()) page.kept = true
        page.status = Page.STATUS_QUEUED
        page.message = "변환 대기 중"
        if (manual) page.tries = 0
        Store.save(doc)
        notify(doc, page)
        val app = ctx.applicationContext
        quick(app, doc, page)
        ConvertService.sync(app)   // 다른 앱으로 가도 변환이 이어지게(알림의 '변환 중')
        val job: (Run) -> Unit = job@{ run ->
            var held = false
            try {
                if (Store.get(app, doc.id)?.page(page.id) == null) return@job  // 그 사이 지워짐
                // 이 쪽의 빠른 스캔을 먼저 끝낸다(같은 사진 파일을 함께 만지지 않게)
                try { quickJobs.remove(key)?.get(30, java.util.concurrent.TimeUnit.SECONDS) } catch (_: Exception) {}
                // 펼친 책으로 보이면 먼저 묻는다. 답할 때까지 이 쪽은 줄에서 빼고 다음 쪽을 변환한다
                if (page.kind == Page.KIND_PHOTO && page.spread > 0 && !page.spreadAsked && !page.flat) {
                    if (doc.splitAll == "keep") page.spreadAsked = true
                    else {
                        held = true
                        page.status = Page.STATUS_ASK
                        page.message = "두 쪽으로 나눌지 알려 주세요"
                        return@job
                    }
                }
                if (stopped.containsKey(key)) { held = true; return@job }
                run.news = System.currentTimeMillis(); run.start = run.news
                watch(app, doc, page, key, run)
                page.status = Page.STATUS_RUNNING
                page.kept = false                                // 여기서부터는 전 결과 위에 쓴다
                page.message = "변환 시작"
                page.tries += 1
                Store.save(doc)
                CrashLog.context = "변환: ${doc.title} / 쪽 ${doc.pages.indexOf(page) + 1}"
                CrashLog.mark(app, CrashLog.context + " (사진 ${page.src(doc).length() / 1024}KB)")
                notify(doc, page)
                var last = 0L
                synchronized(progressMap) { progressMap[key] = Meter(Meter.load(app)) }
                val onLog: (String) -> Unit = { msg ->
                    run.news = System.currentTimeMillis()
                    if (!stopped.containsKey(key)) page.message = msg.trim().lines().firstOrNull() ?: ""
                    val now = System.currentTimeMillis()
                    if (now - last > 300) {
                        last = now
                        notify(doc, page)
                    }
                }
                val onProgress: (Float, String) -> Unit = { frac, label ->
                    run.news = System.currentTimeMillis()
                    synchronized(progressMap) { progressMap[key]?.news(frac.toDouble(), label) }
                    CrashLog.mark(app, CrashLog.context + " · 단계: $label")
                    last = System.currentTimeMillis()
                    notify(doc, page)
                }
                val onScan: (Int, Int) -> Unit = { w, h ->
                    page.widthPx = w; page.heightPx = h; page.scanReady = true
                    if (!stopped.containsKey(key)) page.message = "변환하는 동안 스캔에 필기할 수 있어요"
                    Store.save(doc)
                    notify(doc, page)
                }
                val flat = page.kind == Page.KIND_PDF || page.flat
                fun go() = if (run.lane < 0) Pipeline.runPage(app, page.src(doc), page.dir(doc), onLog, onProgress, onScan, noRectify = flat)
                    else Crew.run(app, run.lane, page.src(doc), page.dir(doc), onLog, onProgress, onScan, flat)
                var r = go()
                if (r.optBoolean("died") && !stopped.containsKey(key)) {           // 일꾼이 꺼졌다(메모리 부족, 그림 처리 오류): 새 일꾼으로 한 번만 더
                    note(page.dir(doc), "변환 일꾼이 꺼져 다시 시작함")
                    spare(page, doc, key, run)
                    run.news = System.currentTimeMillis(); run.start = run.news
                    if (!stopped.containsKey(key)) r = go()
                }
                synchronized(progressMap) { progressMap[key] }?.let { m -> r.put("stages", JSONObject(m.spent().mapValues { Math.round(it.value * 10) / 10.0 })) }      // 단계마다 걸린 시간(인식 자료에 함께)
                File(page.dir(doc), "log.txt").writeText(r.toString(1))
                if (r.optBoolean("ok") && page.svg(doc).exists()) {
                    val st = r.optJSONObject("stats") ?: JSONObject()
                    val px = st.optJSONArray("page_px")
                    page.widthPx = px?.optInt(0) ?: 0
                    page.heightPx = px?.optInt(1) ?: 0
                    page.seconds = st.optDouble("total_sec", 0.0)
                    page.textLines = st.optJSONObject("counts")?.optInt("text_lines") ?: 0
                    page.spread = st.optDouble("spread", 0.0).takeIf { !it.isNaN() } ?: 0.0
                    synchronized(progressMap) { progressMap[key] }?.let { Meter.save(app, it.learned()) }
                    page.status = Page.STATUS_DONE
                    if (page.kind == Page.KIND_PDF) page.bg = Page.BG_VECTOR   // 재구성한 PDF 쪽은 재구성 보기로
                    page.message = "다 됐어요. 글자 ${page.textLines}줄 (${"%.0f".format(page.seconds)}초)"
                    val linePx = st.optInt("median_text_px", 0)
                    if (st.optBoolean("low_resolution") && linePx > 0)
                        page.message += if (page.kind == Page.KIND_PDF) ". PDF 속 글자가 작아서 틀린 곳이 있을 수 있어요"
                            else ". 글자가 작게 찍혀 틀린 곳이 있을 수 있어요. 더 가까이서 찍거나 원본 화질 사진을 써 보세요"
                } else {
                    page.status = Page.STATUS_FAILED
                    page.message = FAILED
                    note(page.dir(doc), r.optString("error") + "\n" + r.optString("trace"))
                }
            } catch (e: Throwable) {
                page.status = Page.STATUS_FAILED
                page.message = FAILED
                note(page.dir(doc), android.util.Log.getStackTraceString(e))
            } finally {
                synchronized(progressMap) { progressMap.remove(key) }
                stopped[key]?.let { if (page.status != Page.STATUS_DONE) halt(page, it) }
                page.tries = 0
                if (runs.size <= 1) {
                    CrashLog.context = ""
                    CrashLog.mark(app, null)
                }
                if (page.status == Page.STATUS_DONE) page.turn = 0
                val redo = synchronized(queued) {
                    runs.remove(key, run)
                    queued.remove(key)
                    again.remove(key)
                }
                // 멈추는 중에(또는 줄에서 빠지는 바로 그때) 다시 변환을 누른 쪽: 제 차례에 다시 선다
                if ((redo || page.status == Page.STATUS_QUEUED) && page.status != Page.STATUS_DONE && Store.get(app, doc.id)?.page(page.id) != null) {
                    held = true
                    enqueue(app, doc, page)
                }
                if (Store.get(app, doc.id)?.page(page.id) != null) {
                    Store.save(doc)
                    if (!held) Outbox.add(app, doc, page)   // 인식 고치기용 자료(설정에서 끌 수 있음)
                }
                sweep(doc, page)
                notify(doc, page)
                main.post { ConvertService.sync(app) }
            }
        }
        synchronized(order) { order.add(Wait(doc, page, job)) }
        pump(app)
    }

    /** 백그라운드에서 일을 하고 결과를 메인 스레드로 돌려준다(내보내기 등). 변환과 같은 줄에 서지 않도록 따로 돈다. */
    private val side = Executors.newSingleThreadExecutor()
    fun <T> background(work: () -> T, done: (T) -> Unit) {
        side.execute {
            val r = try {
                work()
            } catch (e: Throwable) {  // 일하다 난 예외로 앱 전체가 멈추지 않게
                Log.e(TAG, "background failed", e)
                null
            }
            @Suppress("UNCHECKED_CAST")
            if (r != null) main.post { try { done(r as T) } catch (e: Throwable) { Log.e(TAG, "background done failed", e) } }
        }
    }
}
