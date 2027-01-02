package app.scanote

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import android.widget.EditText
import android.widget.LinearLayout
import java.io.File
import app.scanote.Ui.say

/**
 * 저장: 기기의 '문서/Scanote' 폴더(내 파일 → 내장 저장공간 → Documents → Scanote)에 정해진 이름으로 넣는다.
 * (앱 이름을 바꾸기 전 0.1.1001까지는 'Documents/Scan2SVG'에 저장했다. 그 파일은 그대로 남는다)
 * 형식은 셋뿐이다(사용자, 1060): JPG(변환본·스캔본·원본 사진 가운데 하나) · PDF · 문서(DOCX, 워드·한글·구글 독스에서 고친다).
 * 범위는 이 쪽·모든 쪽·고른 쪽(1063), PDF도 변환본과 스캔본 가운데 고른다(1063).
 *   이름_3쪽.jpg · 이름_3쪽.pdf · 이름_3쪽.docx · (모든 쪽) 이름.pdf · 이름.docx
 * 같은 이름이 이미 있으면 한 번 묻는다(덮어쓰기 / 둘 다 두기 / 취소).
 */
object Saver {
    const val FOLDER = "Scanote"
    const val WHERE = "내 파일 › Documents › Scanote"

    class Item(val src: File, val name: String, val mime: String)

    private val KINDS = listOf(
        Triple("jpg", R.drawable.ic_image, "JPG"),
        Triple("pdf", R.drawable.ic_picture_as_pdf, "PDF"),
        Triple("docx", R.drawable.ic_description, "문서"),
    )
    private val DESC = mapOf(
        "jpg" to "그림 한 장으로 저장해요. 어디서나 바로 보여요.",
        "pdf" to "인쇄하거나 제출할 때 좋아요. 글자를 검색하고 복사할 수 있어요.",
        "docx" to "워드·한글·구글 독스에서 글과 표를 고칠 수 있어요.",
    )
    private val LOOKS = listOf("rec" to "변환본", "scn" to "스캔본", "ori" to "원본 사진")
    const val DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    /** 저장 창: 이름·형식·범위를 고르고 저장하거나 공유한다. */
    fun dialog(a: Activity, doc: Doc, current: Int, beforeWork: () -> Unit = {}) {
        val ctx: Context = a
        val box = Ui.col(ctx).apply { setPadding(Ui.dpi(ctx, 20), Ui.dpi(ctx, 8), Ui.dpi(ctx, 20), 0) }
        val name = EditText(ctx).apply {
            setText(Store.fileName(doc.title).replace(" ", "_"))   // 언제나 이 문서의 이름(사진·PDF를 불러왔으면 그 파일 이름)
            hint = "파일 이름"
            isSingleLine = true
        }
        box.addView(name)
        var kind = Settings.saveKind(ctx)
        var look = "rec"
        var picked = listOf(current)
        val desc = Ui.text(ctx, "", 13f, Ui.DIM).apply { setPadding(0, Ui.dpi(ctx, 8), 0, Ui.dpi(ctx, 4)) }
        val tiles = Ui.row(ctx).apply { setPadding(0, Ui.dpi(ctx, 12), 0, 0) }
        val looks = Ui.row(ctx).apply { setPadding(0, Ui.dpi(ctx, 6), 0, 0) }
        val tv = mutableMapOf<String, LinearLayout>()
        val lv = mutableMapOf<String, android.widget.Button>()
        fun refresh() {
            for ((k, t) in tv) Ui.setTileOn(t, k == kind)
            for ((k, t) in lv) Ui.setActive(t, k == look)
            desc.text = DESC[kind]
            if (kind == "pdf" && look == "ori") { look = "rec"; refresh(); return }
            if (kind == "pdf" && look == "scn") desc.text = "스캔한 모습 그대로예요. 글자는 그림이라 고칠 수 없어요."
            looks.visibility = if (kind != "docx") android.view.View.VISIBLE else android.view.View.GONE
            lv["ori"]?.visibility = if (kind == "jpg") android.view.View.VISIBLE else android.view.View.GONE
        }
        for ((k, res, label) in KINDS) {
            val t = Ui.tile(ctx, res, label, k == kind) { kind = k; refresh() }
            tv[k] = t
            tiles.addView(t, LinearLayout.LayoutParams(0, Ui.dpi(ctx, 74), 1f).apply { marginEnd = Ui.dpi(ctx, 6) })
        }
        for ((k, label) in LOOKS) {
            val c = Ui.chip(ctx, label, k == look) { look = k; refresh() }
            lv[k] = c
            looks.addView(c, Ui.lp().apply { marginEnd = Ui.dpi(ctx, 6) })
        }
        box.addView(tiles); box.addView(desc); box.addView(looks)
        if (doc.pages.size > 1) {
            val scope = Ui.row(ctx).apply { setPadding(0, Ui.dpi(ctx, 10), 0, 0) }
            val cs = ArrayList<android.widget.Button>()
            fun on(k: Int) { for ((i, c) in cs.withIndex()) Ui.setActive(c, i == k) }
            cs += Ui.chip(ctx, "이 쪽", true) { picked = listOf(current); on(0) }
            cs += Ui.chip(ctx, "모든 쪽(${doc.pages.size})", false) { picked = doc.pages.indices.toList(); on(1) }
            cs += Ui.chip(ctx, "쪽 고르기", false) {
                PagePicker(a, doc, current) {}.choose(if (picked.size in 2 until doc.pages.size) picked else emptyList()) { l ->
                    picked = l; cs[2].text = "고른 ${l.size}쪽"; on(2)
                }
            }
            for (c in cs) scope.addView(c, Ui.lp().apply { marginEnd = Ui.dpi(ctx, 6) })
            box.addView(scope)
        }
        refresh()
        fun run(share: Boolean) = go(a, doc, picked, kind, look, clean(name.text.toString()), share, beforeWork)
        AlertDialog.Builder(ctx).setTitle("저장하기").setView(android.widget.ScrollView(ctx).apply { addView(box) })
            .setPositiveButton("저장") { _, _ -> run(false) }
            .setNeutralButton("공유") { _, _ -> run(true) }
            .setNegativeButton("취소", null).show()
    }

    /** 쪽이 많으면 몇째 쪽을 만드는 중인지 보여 준다 */
    private fun count(a: Activity, dlg: AlertDialog, s: String) {
        var last = 0L
        Pipeline.tell = Pipeline.Tell { i, n ->
            val t = android.os.SystemClock.uptimeMillis()
            if (n > 3 && (t - last > 150 || i == n)) { last = t; a.runOnUiThread { if (dlg.isShowing) dlg.setMessage(if (i < n) "$s ${n}쪽 중 ${i}쪽" else "$s 마무리") } }
        }
    }

    private fun clean(s: String) = Store.fileName(s.trim()).replace(" ", "_").ifEmpty { "scan" }

    /** 문서함에서 고른 묶음들을 PDF로: 각각 하나씩(merged=false) 또는 고른 순서대로 합쳐 하나로(merged=true).
     *  만든 뒤 '저장(문서/Scan2SVG)'과 '보내기' 중 고르게 한다. */
    fun exportDocs(a: Activity, docs: List<Doc>, merged: Boolean) {
        if (docs.isEmpty()) return
        val dlg = AlertDialog.Builder(a).say("PDF 만드는 중…").setCancelable(false).show()
        count(a, dlg, "PDF 만드는 중…")
        Engine.background({
            val dir = File(Pipeline.outDir(a), "export").apply { mkdirs(); listFiles()?.forEach { it.delete() } }
            val items = mutableListOf<Item>()
            val errs = mutableListOf<String>()
            val jobs = if (merged) listOf(docs) else docs.map { listOf(it) }
            for (group in jobs) {
                val name = if (group.size == 1) clean(group[0].title) + ".pdf" else clean(group[0].title) + "_외_${group.size - 1}개_합본.pdf"
                try {
                    val out = File(dir, name)
                    val r = Pipeline.exportPdfMulti(a, group.flatMap { d -> d.pages.map { d to it } }, out,
                        if (group.size == 1) group[0].title else group.joinToString(" + ") { it.title })
                    if (!r.optBoolean("ok")) throw RuntimeException(r.optString("error"))
                    items += Item(out, name, "application/pdf")
                } catch (e: Throwable) {
                    android.util.Log.e(Pipeline.TAG, "export failed: $name", e)
                    errs += name
                }
            }
            items to errs.joinToString("\n")
        }) { (items, err) ->
            Pipeline.tell = null
            dlg.dismiss()
            if (items.isEmpty()) {
                AlertDialog.Builder(a).setTitle("만들지 못했어요").say(err).setPositiveButton("닫기", null).show()
                return@background
            }
            AlertDialog.Builder(a).setTitle("PDF ${items.size}개를 만들었어요")
                .say(items.joinToString("\n") { it.name } + if (err.isNotEmpty()) "\n\n못 만든 것:\n$err" else "")
                .setPositiveButton("저장") { _, _ ->
                    if (Build.VERSION.SDK_INT < 29 &&
                        a.checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
                        a.requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), 77)
                        Ui.toast(a, "저장 권한을 허용한 뒤 다시 눌러 주세요")
                    } else saveAll(a, items)
                }
                .setNeutralButton("보내기") { _, _ -> shareAll(a, items) }
                .setNegativeButton("닫기", null).show()
        }
    }

    /** (종류, 파일 이름, 쪽 번호. -1이면 모든 쪽을 한 파일로) 목록 */
    private fun plan(doc: Doc, pages: List<Int>, kind: String, look: String, base: String): List<Triple<String, String, Int>> {
        val w = if (doc.pages.size >= 10) 2 else 1
        fun num(i: Int) = if (doc.pages.size == 1) base else "${base}_${(i + 1).toString().padStart(w, '0')}쪽"
        if (kind != "jpg") {
            val scan = kind == "pdf" && look == "scn"
            val ok = pages.filter { doc.pages.getOrNull(it)?.let { p -> usable(doc, p, scan) } == true }
            val tail = if (scan) "_스캔" else ""
            return when {
                ok.isEmpty() -> emptyList()
                pages.size == 1 -> listOf(Triple(if (scan) "pdfscan" else kind, "${num(ok[0])}$tail.$kind", ok[0]))
                else -> listOf(Triple(if (scan) "pdfscan" else kind, base + (if (pages.size < doc.pages.size) "_${span(ok)}" else "") + "$tail.$kind", -1))
            }
        }
        val tail = mapOf("rec" to "", "scn" to "_스캔", "ori" to "_원본")[look]
        return pages.filter { i ->
            val p = doc.pages.getOrNull(i) ?: return@filter false
            when (look) { "rec" -> p.done || p.isSheet; "scn" -> p.scannable; else -> p.src(doc).exists() }
        }.map { Triple(look, "${num(it)}$tail.jpg", it) }
    }

    private fun usable(doc: Doc, p: Page, scan: Boolean) = if (scan) p.isSheet || p.scannable && (p.scan(doc).exists() || p.viewScan(doc).exists()) else p.done || p.isSheet

    /** 고른 쪽들을 파일 이름에: 이어지면 1-12쪽, 띄엄띄엄이면 첫 쪽과 개수 */
    private fun span(ps: List<Int>) = when {
        ps.size == 1 -> "${ps[0] + 1}쪽"
        ps.last() - ps.first() == ps.size - 1 -> "${ps.first() + 1}-${ps.last() + 1}쪽"
        else -> "${ps.first() + 1}쪽_외_${ps.size - 1}쪽"
    }

    private fun go(a: Activity, doc: Doc, pages: List<Int>, kind: String, look: String, base: String, share: Boolean,
                   beforeWork: () -> Unit) {
        Settings.setSaveKind(a, kind)
        val plan = plan(doc, pages, kind, look, base)
        if (plan.isEmpty()) { Ui.toast(a, "아직 변환하지 않은 쪽이에요. 변환이 끝나면 저장할 수 있어요"); return }
        if (Build.VERSION.SDK_INT < 29 && !share &&
            a.checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
            a.requestPermissions(arrayOf(Manifest.permission.WRITE_EXTERNAL_STORAGE), 77)
            Ui.toast(a, "저장 권한을 허용한 뒤 다시 눌러 주세요"); return
        }
        beforeWork()
        val left = if (pages.size > 1 && look != "ori") pages.count { doc.pages.getOrNull(it)?.let { p -> !usable(doc, p, kind != "docx" && look == "scn") } == true } else 0
        val dlg = AlertDialog.Builder(a).say("파일 만드는 중…").setCancelable(false).show()
        count(a, dlg, "파일 만드는 중…")
        Engine.background({ build(a, doc, plan, pages) }) { (items, failed) ->
            Pipeline.tell = null
            dlg.dismiss()
            if (items.isEmpty()) {
                AlertDialog.Builder(a).setTitle("만들지 못했어요").say("잠시 뒤 다시 시도해 주세요. 계속 안 되면 이 쪽을 다시 변환해 보세요.")
                    .setPositiveButton("닫기", null).show()
                return@background
            }
            if (share) shareAll(a, items) else saveAll(a, items)
            if (failed > 0) Ui.toast(a, "${failed}개는 만들지 못했어요")
            else if (left > 0) Ui.toast(a, "아직 변환하지 못한 ${left}쪽은 빼고 만들었어요")
        }
    }

    /** 실제 파일들을 앱 폴더(out/export)에 만든다. 백그라운드에서. (만든 것, 못 만든 개수) */
    private fun build(a: Activity, doc: Doc, plan: List<Triple<String, String, Int>>, pages: List<Int>): Pair<List<Item>, Int> {
        val dir = File(Pipeline.outDir(a), "export").apply { mkdirs(); listFiles()?.forEach { it.delete() } }
        val items = mutableListOf<Item>()
        var failed = 0
        for ((kind, name, i) in plan) {
            try {
                val out = File(dir, name)
                val ps = if (i >= 0) listOf(doc.pages[i]) else pages.mapNotNull { doc.pages.getOrNull(it) }.filter { usable(doc, it, kind == "pdfscan") }
                when (kind) {
                    "ori" -> { doc.pages[i].src(doc).copyTo(out, true); items += Item(out, name, "image/jpeg") }
                    "scn" -> { doc.pages[i].let { q -> if (q.scan(doc).exists()) q.scan(doc) else q.viewScan(doc) }.copyTo(out, true); items += Item(out, name, "image/jpeg") }
                    "rec" -> {
                        val tmp = File(dir, ".page_$i.pdf")
                        val r = Pipeline.exportPdf(a, doc, ps, tmp, forceVector = true)
                        if (!r.optBoolean("ok")) throw RuntimeException(r.optString("error"))
                        renderJpg(tmp, out, if (ps[0].widthPx > 0) ps[0].widthPx.coerceIn(1600, 3000) else 2000)
                        tmp.delete()
                        items += Item(out, name, "image/jpeg")
                    }
                    "pdf", "pdfscan" -> {
                        val r = if (kind == "pdf") Pipeline.exportPdf(a, doc, ps, out, forceVector = true) else Pipeline.exportScans(a, doc, ps, out)
                        if (!r.optBoolean("ok")) throw RuntimeException(r.optString("error"))
                        items += Item(out, name, "application/pdf")
                    }
                    "docx" -> {
                        val r = Pipeline.exportDocx(a, doc, ps, out)
                        if (!r.optBoolean("ok")) throw RuntimeException(r.optString("error"))
                        items += Item(out, name, DOCX)
                    }
                }
            } catch (e: Throwable) {
                android.util.Log.e(Pipeline.TAG, "save failed: $name", e)
                failed++
            }
        }
        return items to failed
    }

    /** 쪽 폴더(들)의 파일을 zip 하나로(편집 원본 .pkl은 크고 기기 밖에선 안 써서 뺀다) + 마지막 파이썬 멈춤 기록.
     *  dirs: (zip 안 앞머리 "01쪽/" 또는 "", 쪽 폴더). trace/(기기 OCR 원자료)도 함께 들어간다 */
    fun zipDiag(ctx: Context, dirs: List<Pair<String, File>>, out: File, skip: Set<String> = emptySet()) {
        java.util.zip.ZipOutputStream(out.outputStream().buffered()).use { z ->
            fun add(f: File, entry: String) {
                z.putNextEntry(java.util.zip.ZipEntry(entry))
                f.inputStream().use { it.copyTo(z) }
                z.closeEntry()
            }
            for ((prefix, pageDir) in dirs) {
                if (!pageDir.isDirectory) continue
                pageDir.walkTopDown().filter { it.isFile && !it.name.endsWith(".pkl") && it.name !in skip }.forEach {
                    add(it, prefix + it.relativeTo(pageDir).invariantSeparatorsPath)
                }
            }
            val fault = File(File(ctx.cacheDir, "scan2svg"), "py_fault.txt")
            if (fault.isFile && fault.length() > 0) add(fault, "py_fault.txt")
            z.putNextEntry(java.util.zip.ZipEntry("app_info.txt"))
            val pi = ctx.packageManager.getPackageInfo(ctx.packageName, 0)
            z.write(("앱 ${pi.versionName}\n" +
                "기기 ${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})\n" +
                "메모리 페이지 ${android.system.Os.sysconf(android.system.OsConstants._SC_PAGESIZE)} B\n" + Chip.report(ctx)).toByteArray())
            z.closeEntry()
        }
    }

    /** PDF 첫 쪽을 JPG로 */
    fun renderJpg(pdf: File, out: File, width: Int) {
        ParcelFileDescriptor.open(pdf, ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
            PdfRenderer(fd).use { r ->
                r.openPage(0).use { pg ->
                    val h = (width.toFloat() * pg.height / pg.width).toInt()
                    val b = Bitmap.createBitmap(width, h, Bitmap.Config.ARGB_8888)
                    b.eraseColor(Color.WHITE)
                    pg.render(b, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT)
                    out.outputStream().use { b.compress(Bitmap.CompressFormat.JPEG, 93, it) }
                    b.recycle()
                }
            }
        }
    }

    private fun shareAll(a: Activity, items: List<Item>) {
        val uris = ArrayList(items.map { Ui.uriFor(a, it.src) })
        val mime = items.map { it.mime }.distinct().singleOrNull() ?: "*/*"
        val i = if (uris.size == 1) Intent(Intent.ACTION_SEND).setType(mime).putExtra(Intent.EXTRA_STREAM, uris[0])
        else Intent(Intent.ACTION_SEND_MULTIPLE).setType(mime).putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
        a.startActivity(Intent.createChooser(i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), "보내기"))
    }

    // ───────────── 앱 폴더에 쓰기 ─────────────

    private fun saveAll(a: Activity, items: List<Item>) {
        val dup = items.filter { exists(a, it.name) }
        if (dup.isEmpty()) { write(a, items, overwrite = false); return }
        AlertDialog.Builder(a).setTitle("같은 이름의 파일이 있어요")
            .say(dup.take(5).joinToString("\n") { it.name } + (if (dup.size > 5) "\n… 모두 ${dup.size}개" else "") +
                "\n\n덮어쓸까요, 아니면 새 이름(… (2))으로 둘 다 둘까요?")
            .setPositiveButton("덮어쓰기") { _, _ -> write(a, items, overwrite = true) }
            .setNeutralButton("둘 다 두기") { _, _ -> write(a, items, overwrite = false) }
            .setNegativeButton("취소", null).show()
    }

    private fun write(a: Activity, items: List<Item>, overwrite: Boolean) {
        var ok = 0
        val errs = mutableListOf<String>()
        for (it in items) {
            try {
                val name = if (overwrite || !exists(a, it.name)) it.name else freeName(a, it.name)
                if (Build.VERSION.SDK_INT >= 29) writeQ(a, it, name, overwrite) else writeLegacy(it, name)
                ok++
            } catch (e: Exception) {
                android.util.Log.e(Pipeline.TAG, "write failed: ${it.name}", e)
                errs += it.name
            }
        }
        val msg = "${ok}개를 저장했어요. $WHERE" + if (errs.isNotEmpty()) "\n저장하지 못한 것: " + errs.joinToString(", ") else ""
        Ui.toast(a, msg)
    }

    private fun legacyDir() = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOCUMENTS), FOLDER)

    private fun findQ(ctx: Context, name: String): Uri? {
        if (Build.VERSION.SDK_INT < 29) return null
        val col = MediaStore.Files.getContentUri("external")
        ctx.contentResolver.query(col, arrayOf(MediaStore.MediaColumns._ID),
            "${MediaStore.MediaColumns.RELATIVE_PATH}=? AND ${MediaStore.MediaColumns.DISPLAY_NAME}=?",
            arrayOf("${Environment.DIRECTORY_DOCUMENTS}/$FOLDER/", name), null)?.use { c ->
            if (c.moveToFirst()) return android.content.ContentUris.withAppendedId(col, c.getLong(0))
        }
        return null
    }

    private fun exists(ctx: Context, name: String): Boolean =
        if (Build.VERSION.SDK_INT >= 29) findQ(ctx, name) != null else File(legacyDir(), name).exists()

    private fun freeName(ctx: Context, name: String): String {
        val dot = name.lastIndexOf('.')
        val stem = if (dot > 0) name.substring(0, dot) else name
        val ext = if (dot > 0) name.substring(dot) else ""
        for (k in 2..999) {
            val n = "$stem ($k)$ext"
            if (!exists(ctx, n)) return n
        }
        return "${stem}_${System.currentTimeMillis()}$ext"
    }

    private fun writeQ(ctx: Context, it: Item, name: String, overwrite: Boolean) {
        val cr = ctx.contentResolver
        val old = if (overwrite) findQ(ctx, name) else null
        val uri = old ?: cr.insert(MediaStore.Files.getContentUri("external"), ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, it.mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_DOCUMENTS}/$FOLDER/")
        }) ?: throw RuntimeException("저장 자리를 만들지 못했어요")
        cr.openOutputStream(uri, "wt")!!.use { o -> it.src.inputStream().use { i -> i.copyTo(o) } }
    }

    private fun writeLegacy(it: Item, name: String) {
        val d = legacyDir().apply { mkdirs() }
        it.src.copyTo(File(d, name), overwrite = true)
    }
}
