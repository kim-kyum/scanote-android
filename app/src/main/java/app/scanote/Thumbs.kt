package app.scanote

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.os.ParcelFileDescriptor
import java.io.File

/**
 * 쪽의 작은 그림(문서함·쪽 띠). 변환이 끝난 쪽은 언제나 변환본(page.pdf, 고친 것까지)이고, 그 전에는 편 스캔, 그것도 없으면 찍은 사진이다(1063).
 * 백그라운드 스레드에서만 부른다.
 */
object Thumbs {
    /** 그림을 다시 만들어야 하는지 가리는 표: 상태·변환본·필기가 바뀌면 달라진다 */
    fun key(doc: Doc, p: Page) = "${p.id} ${p.stage} ${p.pdf(doc).lastModified()} ${p.ink(doc).lastModified()} ${p.paper}"

    fun make(doc: Doc, p: Page, width: Int): Bitmap? {
        val paper = if (p.kind == Page.KIND_NOTE && p.widthPx > 0) Bitmap.createBitmap(width, width * p.heightPx / p.widthPx, Bitmap.Config.ARGB_8888).also {
            it.eraseColor(Color.WHITE); val k = width.toFloat() / p.widthPx
            android.graphics.Canvas(it).apply { scale(k, k); Papers.draw(this, p.paper, p.widthPx.toFloat(), p.heightPx.toFloat(), 0.5f / k) }
        } else paper(doc, p, width)
        if (paper == null && p.kind != Page.KIND_NOTE) return null
        return if (p.done || p.scannable) Ink.onto(paper, p.ink(doc), p.inkW, p.inkH) else paper
    }

    private fun paper(doc: Doc, p: Page, width: Int): Bitmap? {
        if (p.done && p.pdf(doc).exists()) try { return render(p.pdf(doc), width) } catch (_: Throwable) {}
        if (p.kind == Page.KIND_PDF && !p.done && !p.scan(doc).exists()) try { doc.let { p.sourcePdf(it) }?.let { return render(it, width, p.pdfIndex) } } catch (_: Throwable) {}   // 빠른 스캔은 색 바탕을 허옇게 만든다
        val files = if (p.done) listOf(p.preview(doc), p.viewScan(doc), p.src(doc)) else listOf(p.viewScan(doc), p.src(doc))
        return try { files.firstOrNull { it.exists() }?.let { small(it, width) } } catch (_: Throwable) { null }
    }

    private fun render(f: File, width: Int, at: Int = 0): Bitmap = ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
        PdfRenderer(fd).use { r ->
            r.openPage(at).use { pg ->
                Bitmap.createBitmap(width, (width.toFloat() * pg.height / pg.width).toInt().coerceAtLeast(1), Bitmap.Config.ARGB_8888).also {
                    it.eraseColor(Color.WHITE)
                    pg.render(it, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
                }
            }
        }
    }

    private fun small(f: File, width: Int): Bitmap? {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(f.absolutePath, o)
        var s = 1
        while (minOf(o.outWidth, o.outHeight) / (s * 2) >= width) s *= 2
        // 찍은 사진은 돌리는 방향을 EXIF에만 적어 둔다(1052: 변환을 기다리는 동안 작은 그림이 90도 누워 보였다)
        return BitmapFactory.decodeFile(f.absolutePath, BitmapFactory.Options().apply { inSampleSize = s })?.let { PageView.rotateByExif(f, it) }
    }
}
