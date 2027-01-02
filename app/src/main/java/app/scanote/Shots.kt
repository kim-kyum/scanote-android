package app.scanote

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import java.io.File

/** 찍은 사진을 문서의 쪽으로 넣는 일. 카메라 화면이 열려 있는 동안에도 한 장 찍을 때마다 바로 넣어 변환을 시작한다(1065) */
object Shots {
    /** 사진 한 장과 함께 찍힌 것들(이어 찍은 장·종이 사각형·초점)을 새 쪽으로 옮기고 변환 줄에 세운다 */
    fun add(ctx: Context, doc: Doc, f: File): Page {
        shrink(f)
        val p = Store.addPage(doc, f)
        // 무음 찍기의 이어 찍은 장들(대표_b1.jpg …) → 쪽 폴더의 burst_1.jpg …(엔진이 겹쳐 잡음을 줄인다)
        // (손실 없는 원본 대표_bK.yuv → burst_K.yuv. 엔진이 합친 뒤 merged.jpg 하나만 남기고 지운다)
        for (k in 0..31) for (ext in arrayOf("yuv", "jpg")) {
            val b = File(f.parentFile, f.nameWithoutExtension + "_b$k.$ext")
            if (!b.exists()) continue
            val dst = File(p.dir(doc), "burst_$k.$ext")
            if (!b.renameTo(dst)) { b.copyTo(dst, overwrite = true); b.delete() }
        }
        // 카메라 화면에 보였던 종이 사각형 → quad.txt(엔진이 이 사각형대로 자르는 것을 바탕으로 삼는다),
        // 초점을 두 군데 맞춰 찍었으면 둘째 초점의 첫 장 번호 → focus.txt
        for (n in arrayOf("quad", "focus")) File(f.parentFile, f.nameWithoutExtension + "_$n.txt").let {
            if (it.exists()) { it.copyTo(File(p.dir(doc), "$n.txt"), overwrite = true); it.delete() }
        }
        Engine.enqueue(ctx, doc, p)
        f.delete()
        return p
    }

    /** 기본 카메라가 5천만·2억 화소로 찍어 준 사진은 천이백만 화소쯤으로: 그 이상은 글자가 더 또렷해지지 않는데 메모리만 수백 MB를 쓴다 */
    fun shrink(f: File) {
        try {
            val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(f.path, o)
            val n = o.outWidth.toLong() * o.outHeight
            if (n < 30_000_000L) return
            var s = 2
            while (n / (s * s) > 30_000_000L) s *= 2
            val b = BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply { inSampleSize = s }) ?: return
            val old = ExifInterface(f.path)
            val t = File(f.parentFile, f.name + ".small")
            t.outputStream().use { b.compress(Bitmap.CompressFormat.JPEG, 97, it) }
            b.recycle()
            ExifInterface(t.path).apply {
                for (k in arrayOf(ExifInterface.TAG_ORIENTATION, ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM)) old.getAttribute(k)?.let { setAttribute(k, it) }
                saveAttributes()
            }
            if (!t.renameTo(f)) t.delete()
        } catch (_: Throwable) {}
    }
}
