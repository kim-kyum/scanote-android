package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.graphics.Bitmap
import android.text.InputType
import android.util.LruCache
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.AbsListView
import android.widget.BaseAdapter
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.GridView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import java.util.concurrent.Executors

/** 쪽 모아 보기(1063, 사용자: "페이지 보고, 특정 페이지로 이동 가능하게 해줘"). 그림을 누르거나 쪽 번호를 적으면 그 쪽으로 간다 */
class PagePicker(private val a: Activity, private val doc: Doc, now: Int,
                 private val moved: (() -> Unit)? = null, private val go: (Int) -> Unit) {
    private val pool = Executors.newSingleThreadExecutor()
    private val kept = object : LruCache<String, Bitmap>(24 * 1024) { override fun sizeOf(k: String, b: Bitmap) = b.byteCount / 1024 }
    private lateinit var dlg: AlertDialog
    private val now = now
    private val nowId = doc.pages.getOrNull(now)?.id
    private var order: MutableList<Page>? = null        // 끌고 있는 동안의 차례
    private lateinit var grid: DragGrid
    private var many: java.util.TreeSet<Int>? = null        // 여러 쪽 고르기
    private var last = -1
    private var shown: List<Int>? = null        // 책갈피만 볼 때 그 쪽들
    private var note: TextView? = null

    /** 여러 쪽 고르기(1063, 사용자: "특정 페이지 묶어서 보내기"): 누르면 켜고 끈다. 길게 누르면 마지막으로 누른 쪽부터 거기까지 한 번에 */
    fun choose(first: List<Int>, done: (List<Int>) -> Unit) {
        many = java.util.TreeSet(first)
        show(done)
    }

    private fun marks() { note?.text = many!!.size.let { if (it == 0) "쪽 고르기" else "${it}쪽 골랐어요" } }

    fun show(done: ((List<Int>) -> Unit)? = null) {
        val n = doc.pages.size
        val dm = a.resources.displayMetrics
        val cols = (dm.widthPixels / dm.density / 130).toInt().coerceIn(3, 7)
        val cw = ((minOf(dm.widthPixels, Ui.dpi(a, 900)) - Ui.dpi(a, 80)) / cols)
        val num = EditText(a).apply {
            inputType = InputType.TYPE_CLASS_NUMBER; imeOptions = EditorInfo.IME_ACTION_GO
            hint = if (many == null) "쪽 번호" else "1-12"; textSize = 17f; setTextColor(Ui.ON); setHintTextColor(Ui.DIM)
            gravity = Gravity.CENTER; background = Ui.round(Ui.SURFACE2, Ui.dp(a, 12f)); setPadding(0, 0, 0, 0)
            if (many != null) keyListener = android.text.method.DigitsKeyListener.getInstance("0123456789-,~ ")
            filters = filters + android.text.InputFilter.LengthFilter(if (many == null) 4 else 24)
        }
        fun typed() {
            many?.let { m ->          // "1-12, 15"처럼
                val got = num.text.toString().replace('~', '-').split(',', ' ').filter { it.isNotBlank() }.flatMap { s ->
                    val q = s.split('-').mapNotNull { it.toIntOrNull() }
                    if (q.isEmpty()) emptyList() else (minOf(q.first(), q.last())..maxOf(q.first(), q.last())).toList()
                }.filter { it in 1..n }
                if (got.isEmpty()) { Ui.toast(a, "1-12처럼 적어 주세요"); return }
                m.addAll(got.map { it - 1 }); num.setText(""); marks()
                (grid.adapter as BaseAdapter).notifyDataSetChanged(); grid.setSelection(got.min() - 1)
                return
            }
            val k = num.text.toString().toIntOrNull() ?: return
            if (k in 1..n) pick(k - 1) else { num.setText(""); Ui.toast(a, "1부터 ${n}까지 적어 주세요") }
        }
        num.setOnEditorActionListener { _, _, _ -> typed(); true }
        val top = Ui.row(a, Gravity.CENTER_VERTICAL).apply {
            val head = Ui.text(a, "모두 ${n}쪽", 20f, bold = true)
            addView(head, Ui.lp(0, -2, 1f))
            if (many != null) { head.textSize = 17f; note = head; marks() }
            if (many == null && doc.pages.any { it.mark }) addView(Ui.icon(a, R.drawable.ic_bookmark, "책갈피 꽂은 쪽만", 44) { b ->
                shown = if (shown == null) doc.pages.indices.filter { doc.pages[it].mark } else null
                Ui.setActive(b, shown != null); (grid.adapter as BaseAdapter).notifyDataSetChanged()
            }, LinearLayout.LayoutParams(Ui.dpi(a, 44), Ui.dpi(a, 44)).apply { marginEnd = Ui.dpi(a, 8) })
            addView(num, LinearLayout.LayoutParams(Ui.dpi(a, 92), Ui.dpi(a, 44)).apply { marginEnd = Ui.dpi(a, 8) })
            addView(Ui.button(a, if (many == null) "이동" else "고르기", if (many == null) 0 else 2) { typed() }, LinearLayout.LayoutParams(-2, Ui.dpi(a, 44)))
            setPadding(Ui.dpi(a, 8), 0, Ui.dpi(a, 8), Ui.dpi(a, 12))
        }
        grid = DragGrid(a).apply {
            numColumns = cols; adapter = Pages(cw); selector = android.graphics.drawable.ColorDrawable(0)
            verticalSpacing = Ui.dpi(a, 10); isVerticalScrollBarEnabled = true; isFastScrollEnabled = n > 30
            setSelection(now)
            swap = { x, y -> order?.let { it.add(y, it.removeAt(x)) } }
            drop = { x, y ->
                order = null
                if (x < doc.pages.size && y < doc.pages.size) { doc.pages.add(y, doc.pages.removeAt(x)); Store.save(doc); moved?.invoke() }
                (adapter as BaseAdapter).notifyDataSetChanged()
            }
        }
        val box = Ui.col(a).apply {
            val q = Ui.dpi(a, 12); setPadding(q, Ui.dpi(a, 16), q, 0)
            addView(top)
            if (many == null && moved != null && n > 1) addView(Ui.text(a, "꾹 눌러 끌면 순서가 바뀌어요", 13f, Ui.DIM).apply { setPadding(Ui.dpi(a, 8), 0, 0, Ui.dpi(a, 8)) })
            val rows = (n + cols - 1) / cols
            val h = minOf(rows * (cw * 1.36f + Ui.dp(a, 34f)) + Ui.dp(a, 8f), dm.heightPixels * 0.62f).toInt()
            addView(grid, LinearLayout.LayoutParams(-1, h))
        }
        val b = AlertDialog.Builder(a).setView(box).setNegativeButton(if (many == null) "닫기" else "취소", null).setOnDismissListener { pool.shutdownNow() }
        if (done != null) b.setPositiveButton("확인") { _, _ -> if (many!!.isNotEmpty()) done(many!!.toList()) }
        dlg = b.show()
    }

    private fun pick(k: Int) { dlg.dismiss(); go(k) }

    private inner class Pages(private val cw: Int) : BaseAdapter() {
        private fun at(i: Int) = shown?.get(i) ?: i
        override fun getCount() = shown?.size ?: doc.pages.size
        private fun page(k: Int) = (order ?: doc.pages)[k]
        override fun getItem(k: Int): Any = page(at(k))
        override fun getItemId(k: Int) = at(k).toLong()

        override fun getView(i: Int, old: View?, parent: ViewGroup): View {
            val k = at(i)
            val cell = old as? LinearLayout ?: Ui.col(a).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                val f = FrameLayout(a).apply {
                    val q = Ui.dpi(a, 3); setPadding(q, q, q, q)
                    addView(ImageView(a).apply { scaleType = ImageView.ScaleType.CENTER_CROP; clipToOutline = true; background = Ui.round(Ui.SURFACE, Ui.dp(a, 8f)) }, FrameLayout.LayoutParams(-1, -1))
                    addView(ImageView(a).apply { setImageResource(R.drawable.ic_bookmark_on); imageTintList = android.content.res.ColorStateList.valueOf(Ui.KEY); contentDescription = "책갈피" }, FrameLayout.LayoutParams(Ui.dpi(a, 26), Ui.dpi(a, 26), Gravity.TOP or Gravity.END))
                }
                addView(f, LinearLayout.LayoutParams(cw - Ui.dpi(a, 10), (cw * 1.36f).toInt()))
                addView(Ui.text(a, "", 13f).apply { gravity = Gravity.CENTER; setPadding(0, Ui.dpi(a, 4), 0, 0) })
                layoutParams = AbsListView.LayoutParams(-1, -2)
            }
            val p = page(k)
            val here = p.id == nowId
            cell.alpha = if (i == grid.held) 0f else 1f
            val frame = cell.getChildAt(0) as FrameLayout
            val img = frame.getChildAt(0) as ImageView
            frame.getChildAt(1).visibility = if (p.mark) View.VISIBLE else View.GONE
            val m = many
            frame.background = if (if (m == null) here else k in m) Ui.round(0, Ui.dp(a, 10f), Ui.KEY, Ui.dpi(a, 2)) else Ui.round(0, Ui.dp(a, 10f), Ui.LINE, Ui.dpi(a, 1))
            (cell.getChildAt(1) as TextView).apply {
                text = "${k + 1}" + when (p.status) { Page.STATUS_RUNNING -> " 변환 중"; Page.STATUS_QUEUED -> " 대기"; Page.STATUS_FAILED -> " 멈춤"; else -> "" }
                setTextColor(if (if (m == null) here else k in m) Ui.KEY else if (p.status == Page.STATUS_FAILED) Ui.DANGER else Ui.DIM)
            }
            cell.contentDescription = "${k + 1}쪽"
            cell.setOnClickListener {
                if (m == null) { doc.pages.indexOfFirst { it.id == p.id }.let { if (it >= 0) pick(it) }; return@setOnClickListener }
                if (!m.remove(k)) m.add(k)
                last = k; marks(); notifyDataSetChanged()
            }
            cell.setOnLongClickListener {
                if (m == null) {
                    if (moved == null || shown != null || doc.pages.size < 2) return@setOnLongClickListener false
                    order = doc.pages.toMutableList()
                    return@setOnLongClickListener grid.lift(i, cell).also { if (!it) order = null }
                }
                val s = if (last < 0) k else last
                for (i in minOf(s, k)..maxOf(s, k)) m.add(i)
                last = k; marks(); notifyDataSetChanged(); true
            }
            cell.tag = p.id
            val b = kept.get(p.id)
            img.setImageBitmap(b)
            if (b == null && !pool.isShutdown) pool.execute {
                if (cell.tag != p.id) return@execute            // 빨리 넘기는 동안 지나간 쪽은 그리지 않는다
                val t = try { Thumbs.make(doc, p, 220) } catch (_: Throwable) { null } ?: return@execute
                a.runOnUiThread { kept.put(p.id, t); if (cell.tag == p.id) img.setImageBitmap(t) }
            }
            return cell
        }
    }
}
