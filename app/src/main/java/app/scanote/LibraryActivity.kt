package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.BaseAdapter
import android.widget.EditText
import android.widget.ListView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.FrameLayout
import android.widget.TextView
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import app.scanote.Ui.say

/** 첫 화면: 문서함. 새로 찍기·가져오기, 문서 카드 바둑판. */
class LibraryActivity : Activity(), Engine.Listener {
    private lateinit var list: ListView
    private lateinit var net: NetView
    private lateinit var headBox: LinearLayout
    private lateinit var empty: View
    private lateinit var section: LinearLayout
    private var cols = 3
    private lateinit var updBar: LinearLayout
    private lateinit var updText: TextView
    private lateinit var updBtn: android.widget.Button
    private val adapter = DocAdapter()
    private val thumbs = HashMap<String, Bitmap?>()
    private val thumbInk = HashMap<String, Long>()
    private val thumbPool = Executors.newSingleThreadExecutor()
    private var byName = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Ui.applyTheme(this)
        window.statusBarColor = Ui.BG
        window.navigationBarColor = Ui.BG
        byName = getPreferences(MODE_PRIVATE).getBoolean("byName", false)
        buildUi()

        CrashLog.showIfAny(this)
        Engine.resume(this)
        Outbox.kick(this)
        handleShare(intent)
        // 알림 허용(안드로이드 13부터): 다른 앱을 쓰는 동안 '변환 중 n쪽 남음'을 보여 주려고 한 번만 묻는다(거절해도 변환은 이어진다)
        if (android.os.Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED &&
            !getPreferences(MODE_PRIVATE).getBoolean("asked_notif", false)) {
            getPreferences(MODE_PRIVATE).edit().putBoolean("asked_notif", true).apply()
            requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 88)
        }
    }

    private fun narrow() = resources.configuration.screenWidthDp < 600

    /**
     * 화면 짜기: 바탕 그물 위에 [머리(이름·설정) → 로고 그림 → 스캔하기 → 사진·PDF·빈 노트 → 문서]가 한 줄로 이어져 함께 밀린다.
     * 넓은 화면은 로고 그림 옆에 단추를 둔다. 문서를 꾹 누르면 아래에 막대가 떠오른다.
     */
    private fun buildUi() {
        val ctx = this
        val nar = narrow()
        val pad = Ui.dpi(ctx, if (nar) 20 else 36)
        val frame = FrameLayout(ctx).apply { setBackgroundColor(Ui.BG) }
        net = NetView(ctx, 11)
        frame.addView(net, FrameLayout.LayoutParams(-1, -1))

        headBox = Ui.col(ctx).apply { setPadding(pad, Ui.dpi(ctx, 10), pad, 0) }
        val head = Ui.row(ctx)
        head.addView(Ui.text(ctx, "Scanote", if (nar) 23f else 26f, bold = true), Ui.lp(0, -2, 1f))
        head.addView(Ui.icon(ctx, R.drawable.ic_settings, "설정") { SettingsActivity.show(this) }.apply {
            translationX = Ui.dp(ctx, 10f)      // 아이콘 그림이 오른쪽 끝선에 맞게
        })
        headBox.addView(head)

        // 새 버전이 있을 때만 보인다(Updater)
        updText = Ui.text(ctx, "", 14f)
        updBtn = Ui.button(ctx, "업데이트", 0) { Updater.start(this) }
        updBar = Ui.row(ctx).apply {
            setPadding(0, Ui.dpi(ctx, 6), 0, Ui.dpi(ctx, 4))
            addView(updText, Ui.lp(0, -2, 1f))
            addView(updBtn)
        }
        headBox.addView(updBar, Ui.lp(-1, -2))
        showUpdate()

        val hero = ImageView(ctx).apply {
            setImageResource(R.drawable.hero)
            scaleType = ImageView.ScaleType.FIT_CENTER
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        val scan = Ui.press(Ui.row(ctx, Gravity.CENTER)).apply {
            background = Ui.FoldBox(Ui.ACCENT, Ui.dp(ctx, 18f), Ui.FOLD)
            addView(ImageView(ctx).apply {
                setImageResource(R.drawable.ic_photo_camera)
                imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON_ACCENT)
            }, LinearLayout.LayoutParams(Ui.dpi(ctx, 26), Ui.dpi(ctx, 26)).apply { marginEnd = Ui.dpi(ctx, 11) })
            addView(Ui.text(ctx, "스캔하기", 20f, Ui.ON_ACCENT, bold = true))
            contentDescription = "스캔하기"
            setOnClickListener { newDoc(DocActivity.START_CAMERA) }
        }
        val links = Ui.row(ctx)
        for ((res, label, start) in listOf(Triple(R.drawable.ic_photo_library, "사진", DocActivity.START_IMPORT),
                Triple(R.drawable.ic_picture_as_pdf, "PDF", DocActivity.START_PDF),
                Triple(R.drawable.ic_stylus, "빈 노트", DocActivity.START_NOTE)))
            links.addView(Ui.press(Ui.row(ctx, Gravity.CENTER)).apply {
                addView(ImageView(ctx).apply { setImageResource(res); imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON) },
                    LinearLayout.LayoutParams(Ui.dpi(ctx, 21), Ui.dpi(ctx, 21)).apply { marginEnd = Ui.dpi(ctx, 7) })
                addView(Ui.text(ctx, label, 15f, bold = true))
                contentDescription = label
                setOnClickListener { newDoc(start) }
            }, LinearLayout.LayoutParams(0, Ui.dpi(ctx, 52), 1f))
        if (nar) {
            // 짧은 화면(폴드 바깥 화면을 눕혔을 때 등)에서는 그림을 줄인다
            val hh = (resources.configuration.screenHeightDp * 0.32f).toInt().coerceIn(120, 236)
            headBox.addView(hero, Ui.lp(-1, Ui.dpi(ctx, hh)).apply { topMargin = Ui.dpi(ctx, 6); bottomMargin = Ui.dpi(ctx, 6) })
            headBox.addView(scan, Ui.lp(-1, Ui.dpi(ctx, 62)))
            headBox.addView(links, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(ctx, 4) })
        } else {
            val r = Ui.row(ctx)
            r.addView(hero, LinearLayout.LayoutParams(0, Ui.dpi(ctx, 236), 1f))
            r.addView(Ui.col(ctx).apply {
                addView(scan, Ui.lp(-1, Ui.dpi(ctx, 68)))
                addView(links, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(ctx, 8) })
            }, LinearLayout.LayoutParams(0, -2, 1f).apply { marginStart = Ui.dpi(ctx, 24) })
            headBox.addView(r, Ui.lp(-1, -2))
        }

        // 문서 제목 줄: 정렬은 글자로만
        section = Ui.row(ctx).apply {
            setPadding(0, Ui.dpi(ctx, 16), 0, Ui.dpi(ctx, 10))
            addView(Ui.text(ctx, "문서", 18f, bold = true), Ui.lp(0, -2, 1f))
            val tabs = listOf("최근 순", "이름 순").map { Ui.text(ctx, it, 14f) }
            fun mark() = tabs.forEachIndexed { k, v ->
                val on = byName == (k == 1)
                v.setTextColor(if (on) Ui.ON else Ui.DIM)
                v.typeface = if (on) android.graphics.Typeface.DEFAULT_BOLD else android.graphics.Typeface.DEFAULT
                v.isSelected = on
            }
            tabs.forEachIndexed { k, v ->
                v.setPadding(Ui.dpi(ctx, 8), Ui.dpi(ctx, 6), if (k == 1) 0 else Ui.dpi(ctx, 8), Ui.dpi(ctx, 6))
                v.setOnClickListener {
                    byName = k == 1
                    getPreferences(MODE_PRIVATE).edit().putBoolean("byName", byName).apply()
                    mark(); refresh()
                }
                addView(v)
            }
            mark()
        }
        headBox.addView(section, Ui.lp(-1, -2))
        empty = Ui.col(ctx).apply {
            setPadding(0, Ui.dpi(ctx, 28), 0, 0)
            addView(Ui.text(ctx, "아직 문서가 없어요", 17f, bold = true))
            addView(Ui.text(ctx, "종이를 찍으면 글자와 도형으로 바꿔 여기에 모아 둬요.", 14f, Ui.DIM).apply { setPadding(0, Ui.dpi(ctx, 4), 0, Ui.dpi(ctx, 12)) })
            addView(Ui.button(ctx, "예시 시험지로 해 보기", 1) { newDoc(DocActivity.START_SAMPLE) }, Ui.lp())
        }
        headBox.addView(empty, Ui.lp(-1, -2))

        // 카드 줄: 화면 너비에 맞춰 칸 수를 정한다(폰 3칸)
        val wdp = resources.configuration.screenWidthDp
        cols = if (nar) (if (wdp < 330) 2 else 3) else ((wdp - 72 + 20) / (140 + 20)).coerceIn(4, 9)
        list = ListView(ctx).apply {
            divider = null
            selector = android.graphics.drawable.ColorDrawable(Color.TRANSPARENT)
            isVerticalScrollBarEnabled = false
            clipToPadding = false
            setPadding(0, 0, 0, Ui.dpi(ctx, 90))    // 떠 있는 고르기 막대에 마지막 줄이 가리지 않게
            addHeaderView(headBox, null, false)
            adapter = this@LibraryActivity.adapter
        }
        list.setOnScrollListener(object : android.widget.AbsListView.OnScrollListener {
            override fun onScrollStateChanged(v: android.widget.AbsListView?, s: Int) {}
            override fun onScroll(v: android.widget.AbsListView?, first: Int, n: Int, all: Int) = net.invalidate()
        })
        // 그물은 글자가 있는 자리에서 옅게. 그림 둘레와 문서가 끝난 아래쪽에서만 또렷하다
        // (그물은 제자리에 있고, 밀면 옅은 띠만 글자를 따라 움직인다)
        net.quiet = {
            val rows = (0 until list.childCount).map { list.getChildAt(it) }.filter { it !== headBox }
            val out = ArrayList<Pair<Float, Float>>()
            if (headBox.parent != null) {
                fun y(v: View): Float { val r = android.graphics.Rect(0, 0, v.width, v.height); headBox.offsetDescendantRectToMyCoords(v, r); return headBox.top + r.top.toFloat() }
                out += y(head) to y(head) + head.height
                val end = if (adapter.docs.isEmpty()) y(empty) + empty.height else rows.maxOfOrNull { it.bottom.toFloat() } ?: headBox.bottom.toFloat()
                out += y(links) to end
            } else rows.maxOfOrNull { it.bottom }?.let { out += 0f to it.toFloat() }
            out
        }
        frame.addView(list, FrameLayout.LayoutParams(-1, -1))

        // 고르기 막대: 문서를 꾹 누르면 아래에 떠오르고, 고른 개수에 따라 할 수 있는 일이 바뀐다
        selBar = Ui.row(ctx).apply {
            background = Ui.FoldBox(Ui.ACCENT, Ui.dp(ctx, 14f), Ui.FOLD)
            elevation = Ui.dp(ctx, 8f)
            setPadding(Ui.dpi(ctx, 4), Ui.dpi(ctx, 6), Ui.dpi(ctx, 20), Ui.dpi(ctx, 6))
        }
        selWrap = android.widget.HorizontalScrollView(ctx).apply {
            isHorizontalScrollBarEnabled = false
            clipToPadding = false
            val p = Ui.dpi(ctx, 14); setPadding(p, p, p, p)
            addView(selBar)
            visibility = View.GONE
        }
        frame.addView(selWrap, FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
            bottomMargin = Ui.dpi(ctx, 10)
        })
        setContentView(frame)
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        buildUi()   // 돌리거나 폴드를 펴면 칸 수와 새로 만들기 칸 모양이 바뀐다
        refresh(); updateSelBar()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleShare(intent)
    }

    private fun showUpdate() {
        val i = Updater.info
        updBar.visibility = if (i == null) View.GONE else View.VISIBLE
        if (i == null) return
        updText.text = "새 버전 ${i.code} (${i.size / 1_000_000}MB)"
        updBtn.text = Updater.label
        updBtn.isEnabled = Updater.percent < 0
    }

    override fun onResume() {
        super.onResume()
        Engine.addListener(this)
        refresh()
        Updater.onChange = { showUpdate() }
        showUpdate()
        Updater.resume(this)
    }

    override fun onPause() {
        super.onPause()
        Updater.onChange = null
        Engine.removeListener(this)
    }

    override fun onPageChanged(docId: String, pageId: String) {
        val d = Store.get(this, docId)
        if (d != null && d.pages.firstOrNull()?.id == pageId) thumbs.remove(docId)
        adapter.notifyDataSetChanged()
    }

    private fun refresh() {
        val all = Store.all(this)
        adapter.docs = if (byName) {
            val col = java.text.Collator.getInstance(Locale.KOREAN)
            all.sortedWith { a, b -> col.compare(a.title, b.title) }
        } else all
        selected.retainAll(adapter.docs.map { it.id }.toSet())
        adapter.notifyDataSetChanged()
        empty.visibility = if (all.isEmpty()) View.VISIBLE else View.GONE
        section.visibility = if (all.isEmpty()) View.GONE else View.VISIBLE
        list.post { net.invalidate() }    // 문서가 끝나는 자리가 바뀌었다
    }

    private fun newDoc(start: String) {
        // 시작 방법에 맞는 이름: 노트로 시작하면 '노트 …', PDF면 'PDF …'(불러온 뒤 파일 이름으로 바뀜)
        val kind = when (start) {
            DocActivity.START_NOTE -> "노트"; DocActivity.START_PDF -> "PDF"
            DocActivity.START_IMPORT -> "사진"; DocActivity.START_SAMPLE -> "예시"; else -> "스캔"
        }
        val d = Store.create(this, Store.autoTitle(kind))
        startActivity(Intent(this, DocActivity::class.java).putExtra(DocActivity.EXTRA_DOC, d.id).putExtra(DocActivity.EXTRA_START, start))
    }

    private fun openDoc(id: String) {
        startActivity(Intent(this, DocActivity::class.java).putExtra(DocActivity.EXTRA_DOC, id))
    }

    /** 다른 앱(갤러리 등)의 '공유'로 받은 사진 → 새 묶음 */
    private fun handleShare(i: Intent?) {
        if (i == null) return
        val uris = ArrayList<Uri>()
        when (i.action) {
            Intent.ACTION_SEND -> (i.getParcelableExtra<Uri>(Intent.EXTRA_STREAM))?.let { uris.add(it) }
            Intent.ACTION_SEND_MULTIPLE -> i.getParcelableArrayListExtra<Uri>(Intent.EXTRA_STREAM)?.let { uris.addAll(it) }
            else -> return
        }
        i.action = null
        if (uris.isEmpty()) return
        val d = Store.create(this)
        DocActivity.importUris(this, d, uris) { if (d.pages.isEmpty()) Store.delete(this, d) else if (!isDestroyed) openDoc(d.id) }
    }

    // ───────────── 고르기 ─────────────
    private lateinit var selBar: LinearLayout
    private lateinit var selWrap: View
    private val selected = LinkedHashSet<String>()   // 고른 순서 = 합칠 때의 순서

    private fun toggle(d: Doc) {
        if (!selected.remove(d.id)) selected.add(d.id)
        updateSelBar()
        adapter.notifyDataSetChanged()
    }

    private fun clearSel() {
        selected.clear(); updateSelBar(); adapter.notifyDataSetChanged()
    }

    @Deprecated("framework API")
    override fun onBackPressed() {
        if (selected.isNotEmpty()) clearSel() else @Suppress("DEPRECATION") super.onBackPressed()
    }

    private fun selDocs() = selected.mapNotNull { Store.get(this, it) }

    private fun updateSelBar() {
        selBar.removeAllViews()
        val docs = selDocs()
        if (docs.isEmpty()) { selWrap.visibility = View.GONE; return }
        selWrap.visibility = View.VISIBLE
        // 잉크색 막대 위라서 글자·아이콘은 바탕색으로
        selBar.addView(Ui.ink(Ui.icon(this, R.drawable.ic_close, "고르기 그만") { clearSel() }))
        selBar.addView(Ui.text(this, "${docs.size}개 고름", 15f, Ui.ON_ACCENT, bold = true).apply { setPadding(Ui.dpi(context, 4), 0, Ui.dpi(context, 14), 0) })
        fun chip(t: String, f: () -> Unit) = selBar.addView(Ui.button(this, t, 2) { f() }.apply {
            val danger = t == "삭제"
            val red = if (Ui.NIGHT) 0xFF9A2F24.toInt() else 0xFFF0B4A8.toInt()   // 잉크 막대 위에서 잘 보이는 빨강
            setTextColor(if (danger) red else Ui.ON_ACCENT)
            val ph = Ui.dpi(context, 11); val pv = Ui.dpi(context, 10); setPadding(ph, pv, ph, pv)
        }, Ui.lp())
        if (docs.size == 1) {
            val d = docs[0]
            chip("열기") { clearSel(); openDoc(d.id) }
            chip("PDF로") { Saver.exportDocs(this, docs, merged = false) }
            chip("이름") { rename(d) }
            chip("삭제") { confirmDelete(docs) }
        } else {
            chip("PDF 각각") { Saver.exportDocs(this, docs, merged = false) }
            chip("PDF 하나로 합치기") { Saver.exportDocs(this, docs, merged = true) }
            chip("삭제") { confirmDelete(docs) }
        }
        if (docs.size < adapter.docs.size) chip("모두 고르기") {
            adapter.docs.forEach { selected.add(it.id) }; updateSelBar(); adapter.notifyDataSetChanged()
        }
    }

    private fun confirmDelete(docs: List<Doc>) {
        val pages = docs.sumOf { it.pages.size }
        AlertDialog.Builder(this).setTitle(if (docs.size == 1) "'${docs[0].title}'을 지울까요?" else "문서 ${docs.size}개를 지울까요?")
            .say("쪽 ${pages}개와 필기가 모두 지워지고, 되살릴 수 없어요.")
            .setPositiveButton("삭제") { _, _ -> docs.forEach { Store.delete(this, it) }; selected.clear(); updateSelBar(); refresh() }
            .setNegativeButton("취소", null).show()
    }

    private fun rename(d: Doc) {
        val e = EditText(this).apply { setText(d.title); setSelection(text.length) }
        AlertDialog.Builder(this).setTitle("제목").setView(e)
            .setPositiveButton("확인") { _, _ ->
                d.title = e.text.toString().trim().ifEmpty { d.title }; Store.save(d); refresh(); updateSelBar()
            }.setNegativeButton("취소", null).show()
    }

    // ───────────── 목록 ─────────────
    /** 한 줄에 [cols]개씩. 카드는 귀퉁이가 접힌 종이 + 제목 + 날짜(또는 상태) */
    inner class DocAdapter : BaseAdapter() {
        var docs: List<Doc> = emptyList()
        override fun getCount() = (docs.size + cols - 1) / cols
        override fun getItem(p: Int) = docs[p * cols]
        override fun getItemId(p: Int) = p.toLong()
        override fun isEnabled(p: Int) = false

        override fun getView(p: Int, convert: View?, parent: ViewGroup): View {
            val ctx = this@LibraryActivity
            val pad = Ui.dpi(ctx, if (narrow()) 20 else 36); val gap = Ui.dpi(ctx, if (narrow()) 14 else 20)
            val cw = (parent.width - 2 * pad - gap * (cols - 1)) / cols
            val row = (convert as? LinearLayout)?.takeIf { it.childCount == cols } ?: Ui.row(ctx, Gravity.TOP).apply {
                setPadding(pad, 0, pad, Ui.dpi(ctx, 20))
                clipToPadding = false
                for (k in 0 until cols) addView(Card(ctx), LinearLayout.LayoutParams(cw, -2).apply { if (k > 0) marginStart = gap })
            }
            for (k in 0 until cols) {
                val c = row.getChildAt(k) as Card
                if (c.layoutParams.width != cw) c.layoutParams.width = cw
                val d = docs.getOrNull(p * cols + k)
                c.visibility = if (d == null) View.INVISIBLE else View.VISIBLE
                if (d != null) c.bind(d, cw) else { c.paper.layoutParams.height = 0 }
            }
            return row
        }
    }

    inner class Card(ctx: android.content.Context) : LinearLayout(ctx) {
        val paper = Paper(ctx)
        private val title = Ui.text(ctx, "", 14f, bold = true).apply {
            maxLines = 2; ellipsize = android.text.TextUtils.TruncateAt.END; setPadding(0, Ui.dpi(ctx, 9), 0, 0)
        }
        private val meta = Ui.text(ctx, "", 12f, Ui.DIM).apply { maxLines = 2; setPadding(0, Ui.dpi(ctx, 2), 0, 0) }

        init {
            orientation = VERTICAL
            addView(paper, LayoutParams(-1, 0)); addView(title); addView(meta)
        }

        fun bind(d: Doc, cw: Int) {
            val h = (cw * 1.34f).toInt()
            if (paper.layoutParams.height != h) { paper.layoutParams.height = h; paper.requestLayout() }
            title.text = d.title
            // 문서 전체 진행도: 끝난 쪽 + 변환 중인 쪽의 진행도
            val n = d.pages.size
            val busy = d.pages.count { it.status == Page.STATUS_QUEUED || it.status == Page.STATUS_RUNNING }
            val done = d.pages.count { it.status == Page.STATUS_DONE || it.status == Page.STATUS_FAILED }
            val run = d.pages.sumOf { (Engine.progress(d.id, it.id)?.first ?: 0f).toDouble() }
            val failed = d.pages.count { it.status == Page.STATUS_FAILED }
            val ask = d.pages.count { it.status == Page.STATUS_ASK }
            val day = SimpleDateFormat(if (isThisYear(d.created)) "M월 d일" else "yyyy.M.d", Locale.KOREA).format(Date(d.created))
            meta.text = when {
                failed > 0 && busy == 0 -> "${failed}쪽 실패"
                busy > 0 -> "${n}쪽 중 ${busy}쪽 변환 중"
                ask > 0 -> "나눌지 물어볼 쪽 $ask"
                n == 0 -> "아직 쪽이 없어요"
                else -> "${n}쪽, $day"
            }
            meta.setTextColor(if (failed > 0 && busy == 0) Ui.DANGER else Ui.DIM)
            paper.set(d.id in selected, if (busy > 0) ((done + run) / n).toFloat() else -1f)
            contentDescription = "${d.title}, ${meta.text}" + if (d.id in selected) ", 고름" else ""
            setOnClickListener { if (selected.isNotEmpty()) toggle(d) else openDoc(d.id) }
            setOnLongClickListener { toggle(d); true }
            tag = d.id
            val first = d.pages.firstOrNull()
            // 첫 쪽에 필기를 더하거나 지웠으면 그림을 다시 만든다
            val inkAt = first?.ink(d)?.lastModified() ?: 0L
            if (thumbs.containsKey(d.id) && thumbInk[d.id] == inkAt) { paper.bmp = thumbs[d.id]; return }
            paper.bmp = null
            if (first == null) return
            thumbInk[d.id] = inkAt
            thumbs[d.id] = null
            thumbPool.execute {
                val f = listOf(if (first.done) first.preview(d) else first.viewScan(d), first.preview(d), first.src(d)).firstOrNull { it.exists() }
                val small = f?.let { decodeSmall(it, 320) }
                val b = if (f == first.src(d)) small else Ink.onto(small, first.ink(d), first.inkW, first.inkH)
                runOnUiThread {
                    thumbs[d.id] = b
                    if (tag == d.id) paper.bmp = b
                }
            }
        }
    }

    /** 문서 그림: 귀퉁이가 접힌 흰 종이에 첫 쪽을 위에서부터 채운다. 고르면 잉크 테두리와 체크, 변환 중이면 아래에 가는 막대 */
    class Paper(ctx: android.content.Context) : View(ctx) {
        var bmp: Bitmap? = null
            set(v) { field = v; invalidate() }
        private var on = false
        private var frac = -1f
        private val p = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG or android.graphics.Paint.FILTER_BITMAP_FLAG)
        private val check = ctx.getDrawable(R.drawable.ic_check)!!.mutate()

        fun set(on: Boolean, frac: Float) { if (on != this.on || frac != this.frac) { this.on = on; this.frac = frac; invalidate() } }

        override fun onDraw(c: android.graphics.Canvas) {
            val w = width.toFloat(); val h = height.toFloat(); val u = Ui.dp(context, 1f)
            if (h <= 0) return
            val cut = 15 * u
            val path = Ui.foldPath(0f, 0f, w, h, cut)
            p.style = android.graphics.Paint.Style.FILL; p.color = Color.WHITE
            c.drawPath(path, p)
            c.save(); c.clipPath(path)
            bmp?.let { b ->
                val bh = b.height * w / b.width
                c.drawBitmap(b, null, android.graphics.RectF(0f, 0f, w, bh), p)
            }
            if (frac >= 0) {
                p.color = 0x331A1A1A; c.drawRect(0f, h - 4 * u, w, h, p)
                p.color = 0xFF1A1A1A.toInt(); c.drawRect(0f, h - 4 * u, w * frac, h, p)
            }
            c.restore()
            if (on) {
                p.style = android.graphics.Paint.Style.STROKE; p.strokeWidth = 3 * u; p.color = Ui.ACCENT
                c.drawPath(Ui.foldPath(1.5f * u, 1.5f * u, w - 1.5f * u, h - 1.5f * u, cut), p)
                p.style = android.graphics.Paint.Style.FILL
                val s = 28 * u
                c.drawPath(Ui.foldPath(w - s, 0f, w, s, 8 * u), p)
                check.setTint(Ui.ON_ACCENT); val k = (4 * u).toInt()
                check.setBounds((w - s).toInt() + k, k, w.toInt() - k, s.toInt() - k); check.draw(c)
            }
        }
    }

    private fun isThisYear(t: Long): Boolean {
        val c = java.util.Calendar.getInstance()
        val y = c.get(java.util.Calendar.YEAR)
        c.timeInMillis = t
        return c.get(java.util.Calendar.YEAR) == y
    }

    private fun decodeSmall(f: File, target: Int): Bitmap? {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(f.absolutePath, o)
        var s = 1
        while (maxOf(o.outWidth, o.outHeight) / s > target * 2) s *= 2
        // 찍은 사진은 돌리는 방향을 EXIF에만 적어 둔다(1052: 변환을 기다리는 동안 작은 그림이 90도 누워 보였다)
        return BitmapFactory.decodeFile(f.absolutePath, BitmapFactory.Options().apply { inSampleSize = s })?.let { PageView.rotateByExif(f, it) }
    }
}
