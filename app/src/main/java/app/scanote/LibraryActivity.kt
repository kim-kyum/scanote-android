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
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.FrameLayout
import android.widget.GridView
import android.widget.TextView
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/** 첫 화면: 문서함. 새로 찍기·가져오기, 문서 카드 바둑판. */
class LibraryActivity : Activity(), Engine.Listener {
    private lateinit var grid: GridView
    private lateinit var empty: TextView
    private lateinit var fontInfo: TextView
    private lateinit var countView: TextView
    private lateinit var sectionView: TextView
    private lateinit var updBar: LinearLayout
    private lateinit var updText: TextView
    private lateinit var updBtn: android.widget.Button
    private val adapter = DocAdapter()
    private val thumbs = HashMap<String, Bitmap?>()
    private val thumbPool = Executors.newSingleThreadExecutor()
    private var byName = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Ui.BG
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

    /** 화면 짜기: 머리(제목·정렬·글꼴·설정) → 새로 만들기 칸 → 문서 카드 바둑판, 고르면 아래에 떠 있는 막대 */
    private fun buildUi() {
        val ctx = this
        val nar = narrow()
        val pad = Ui.dpi(ctx, if (nar) 16 else 28)
        val frame = FrameLayout(ctx).apply { setBackgroundColor(Ui.BG) }
        val root = Ui.col(ctx).apply { setPadding(pad, Ui.dpi(ctx, 14), pad, 0) }

        val head = Ui.row(ctx)
        head.addView(Ui.text(ctx, "문서함", if (nar) 26f else 30f).apply { typeface = Ui.SERIF_BOLD })
        countView = Ui.text(ctx, "", 14f, Ui.DIM).apply { setPadding(Ui.dpi(ctx, 10), Ui.dpi(ctx, 8), 0, 0) }
        head.addView(countView, Ui.lp(0, -2, 1f))
        val sort = Ui.Seg(ctx, listOf(null to "최근 순", null to "이름 순"), 13f, 36) { i ->
            byName = i == 1
            getPreferences(MODE_PRIVATE).edit().putBoolean("byName", byName).apply()
            refresh()
        }.apply { set(if (byName) 1 else 0) }
        head.addView(sort, Ui.lp().apply { marginEnd = Ui.dpi(ctx, 8) })
        head.addView(Ui.icon(ctx, R.drawable.ic_font_download, "글꼴 추가(.ttf .otf)") { pickFonts() })
        head.addView(Ui.icon(ctx, R.drawable.ic_settings, "설정") { SettingsDialog.show(this) })
        root.addView(head)

        // 새 버전이 있을 때만 보인다(Updater)
        updText = Ui.text(ctx, "", 14f)
        updBtn = Ui.button(ctx, "업데이트", 0) { Updater.start(this) }
        updBar = Ui.row(ctx).apply {
            setPadding(Ui.dpi(ctx, 2), Ui.dpi(ctx, 8), 0, 0)
            addView(updText, Ui.lp(0, -2, 1f))
            addView(updBtn)
        }
        root.addView(updBar, Ui.lp(-1, -2))
        showUpdate()

        // 새로 만들기: 가장 많이 쓰는 '스캔'은 크게(잉크 칸), 나머지 넷은 옆에 작게
        val others = listOf(Triple(R.drawable.ic_photo_library, "사진에서" to "갤러리 사진 고르기", DocActivity.START_IMPORT),
            Triple(R.drawable.ic_picture_as_pdf, "PDF 열기" to "쪽마다 넣기", DocActivity.START_PDF),
            Triple(R.drawable.ic_add, "빈 노트" to "필기만 하기", DocActivity.START_NOTE),
            Triple(R.drawable.ic_science, "예시로 해 보기" to "가짜 시험지 사진", DocActivity.START_SAMPLE))
        val scan = Ui.row(ctx).apply {
            background = Ui.round(Ui.ACCENT, Ui.dp(ctx, 16f), Ui.ACCENT, Ui.dpi(ctx, 1))
            setPadding(Ui.dpi(ctx, 20), 0, Ui.dpi(ctx, 16), 0)
            addView(ImageView(ctx).apply {
                setImageResource(R.drawable.ic_photo_camera)
                imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON_ACCENT)
            }, LinearLayout.LayoutParams(Ui.dpi(ctx, if (nar) 36 else 48), Ui.dpi(ctx, if (nar) 36 else 48)))
            addView(Ui.col(ctx).apply {
                setPadding(Ui.dpi(ctx, 16), 0, 0, 0)
                addView(Ui.text(ctx, "스캔하기", if (nar) 18f else 21f, Ui.ON_ACCENT, bold = true))
                addView(Ui.text(ctx, "종이를 찍으면 글자·도형으로", 13f, Ui.ON_ACCENT).apply { alpha = 0.75f })
            })
            contentDescription = "스캔하기"
            setOnClickListener { newDoc(DocActivity.START_CAMERA) }
        }
        fun small(res: Int, t1: String, t2: String, start: String, withSub: Boolean) = Ui.col(ctx).apply {
            background = Ui.round(Ui.SURFACE2, Ui.dp(ctx, 16f), Ui.LINE, Ui.dpi(ctx, 1))
            gravity = if (withSub) Gravity.CENTER_VERTICAL else Gravity.CENTER
            setPadding(Ui.dpi(ctx, if (withSub) 16 else 6), Ui.dpi(ctx, 8), Ui.dpi(ctx, 6), Ui.dpi(ctx, 8))
            addView(ImageView(ctx).apply {
                setImageResource(res); imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON)
            }, LinearLayout.LayoutParams(Ui.dpi(ctx, 28), Ui.dpi(ctx, 28)).apply { bottomMargin = Ui.dpi(ctx, 6) })
            addView(Ui.text(ctx, t1, if (withSub) 15f else 12f, bold = withSub).apply { isSingleLine = true })
            if (withSub) addView(Ui.text(ctx, t2, 12f, Ui.DIM).apply { isSingleLine = true; ellipsize = android.text.TextUtils.TruncateAt.END })
            contentDescription = t1
            setOnClickListener { newDoc(start) }
        }
        val gap = Ui.dpi(ctx, 12)
        if (nar) {
            root.addView(scan, Ui.lp(-1, Ui.dpi(ctx, 76)).apply { topMargin = Ui.dpi(ctx, 14) })
            val r = Ui.row(ctx)
            for ((k, o) in others.withIndex()) r.addView(small(o.first, o.second.first.substringBefore(" "), "", o.third, false),
                LinearLayout.LayoutParams(0, Ui.dpi(ctx, 72), 1f).apply { if (k > 0) marginStart = Ui.dpi(ctx, 8) })
            root.addView(r, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(ctx, 8) })
        } else {
            val r = Ui.row(ctx)
            r.addView(scan, LinearLayout.LayoutParams(0, Ui.dpi(ctx, 104), 1.35f))
            for (o in others) r.addView(small(o.first, o.second.first, o.second.second, o.third, true),
                LinearLayout.LayoutParams(0, Ui.dpi(ctx, 104), 1f).apply { marginStart = gap })
            root.addView(r, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(ctx, 18) })
        }
        fontInfo = Ui.text(ctx, "", 12f, Ui.DIM).apply { setPadding(Ui.dpi(ctx, 2), Ui.dpi(ctx, 8), 0, 0) }
        root.addView(fontInfo)
        sectionView = Ui.text(ctx, "", 14f, Ui.DIM, bold = true).apply { setPadding(Ui.dpi(ctx, 2), Ui.dpi(ctx, 18), 0, Ui.dpi(ctx, 10)) }
        root.addView(sectionView)

        // 카드 바둑판: 화면 너비에 맞춰 칸 수를 정한다(태블릿 가로 6칸, 폰 2칸)
        val gapDp = if (nar) 12 else 18
        val colGap = Ui.dpi(ctx, gapDp)
        val minCard = if (nar) 150 else 170
        val avail = resources.configuration.screenWidthDp - 2 * (if (nar) 16 else 28)
        val cols = ((avail + gapDp) / (minCard + gapDp)).coerceIn(2, 8)
        grid = GridView(ctx).apply {
            numColumns = cols
            stretchMode = GridView.STRETCH_COLUMN_WIDTH
            horizontalSpacing = colGap
            verticalSpacing = Ui.dpi(ctx, 20)
            selector = android.graphics.drawable.ColorDrawable(Color.TRANSPARENT)
            clipToPadding = false
            setPadding(0, 0, 0, Ui.dpi(ctx, 110))   // 떠 있는 고르기 막대에 마지막 줄이 가리지 않게
            isVerticalScrollBarEnabled = false
            adapter = this@LibraryActivity.adapter
            setOnItemClickListener { _, _, pos, _ ->
                val d = this@LibraryActivity.adapter.getItem(pos)
                if (selected.isNotEmpty()) toggle(d) else openDoc(d.id)
            }
            setOnItemLongClickListener { _, _, pos, _ -> toggle(this@LibraryActivity.adapter.getItem(pos)); true }
        }
        empty = Ui.text(ctx, "아직 문서가 없어요.\n위의 '스캔하기'로 종이를 찍거나, '예시로 해 보기'로 먼저 둘러보세요.", 15f, Ui.DIM).apply {
            gravity = Gravity.CENTER; setPadding(0, Ui.dpi(ctx, 48), 0, 0)
        }
        root.addView(empty)
        root.addView(grid, Ui.lp(-1, 0, 1f))
        frame.addView(root, FrameLayout.LayoutParams(-1, -1))

        // 고르기 막대: 문서를 꾹 누르면 아래에 떠오르고, 고른 개수에 따라 할 수 있는 일이 바뀐다
        selBar = Ui.row(ctx).apply {
            Ui.floating(this, Ui.ACCENT, Ui.ACCENT)
            setPadding(Ui.dpi(ctx, 10), Ui.dpi(ctx, 8), Ui.dpi(ctx, 12), Ui.dpi(ctx, 8))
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
        updText.text = "새 버전 ${i.name} (${i.size / 1_000_000}MB)"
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
        empty.visibility = if (adapter.docs.isEmpty()) View.VISIBLE else View.GONE
        countView.text = if (all.isEmpty()) "" else "${all.size}개"
        sectionView.text = if (byName) "이름 순" else "최근 문서"
        sectionView.visibility = if (all.isEmpty()) View.GONE else View.VISIBLE
        val n = Pipeline.userFontDir(this).listFiles()?.count { it.isFile } ?: 0
        fontInfo.text = if (n > 0) "추가한 글꼴 ${n}개" else ""
        fontInfo.visibility = if (n > 0) View.VISIBLE else View.GONE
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
        for (u in uris) DocActivity.importUri(this, d, u)
        openDoc(d.id)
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
        selBar.addView(Ui.icon(this, R.drawable.ic_close, "고르기 그만") { clearSel() }.apply {
            imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON_ACCENT)
        })
        selBar.addView(Ui.text(this, "${docs.size}개 고름", 15f, Ui.ON_ACCENT, bold = true).apply { setPadding(Ui.dpi(context, 4), 0, Ui.dpi(context, 14), 0) })
        fun chip(t: String, f: () -> Unit) = selBar.addView(Ui.button(this, t, 1) { f() }.apply {
            val danger = t == "삭제"
            val red = if (Ui.NIGHT) 0xFF9A2F24.toInt() else 0xFFF0B4A8.toInt()   // 잉크 막대 위에서 잘 보이는 빨강
            background = Ui.round(Ui.ACCENT, Ui.dp(context, 12f), if (danger) red else Ui.ON_ACCENT, Ui.dpi(context, 1))
            setTextColor(if (danger) red else Ui.ON_ACCENT)
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            val ph = Ui.dpi(context, 14); val pv = Ui.dpi(context, 7); setPadding(ph, pv, ph, pv)
        }, Ui.lp().apply { marginEnd = Ui.dpi(this@LibraryActivity, 8) })
        if (docs.size == 1) {
            val d = docs[0]
            chip("열기") { clearSel(); openDoc(d.id) }
            chip("PDF 내보내기") { Saver.exportDocs(this, docs, merged = false) }
            chip("이름 바꾸기") { rename(d) }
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
            .setMessage("쪽 ${pages}개와 필기가 모두 지워지고, 되살릴 수 없어요.")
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

    // ───────────── 글꼴 추가 ─────────────
    private fun pickFonts() {
        // 무엇을 넣으면 좋은지 먼저 알려 준다(한컴 문서의 본문 글꼴은 무료로 앱에 넣을 수 없어서, 사용자가 가진 글꼴을 넣는 게 가장 정확하다)
        AlertDialog.Builder(this).setTitle("글꼴 추가")
            .setMessage(
                "원본 문서에 쓰인 글꼴 파일(.ttf .otf .ttc)을 넣으면 재구성이 더 똑같아져요.\n\n" +
                "• 한컴(한글) 문서: PC의 C:\\Windows\\Fonts(또는 한컴 오피스 글꼴 폴더)에서 " +
                "'함초롬바탕', '함초롬돋움', 'HY신명조', 'HY견고딕' 같은 글꼴 파일을 폰으로 옮겨 여기서 고르세요.\n" +
                "• 워드 문서: '맑은 고딕', '바탕' 등.\n" +
                "• 넣은 글꼴은 이 기기 안에서만 쓰고 다른 곳으로 보내지 않아요.\n\n" +
                "글꼴이 없을 때 대신 쓰는 닮은 무료 글꼴\n" +
                "  함초롬바탕·HY신명조·휴먼명조 → Noto Serif KR, 마루 부리, 나눔명조\n" +
                "  함초롬돋움·맑은 고딕 → Noto Sans KR, 나눔고딕\n" +
                "  HY견고딕·HY헤드라인 → 나눔스퀘어 ExtraBold, Gothic A1 Black"
            )
            .setPositiveButton("파일 고르기") { _, _ ->
                val i = Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
                    .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
                startActivityForResult(i, REQ_FONTS)
            }
            .setNegativeButton("닫기", null).show()
    }

    @Deprecated("framework API")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_FONTS || resultCode != RESULT_OK || data == null) return
        val uris = ArrayList<Uri>()
        data.clipData?.let { c -> for (k in 0 until c.itemCount) uris.add(c.getItemAt(k).uri) }
        data.data?.let { if (uris.isEmpty()) uris.add(it) }
        var ok = 0
        for (u in uris) {
            val name = DocActivity.displayName(this, u) ?: "font_${System.currentTimeMillis()}.ttf"
            if (!name.lowercase().matches(Regex(".*\\.(ttf|otf|ttc|otc)$"))) continue
            contentResolver.openInputStream(u)?.use { i ->
                File(Pipeline.userFontDir(this), name).outputStream().use { i.copyTo(it) }
            }
            ok++
        }
        // 글꼴 목록 캐시를 지워 다음 변환 때 새로 읽게 한다
        Pipeline.cacheDir(this).listFiles()?.filter { it.name.startsWith("fonts_index") }?.forEach { it.delete() }
        Ui.toast(this, if (ok > 0) "글꼴 ${ok}개를 추가했어요" else "글꼴 파일(.ttf .otf .ttc)이 아니에요")
        refresh()
    }

    // ───────────── 목록 ─────────────
    inner class DocAdapter : BaseAdapter() {
        var docs: List<Doc> = emptyList()
        override fun getCount() = docs.size
        override fun getItem(p: Int) = docs[p]
        override fun getItemId(p: Int) = p.toLong()

        /**
         * 카드: [종이 미리보기 칸(쪽 수 딱지·고름 표시·진행 막대)] + 제목(두 줄까지) + 날짜/상태.
         * 칸 높이는 칸 너비 × 1.25(A4 세로 종이가 알맞게 들어가는 비율).
         */
        override fun getView(p: Int, convert: View?, parent: ViewGroup): View {
            val ctx = this@LibraryActivity
            val card = (convert as? LinearLayout) ?: Ui.col(ctx).apply {
                val box = FrameLayout(ctx).apply {
                    val pd = Ui.dpi(ctx, 10); setPadding(pd, pd, pd, pd)
                    addView(ImageView(ctx).apply { scaleType = ImageView.ScaleType.FIT_CENTER }, FrameLayout.LayoutParams(-1, -1))
                    // 쪽 수 딱지(오른쪽 아래)
                    addView(Ui.text(ctx, "", 11f, Ui.ON_ACCENT, bold = true).apply {
                        background = Ui.round(Ui.ACCENT, Ui.dp(ctx, 8f))
                        setPadding(Ui.dpi(ctx, 8), Ui.dpi(ctx, 2), Ui.dpi(ctx, 8), Ui.dpi(ctx, 2))
                    }, FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.END).apply {
                        bottomMargin = Ui.dpi(ctx, 6); marginEnd = Ui.dpi(ctx, 4)
                    })
                    // 고름 표시(오른쪽 위 잉크 동그라미 + 체크)
                    addView(ImageView(ctx).apply {
                        setImageResource(R.drawable.ic_check)
                        imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON_ACCENT)
                        background = android.graphics.drawable.GradientDrawable().apply {
                            shape = android.graphics.drawable.GradientDrawable.OVAL
                            setColor(Ui.ACCENT); setStroke(Ui.dpi(ctx, 2), Ui.BG)
                        }
                        val q = Ui.dpi(ctx, 4); setPadding(q, q, q, q)
                    }, FrameLayout.LayoutParams(Ui.dpi(ctx, 30), Ui.dpi(ctx, 30), Gravity.TOP or Gravity.END))
                    // 변환 진행(아래)
                    addView(android.widget.ProgressBar(ctx, null, android.R.attr.progressBarStyleHorizontal).apply {
                        max = 1000
                        progressTintList = android.content.res.ColorStateList.valueOf(Ui.ACCENT)
                    }, FrameLayout.LayoutParams(-1, Ui.dpi(ctx, 6), Gravity.BOTTOM).apply { bottomMargin = Ui.dpi(ctx, 34) })
                }
                addView(box, LinearLayout.LayoutParams(-1, Ui.dpi(ctx, 200)))
                addView(Ui.text(ctx, "", 15f, bold = true).apply {
                    maxLines = 2; ellipsize = android.text.TextUtils.TruncateAt.END
                    setPadding(Ui.dpi(ctx, 2), Ui.dpi(ctx, 8), Ui.dpi(ctx, 2), 0)
                })
                addView(Ui.text(ctx, "", 12f, Ui.DIM).apply {
                    isSingleLine = true; ellipsize = android.text.TextUtils.TruncateAt.END
                    setPadding(Ui.dpi(ctx, 2), Ui.dpi(ctx, 2), Ui.dpi(ctx, 2), 0)
                })
            }
            val d = docs[p]
            val on = d.id in selected
            val box = card.getChildAt(0) as FrameLayout
            // 칸 너비에 맞춰 높이(바둑판 칸 너비는 놓인 뒤에 정해진다)
            val cw = (parent as? GridView)?.columnWidth ?: 0
            if (cw > 0) {
                val h = (cw * 1.25f).toInt()
                if (box.layoutParams.height != h) box.layoutParams = LinearLayout.LayoutParams(-1, h)
            }
            box.background = if (on) Ui.round(Ui.SURFACE2, Ui.dp(ctx, 14f), Ui.ACCENT, Ui.dpi(ctx, 3))
                else Ui.round(Ui.SURFACE, Ui.dp(ctx, 14f), Ui.LINE, Ui.dpi(ctx, 1))
            val img = box.getChildAt(0) as ImageView
            val badge = box.getChildAt(1) as TextView
            val check = box.getChildAt(2)
            val bar = box.getChildAt(3) as android.widget.ProgressBar
            val title = card.getChildAt(1) as TextView
            val meta = card.getChildAt(2) as TextView
            title.text = d.title
            badge.text = "${d.pages.size}쪽"
            badge.visibility = if (d.pages.isEmpty()) View.GONE else View.VISIBLE
            check.visibility = if (on) View.VISIBLE else View.GONE
            val busy = d.pages.count { it.status == Page.STATUS_QUEUED || it.status == Page.STATUS_RUNNING }
            // 문서 전체 진행도: 끝난 쪽 + 변환 중인 쪽의 진행도
            val doneN = d.pages.count { it.status == Page.STATUS_DONE || it.status == Page.STATUS_FAILED }
            val run = d.pages.sumOf { (Engine.progress(d.id, it.id)?.first ?: 0f).toDouble() }
            val frac = if (d.pages.isEmpty()) 0.0 else (doneN + run) / d.pages.size
            if (busy > 0 && d.pages.isNotEmpty()) {
                bar.visibility = View.VISIBLE
                bar.progress = (frac * 1000).toInt()
            } else bar.visibility = View.GONE
            val failed = d.pages.count { it.status == Page.STATUS_FAILED }
            val date = SimpleDateFormat(if (isThisYear(d.created)) "M.d HH:mm" else "yyyy.M.d", Locale.KOREA).format(Date(d.created))
            meta.text = buildString {
                if (busy > 0) append("변환 중 · ${(frac * 100).toInt()}%") else append(date)
                if (failed > 0) append(" · 실패 ${failed}쪽")
            }
            meta.setTextColor(if (failed > 0) Ui.DANGER else Ui.DIM)
            img.tag = d.id
            if (thumbs.containsKey(d.id)) img.setImageBitmap(thumbs[d.id]) else {
                img.setImageBitmap(null)
                val first = d.pages.firstOrNull()
                if (first != null) {
                    thumbs[d.id] = null
                    thumbPool.execute {
                        val f = listOf(first.preview(d), first.src(d)).firstOrNull { it.exists() }
                        val b = f?.let { decodeSmall(it, 260) }
                        runOnUiThread {
                            thumbs[d.id] = b
                            if (img.tag == d.id) img.setImageBitmap(b)
                        }
                    }
                }
            }
            return card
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
        return BitmapFactory.decodeFile(f.absolutePath, BitmapFactory.Options().apply { inSampleSize = s })
    }

    companion object {
        const val REQ_FONTS = 6
    }
}
