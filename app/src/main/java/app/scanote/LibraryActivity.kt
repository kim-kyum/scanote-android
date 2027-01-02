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
    private lateinit var makeBar: View
    private lateinit var bigScan: View
    private var barUp = false
    private var bigHome = true          // 첫 화면 위의 그림과 큰 단추(설정에서 끌 수 있다)
    private lateinit var countText: TextView
    private lateinit var headBox: LinearLayout
    private lateinit var empty: View
    private lateinit var section: LinearLayout
    private var cols = 3
    private lateinit var updBar: LinearLayout
    private lateinit var updText: TextView
    private lateinit var updTank: Ui.Tank
    private lateinit var updBtn: android.widget.Button
    private val adapter = DocAdapter()
    private val thumbs = HashMap<String, Bitmap?>()
    private val thumbKey = HashMap<String, String>()     // 그림을 만들 때의 모습(Thumbs.key). 문서를 열어 둔 사이 변환이 끝나도 알아챈다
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
        if (savedInstanceState == null) handleUpdate(intent)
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
     * 화면 짜기(3차): [머리(이름·설정) → 문서]가 한 줄로 이어져 함께 밀리고, 내려가면 새로 만들기 막대가 아래에 떠오른다.
     * 위에는 로고 그림과 큰 스캔하기(1065에 되살림). 문서를 꾹 누르면 아래 막대가 고르기 막대로 바뀐다.
     */
    private fun buildUi() {
        val ctx = this
        val nar = narrow()
        val pad = Ui.dpi(ctx, if (nar) 20 else 36)
        val frame = FrameLayout(ctx).apply { setBackgroundColor(Ui.BG) }

        headBox = Ui.col(ctx).apply { setPadding(pad, Ui.dpi(ctx, 16), pad, 0) }
        val head = Ui.row(ctx)
        // 글자 그림: 접힌 모서리와 강조색 a를 먼저 놓고 먹색 글자를 그 위에 얹는다(dev/word/mk6.py)
        head.addView(FrameLayout(ctx).apply {
            for ((res, color) in listOf(R.drawable.word_fold to Ui.FOLD, R.drawable.word_a to Ui.KEY, R.drawable.word_ink to Ui.ON)) addView(ImageView(ctx).apply {
                setImageResource(res); imageTintList = android.content.res.ColorStateList.valueOf(color)
            }, FrameLayout.LayoutParams(Ui.dpi(ctx, 169), Ui.dpi(ctx, 40), Gravity.START or Gravity.CENTER_VERTICAL))
            contentDescription = "Scanote"
        }, Ui.lp(0, Ui.dpi(ctx, 50), 1f))
        head.addView(Ui.icon(ctx, R.drawable.ic_settings, "설정", 48) { SettingsActivity.show(this) }.apply {
            translationX = Ui.dp(ctx, 12f)      // 아이콘 그림이 오른쪽 끝선에 맞게
        })
        headBox.addView(head)

        // 새 버전이 있을 때만 보인다(Updater)
        updText = Ui.text(ctx, "", 14f)
        updBtn = Ui.button(ctx, "업데이트", 1) { Updater.start(this) }
        updBar = Ui.row(ctx).apply {
            updTank = Ui.Tank(Ui.SURFACE, Ui.KEY_PALE, Ui.dp(ctx, 16f))
            background = updTank
            setPadding(Ui.dpi(ctx, 16), Ui.dpi(ctx, 8), Ui.dpi(ctx, 8), Ui.dpi(ctx, 8))
            addView(updText, Ui.lp(0, -2, 1f))
            addView(updBtn)
        }
        headBox.addView(updBar, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(ctx, 12) })
        showUpdate()

        // 로고 그림 → 스캔하기 → 사진·PDF·빈 노트(1065, 사용자: "이전처럼 홈 화면은 남겨두면 좋을 것 같아"). 그물 무늬는 되살리지 않는다.
        // 문서를 보려고 내려서 이 단추들이 화면 밖으로 나가면, 같은 일을 하는 막대가 아래에 떠오른다
        val starts = listOf(Triple(R.drawable.ic_photo_library, "사진", DocActivity.START_IMPORT),
            Triple(R.drawable.ic_picture_as_pdf, "PDF", DocActivity.START_PDF), Triple(R.drawable.ic_stylus, "빈 노트", DocActivity.START_NOTE))
        fun scanButton(size: Float, icon: Int, cut: Float) = Ui.press(Ui.row(ctx, Gravity.CENTER)).apply {
            background = Ui.Snip(Ui.ACCENT, Ui.dp(ctx, 14f), Ui.dp(ctx, cut), Ui.FOLD)
            addView(ImageView(ctx).apply {
                setImageResource(R.drawable.ic_photo_camera)
                imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON_ACCENT)
            }, LinearLayout.LayoutParams(Ui.dpi(ctx, icon), Ui.dpi(ctx, icon)).apply { marginEnd = Ui.dpi(ctx, 8) })
            addView(Ui.text(ctx, "스캔하기", size, Ui.ON_ACCENT, bold = true))
            contentDescription = "스캔하기"
            setOnClickListener { newDoc(DocActivity.START_CAMERA) }
        }
        val hero = ImageView(ctx).apply {
            setImageResource(R.drawable.hero); scaleType = ImageView.ScaleType.FIT_CENTER
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        val scan = scanButton(20f, 26, 18f)
        val links = Ui.row(ctx)
        for ((res, label, start) in starts) links.addView(Ui.press(Ui.row(ctx, Gravity.CENTER)).apply {
            addView(ImageView(ctx).apply { setImageResource(res); imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON) },
                LinearLayout.LayoutParams(Ui.dpi(ctx, 22), Ui.dpi(ctx, 22)).apply { marginEnd = Ui.dpi(ctx, 8) })
            addView(Ui.text(ctx, label, 16f, bold = true))
            contentDescription = label
            setOnClickListener { newDoc(start) }
        }, LinearLayout.LayoutParams(0, Ui.dpi(ctx, 52), 1f))
        bigHome = Settings.bigHome(ctx)
        if (!bigHome) Unit
        else if (nar) {
            // 짧은 화면(폴드 바깥 화면을 눕혔을 때 등)에서는 그림을 줄인다
            val hh = (resources.configuration.screenHeightDp * 0.27f).toInt().coerceIn(96, 232)
            headBox.addView(hero, Ui.lp(-1, Ui.dpi(ctx, hh)).apply { topMargin = Ui.dpi(ctx, 8); bottomMargin = Ui.dpi(ctx, 12) })
            headBox.addView(scan, Ui.lp(-1, Ui.dpi(ctx, 64)))
            headBox.addView(links, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(ctx, 8) })
        } else headBox.addView(Ui.row(ctx).apply {
            addView(hero, LinearLayout.LayoutParams(0, Ui.dpi(ctx, (resources.configuration.screenHeightDp * 0.3f).toInt().coerceIn(140, 236)), 1f))
            addView(Ui.col(ctx).apply {
                addView(scan, Ui.lp(-1, Ui.dpi(ctx, 68)))
                addView(links, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(ctx, 8) })
            }, LinearLayout.LayoutParams(0, -2, 1f).apply { marginStart = Ui.dpi(ctx, 28) })
        }, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(ctx, 8) })
        bigScan = scan
        makeBar = Ui.row(ctx).apply {
            Ui.floating(this)
            val p = Ui.dpi(ctx, 8); setPadding(p, p, p, p)
            for ((res, label, start) in starts)
                addView(Ui.labeled(ctx, res, label) { newDoc(start) }, LinearLayout.LayoutParams(0, Ui.dpi(ctx, 56), 1f))
            addView(scanButton(16f, 24, 13f), LinearLayout.LayoutParams(0, Ui.dpi(ctx, 56), 2.1f).apply { marginStart = Ui.dpi(ctx, 8) })
            visibility = View.INVISIBLE
            addOnLayoutChangeListener { v, _, t, _, b, _, t0, _, b0 -> if (b - t != b0 - t0) v.post { raiseBar() } }      // 자리를 잡은 뒤에야 높이를 안다
        }
        barUp = false

        // 문서 제목 줄: 정렬은 글자로만
        section = Ui.row(ctx).apply {
            setPadding(0, Ui.dpi(ctx, 16), 0, Ui.dpi(ctx, 12))
            countText = Ui.text(ctx, "", 14f, Ui.DIM)
            addView(countText, Ui.lp(0, -2, 1f))
            val tabs = listOf("최근 순", "이름 순").map { Ui.text(ctx, it, 14f) }
            fun mark() = tabs.forEachIndexed { k, v ->
                val on = byName == (k == 1)
                v.setTextColor(if (on) Ui.ON else Ui.DIM)
                v.typeface = if (on) Ui.STRONG else android.graphics.Typeface.DEFAULT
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
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(0, Ui.dpi(ctx, 40), 0, 0)
            addView(Ui.text(ctx, "아직 문서가 없어요", 20f, bold = true))
            addView(Ui.text(ctx, "종이를 찍으면 고칠 수 있는 문서로 바꿔 여기에 모아 둬요", 14f, Ui.DIM).apply { gravity = Gravity.CENTER; setPadding(0, Ui.dpi(ctx, 8), 0, Ui.dpi(ctx, 20)) })
            addView(Ui.button(ctx, "예시 시험지로 해 보기", 1) { newDoc(DocActivity.START_SAMPLE) }, Ui.lp())
        }
        headBox.addView(empty, Ui.lp(-1, -2))

        // 카드 줄: 화면 너비에 맞춰 칸 수를 정한다(폰 2칸)
        val wdp = resources.configuration.screenWidthDp
        cols = if (nar) 2 else ((wdp - 72 + 20) / (170 + 20)).coerceIn(3, 8)
        list = ListView(ctx).apply {
            divider = null
            selector = android.graphics.drawable.ColorDrawable(Color.TRANSPARENT)
            isVerticalScrollBarEnabled = false
            clipToPadding = false
            setPadding(0, 0, 0, Ui.dpi(ctx, 116))    // 떠 있는 막대에 마지막 줄이 가리지 않게
            addHeaderView(headBox, null, false)
            adapter = this@LibraryActivity.adapter
        }
        list.setOnScrollListener(object : android.widget.AbsListView.OnScrollListener {
            override fun onScrollStateChanged(v: android.widget.AbsListView?, s: Int) {}
            override fun onScroll(v: android.widget.AbsListView?, first: Int, n: Int, all: Int) = raiseBar()
        })
        frame.addView(list, FrameLayout.LayoutParams(-1, -1))
        frame.addView(makeBar, FrameLayout.LayoutParams(if (nar) -1 else Ui.dpi(ctx, 460), -2, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
            val q = Ui.dpi(ctx, 16); setMargins(q, 0, q, q)
        })

        // 고르기 막대: 문서를 꾹 누르면 아래에 떠오르고, 고른 개수에 따라 할 수 있는 일이 바뀐다
        selBar = Ui.row(ctx).apply {
            setPadding(Ui.dpi(ctx, 6), Ui.dpi(ctx, 8), Ui.dpi(ctx, 8), Ui.dpi(ctx, 8))
        }
        selWrap = android.widget.HorizontalScrollView(ctx).apply {
            isHorizontalScrollBarEnabled = false
            Ui.floating(this); clipToOutline = true      // 옆으로 밀어도 양 끝이 둥근 칸 안에 있다
            addView(selBar)
            visibility = View.GONE
        }
        frame.addView(selWrap, FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply { Ui.dpi(ctx, 16).let { setMargins(it, it, it, it) } })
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
        handleUpdate(intent)
    }

    private fun showUpdate() {
        val i = Updater.info
        updBar.visibility = if (i == null) View.GONE else View.VISIBLE
        if (i == null) return
        val going = Updater.percent >= 0
        updText.text = Updater.line
        updBtn.text = Updater.label
        updBtn.isEnabled = !going
        updBtn.background.alpha = if (going) 0 else 255      // 받는 동안은 단추가 아니라 몇 퍼센트인지 보이는 글자
        updTank.to(if (going) Updater.frac else 0f)
    }

    override fun onResume() {
        super.onResume()
        if (bigHome != Settings.bigHome(this)) { buildUi(); updateSelBar() }      // 설정에서 바꾸고 돌아왔다
        Engine.addListener(this)
        window.decorView.removeCallbacks(tick); window.decorView.postDelayed(tick, 200)
        refresh()
        Updater.onChange = { showUpdate() }
        Updater.front = this
        showUpdate()
        Updater.resume(this)
    }

    override fun onPause() {
        super.onPause()
        Updater.onChange = null
        Updater.front = null
        Engine.removeListener(this)
        window.decorView.removeCallbacks(tick)
    }

    /** 변환 중인 문서의 막대를 쉬지 않고 올린다(1063) */
    private val tick = object : Runnable {
        override fun run() {
            fun walk(v: View) { if (v is Card) v.step() else if (v is ViewGroup) for (i in 0 until v.childCount) walk(v.getChildAt(i)) }
            walk(window.decorView)
            window.decorView.postDelayed(this, 200)
        }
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
        countText.text = "문서 ${all.size}개"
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
    /** '다 받았어요' 알림을 눌러 들어왔으면 바로 설치(또는 이어 받기) */
    private fun handleUpdate(i: Intent?) {
        if (i?.getBooleanExtra(Updater.EXTRA_GO, false) != true) return
        i.removeExtra(Updater.EXTRA_GO)
        Updater.go = true
    }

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

    /** 큰 '스캔하기'가 화면 밖으로 나가면 아래 막대를 올리고, 다시 보이면 내린다. 고르는 동안에는 고르기 막대가 그 자리를 쓴다 */
    private fun raiseBar() {
        val r = android.graphics.Rect()
        val seen = bigHome && headBox.parent != null && bigScan.getLocalVisibleRect(r) && r.height() > bigScan.height / 3 && r.bottom > 0
        val up = !seen && (!bigHome || bigScan.height > 0) && makeBar.height > 0 && selected.isEmpty()
        if (up == barUp) return
        barUp = up
        makeBar.animate().cancel()
        if (up) makeBar.visibility = View.VISIBLE
        val far = (makeBar.height + Ui.dpi(this, 24)).toFloat()
        if (up) makeBar.translationY = far
        makeBar.animate().translationY(if (up) 0f else far).setDuration(if (up) 260 else 160)
            .setInterpolator(if (up) android.view.animation.OvershootInterpolator(1.1f) else android.view.animation.AccelerateInterpolator())
            .withEndAction { if (!barUp) makeBar.visibility = View.INVISIBLE }.start()
    }

    private fun updateSelBar() {
        selBar.removeAllViews()
        val docs = selDocs()
        raiseBar()
        if (docs.isEmpty()) { selWrap.visibility = View.GONE; return }
        selWrap.visibility = View.VISIBLE
        selBar.addView(Ui.icon(this, R.drawable.ic_close, "고르기 그만") { clearSel() })
        selBar.addView(Ui.text(this, "${docs.size}개 고름", 16f, bold = true).apply { setPadding(Ui.dpi(context, 4), 0, Ui.dpi(context, 8), 0) })
        fun chip(t: String, f: () -> Unit) = selBar.addView(Ui.button(this, t, 2) { f() }.apply {
            setTextColor(if (t == "삭제") Ui.DANGER else Ui.ON)
            val ph = Ui.dpi(context, 9); val pv = Ui.dpi(context, 10); setPadding(ph, pv, ph, pv)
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
        if (docs.size < adapter.docs.size) chip("모두") {
            adapter.docs.forEach { selected.add(it.id) }; updateSelBar(); adapter.notifyDataSetChanged()
        }
    }

    private fun confirmDelete(docs: List<Doc>) {
        val pages = docs.sumOf { it.pages.size }
        AlertDialog.Builder(this).setTitle(if (docs.size == 1) "'${docs[0].title}'을 지울까요?" else "문서 ${docs.size}개를 지울까요?")
            .say("쪽 ${pages}개와 필기가 모두 지워지고, 되살릴 수 없어요.")
            .setPositiveButton("삭제") { _, _ -> if (docs.any { busy(it) > 0 }) confirmStop(docs) else deleteAll(docs) }
            .setNegativeButton("취소", null).show()
    }

    private fun busy(d: Doc) = d.pages.count { it.status == Page.STATUS_QUEUED || it.status == Page.STATUS_RUNNING || it.status == Page.STATUS_ASK }

    /** 변환하는 중이거나 기다리는 쪽이 있으면 한 번 더 묻고, 그 변환을 모두 멈춘 뒤 지운다(1065, 사용자) */
    private fun confirmStop(docs: List<Doc>) {
        AlertDialog.Builder(this).setTitle("아직 변환 중이에요")
            .say("변환하고 있거나 기다리는 쪽이 ${docs.sumOf { busy(it) }}개 있어요. 삭제하면 이 변환을 모두 취소하고 지워요.")
            .setPositiveButton("삭제") { _, _ -> deleteAll(docs) }
            .setNegativeButton("취소", null).show()
    }

    private fun deleteAll(docs: List<Doc>) {
        docs.forEach { Engine.stopAll(this, it); Store.delete(this, it) }
        selected.clear(); updateSelBar(); refresh()
    }

    private fun rename(d: Doc) {
        val e = EditText(this).apply { setText(d.title); setSelection(text.length) }
        AlertDialog.Builder(this).setTitle("제목").setView(e)
            .setPositiveButton("확인") { _, _ ->
                d.title = e.text.toString().trim().ifEmpty { d.title }; Store.save(d); refresh(); updateSelBar()
            }.setNegativeButton("취소", null).show()
    }

    // ───────────── 목록 ─────────────
    /** 한 줄에 [cols]개씩. 카드는 첫 쪽 그림 + 제목 + 날짜(또는 상태) */
    inner class DocAdapter : BaseAdapter() {
        var docs: List<Doc> = emptyList()
        override fun getCount() = (docs.size + cols - 1) / cols
        override fun getItem(p: Int) = docs[p * cols]
        override fun getItemId(p: Int) = p.toLong()
        override fun isEnabled(p: Int) = false

        override fun getView(p: Int, convert: View?, parent: ViewGroup): View {
            val ctx = this@LibraryActivity
            val pad = Ui.dpi(ctx, if (narrow()) 20 else 36); val gap = Ui.dpi(ctx, if (narrow()) 16 else 20)
            val cw = (parent.width - 2 * pad - gap * (cols - 1)) / cols
            val row = (convert as? LinearLayout)?.takeIf { it.childCount == cols } ?: Ui.row(ctx, Gravity.TOP).apply {
                setPadding(pad, 0, pad, Ui.dpi(ctx, 28))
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
        private val title = Ui.text(ctx, "", 16f, bold = true).apply {
            maxLines = 1; ellipsize = android.text.TextUtils.TruncateAt.END; setPadding(0, Ui.dpi(ctx, 12), 0, 0)
        }
        private val meta = Ui.text(ctx, "", 13f, Ui.DIM).apply { maxLines = 1; ellipsize = android.text.TextUtils.TruncateAt.END; setPadding(0, Ui.dpi(ctx, 2), 0, 0) }

        init {
            orientation = VERTICAL
            addView(paper, LayoutParams(-1, 0)); addView(title); addView(meta)
        }

        private var shown: Doc? = null
        /** 막대만 다시 */
        fun step() {
            val d = shown ?: return
            if (d.pages.none { it.status == Page.STATUS_RUNNING }) return
            paper.set(d.id in selected, Engine.whole(d).third)
        }

        fun bind(d: Doc, cw: Int) {
            shown = d
            val h = (cw * 1.24f).toInt()
            if (paper.layoutParams.height != h) { paper.layoutParams.height = h; paper.requestLayout() }
            title.text = d.title
            // 문서 전체 진행도: 끝난 쪽 + 변환 중인 쪽의 진행도
            val n = d.pages.size
            val busy = d.pages.count { it.status == Page.STATUS_QUEUED || it.status == Page.STATUS_RUNNING }
            val failed = d.pages.count { it.status == Page.STATUS_FAILED }
            val ask = d.pages.count { it.status == Page.STATUS_ASK }
            val day = dayName(d.created)
            meta.text = when {
                failed > 0 && busy == 0 -> "${failed}쪽 " + if (d.pages.all { it.status != Page.STATUS_FAILED || "멈췄" in it.message }) "멈춤" else "실패"
                busy > 0 -> "${n}쪽 중 ${busy}쪽 변환 중"
                ask > 0 -> "나눌지 물어볼 쪽 $ask"
                n == 0 -> "아직 쪽이 없어요"
                else -> "${n}쪽, $day"
            }
            meta.setTextColor(if (failed > 0 && busy == 0) Ui.DANGER else Ui.DIM)
            paper.set(d.id in selected, if (busy > 0) Engine.whole(d).third else -1f)
            contentDescription = "${d.title}, ${meta.text}" + if (d.id in selected) ", 고름" else ""
            setOnClickListener { if (selected.isNotEmpty()) toggle(d) else openDoc(d.id) }
            setOnLongClickListener { toggle(d); true }
            tag = d.id
            val first = d.pages.firstOrNull()
            // 첫 쪽이 달라졌으면(변환이 끝남·고침·필기) 그림을 다시 만든다. 만드는 동안에는 앞의 그림을 둔다
            val key = first?.let { Thumbs.key(d, it) } ?: ""
            paper.empty = first == null
            paper.bmp = if (first == null) null else thumbs[d.id]
            if (first == null || thumbs.containsKey(d.id) && thumbKey[d.id] == key) return
            thumbKey[d.id] = key
            if (!thumbs.containsKey(d.id)) thumbs[d.id] = null
            thumbPool.execute {
                val b = Thumbs.make(d, first, 480)
                runOnUiThread {
                    thumbs[d.id] = b
                    if (tag == d.id) paper.bmp = b
                }
            }
        }
    }

    /** 문서 그림: 모서리가 둥근 흰 종이에 첫 쪽을 위에서부터 채운다. 고르면 강조색 테두리와 체크, 변환 중이면 아래에 가는 막대 */
    class Paper(ctx: android.content.Context) : View(ctx) {
        var bmp: Bitmap? = null
            set(v) { field = v; invalidate() }
        /** 쪽이 없는 문서: 그냥 흰 칸이면 그림이 안 뜬 것처럼 보여, 가운데에 옅은 그림을 둔다 */
        var empty = false
            set(v) { if (field != v) { field = v; invalidate() } }
        private val blank = ctx.getDrawable(R.drawable.ic_description)!!.mutate()
        private var on = false
        private var frac = -1f
        private val p = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG or android.graphics.Paint.FILTER_BITMAP_FLAG)
        private val check = ctx.getDrawable(R.drawable.ic_check)!!.mutate()

        init {
            background = Ui.round(Color.WHITE, Ui.dp(ctx, 16f)); clipToOutline = true
            elevation = Ui.dp(ctx, 1.5f)
            if (android.os.Build.VERSION.SDK_INT >= 28) { outlineSpotShadowColor = 0x66000000; outlineAmbientShadowColor = 0x44000000 }
        }

        fun set(on: Boolean, frac: Float) { if (on != this.on || frac != this.frac) { this.on = on; this.frac = frac; invalidate() } }

        override fun onDraw(c: android.graphics.Canvas) {
            val w = width.toFloat(); val h = height.toFloat(); val u = Ui.dp(context, 1f)
            if (h <= 0) return
            p.style = android.graphics.Paint.Style.FILL; p.color = Color.WHITE
            bmp?.let { b -> c.drawBitmap(b, null, android.graphics.RectF(0f, 0f, w, b.height * w / b.width), p) }
            if (empty) {
                val s = 40 * u
                blank.setTint(0xFFCFC9BC.toInt())
                blank.setBounds(((w - s) / 2).toInt(), ((h - s) / 2).toInt(), ((w + s) / 2).toInt(), ((h + s) / 2).toInt()); blank.draw(c)
            }
            if (Ui.NIGHT) { p.color = 0x1F000000; c.drawRect(0f, 0f, w, h, p) }     // 어두운 화면에서 흰 종이가 눈부시지 않게
            if (frac >= 0) {
                val m = 12 * u; val y = h - 14 * u; val r = 2.5f * u
                p.color = 0xF2FFFFFF.toInt(); c.drawRect(0f, h - 26 * u, w, h, p)
                p.color = 0xFFE3E0D8.toInt(); c.drawRoundRect(m, y - r, w - m, y + r, r, r, p)
                p.color = Ui.SELECT; c.drawRoundRect(m, y - r, m + maxOf(2 * r, (w - 2 * m) * frac), y + r, r, r, p)
            }
            if (on) {
                p.style = android.graphics.Paint.Style.STROKE; p.strokeWidth = 6 * u; p.color = Ui.SELECT
                c.drawRoundRect(0f, 0f, w, h, 16 * u, 16 * u, p)
                p.style = android.graphics.Paint.Style.FILL
                val s = 28 * u; val m = 10 * u
                c.drawCircle(w - m - s / 2, m + s / 2, s / 2, p)
                check.setTint(Color.WHITE); val k = 5 * u
                check.setBounds((w - m - s + k).toInt(), (m + k).toInt(), (w - m - k).toInt(), (m + s - k).toInt()); check.draw(c)
            }
        }
    }

    /** 오늘·어제는 말로, 올해는 월·일, 그 전은 연도까지 */
    private fun dayName(t: Long): String {
        fun day(ms: Long) = java.util.Calendar.getInstance().run { timeInMillis = ms; get(java.util.Calendar.YEAR) * 1000 + get(java.util.Calendar.DAY_OF_YEAR) }
        return when (day(t)) {
            day(System.currentTimeMillis()) -> "오늘"
            day(System.currentTimeMillis() - 86_400_000L) -> "어제"
            else -> SimpleDateFormat(if (isThisYear(t)) "M월 d일" else "yyyy.M.d", Locale.KOREA).format(Date(t))
        }
    }

    private fun isThisYear(t: Long): Boolean {
        val c = java.util.Calendar.getInstance()
        val y = c.get(java.util.Calendar.YEAR)
        c.timeInMillis = t
        return c.get(java.util.Calendar.YEAR) == y
    }
}
