package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.util.concurrent.Executors
import app.scanote.Ui.say

/**
 * 묶음 하나를 보는 화면: 쪽 보기(확대·축소), 필기, 쪽 추가·삭제·순서, 내보내기.
 */
class DocActivity : Activity(), Engine.Listener, PageView.Callback {
    private lateinit var doc: Doc
    private var index = 0
    private var night = false
    private lateinit var pageView: PageView
    private lateinit var status: TextView
    private lateinit var titleView: TextView
    private lateinit var strip: LinearLayout
    private lateinit var selBar: LinearLayout
    private lateinit var selLabel: TextView
    private lateinit var undoBtn: View
    private lateinit var redoBtn: View
    private lateinit var colorDot: View
    private lateinit var editBar: LinearLayout
    private lateinit var editWrap: View
    private lateinit var selWrap: View
    private lateinit var editor: Editor

    /**
     * 떠 있는 고치기 막대 자리: 고른 것이 화면 위쪽에 있으면 막대를 아래로 내려 가리지 않게 한다.
     * (아래로 갈 때는 알림 위에 놓는다)
     */
    private fun placeEditBar() {
        val lp = editWrap.layoutParams as? FrameLayout.LayoutParams ?: return
        val marks = pageView.marks
        val h = pageView.height
        var down = false
        if (marks.isNotEmpty() && h > 0) {
            val u = android.graphics.RectF(marks[0]); for (r in marks) u.union(r)
            down = pageView.pageToView(u).centerY() < h * 0.42f
        }
        val g = (if (down) Gravity.BOTTOM else Gravity.TOP) or Gravity.CENTER_HORIZONTAL
        if (lp.gravity != g) {
            lp.gravity = g
            lp.bottomMargin = if (down) Ui.dpi(this, 60) else 0
            editWrap.layoutParams = lp
        }
    }
    private lateinit var statusBox: LinearLayout
    private lateinit var subView: TextView
    private lateinit var titleBox: LinearLayout
    private lateinit var modeSeg: Ui.Seg
    private lateinit var toolGroup: LinearLayout
    private lateinit var saveIcon: View
    private lateinit var savePrimary: View
    private lateinit var moreBtn: View
    private lateinit var lockBtn: android.widget.ImageButton
    private val toolButtons = LinkedHashMap<Int, View>()   // 넣은 순서 = 늘어놓는 순서
    private val main = Handler(Looper.getMainLooper())
    private val thumbPool = Executors.newSingleThreadExecutor()
    private var pendingPhoto: File? = null
    private var shownPage: String? = null
    private var shownStatus: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Ui.applyTheme(this)
        night = Ui.NIGHT
        window.statusBarColor = Ui.BG
        window.navigationBarColor = Ui.BG
        val id = intent.getStringExtra(EXTRA_DOC)
        val d = id?.let { Store.get(this, it) }
        if (d == null) { finish(); return }
        doc = d
        savedInstanceState?.getString("pendingPhoto")?.let { pendingPhoto = File(it) }
        getPreferences(MODE_PRIVATE).getString("pendingPhoto", null)?.let { if (pendingPhoto == null) pendingPhoto = File(it) }
        buildUi()
        restoreTools()
        showPage(savedInstanceState?.getInt("index", 0) ?: 0)
        if (savedInstanceState == null) fromNote(intent)
        if (savedInstanceState == null) when (intent.getStringExtra(EXTRA_START)) {
            START_CAMERA -> takePhoto()
            START_IMPORT -> importPhotos()
            START_SAMPLE -> addSample()
            START_PDF -> importPdf()
            START_NOTE -> { Store.addNotePage(doc, "lined"); refreshStrip(); showPage(0)
                Ui.toast(this, "줄 노트 쪽을 만들었어요. 쪽 추가에서 무지·모눈·점 쪽도 넣을 수 있어요") }
        }
    }

    override fun onSaveInstanceState(out: Bundle) {
        super.onSaveInstanceState(out)
        pendingPhoto?.let { out.putString("pendingPhoto", it.absolutePath) }
        out.putInt("index", index)
    }

    private var resumed = false

    override fun onResume() {
        super.onResume()
        Engine.addListener(this)
        resumed = true
        updateTurn()      // 설정에서 바꾸고 돌아왔을 수 있다
        refreshStrip()
        updateStatus()
        main.post { askNext() }
    }

    override fun onPause() {
        super.onPause()
        resumed = false
        Engine.removeListener(this)
        if (::editor.isInitialized) editor.finishPara(true)   // 고치던 문단은 저장
        saveInkNow()
        saveTools()
    }

    /** 뒤로: 고른 것이 있으면 먼저 푼다 */
    @Deprecated("framework API")
    override fun onBackPressed() {
        if (::editor.isInitialized && editor.editingText) editor.finishPara(true)   // 고치던 글은 저장하고 닫는다
        else if (::editor.isInitialized && editor.selected()) editor.clear() else @Suppress("DEPRECATION") super.onBackPressed()
    }

    override fun onDestroy() {
        super.onDestroy()
        // 카메라 앱이 갑자기 꺼지면 안드로이드가 이 화면까지 결과 없이 닫는다: 쪽이 하나도 없는 문서를 남기지 않는다(1065)
        if (isFinishing && ::doc.isInitialized && intent.getStringExtra(EXTRA_START) == START_CAMERA && doc.pages.isEmpty() && Store.isAutoTitle(doc.title)) Store.delete(this, doc)
        if (::pageView.isInitialized) pageView.release()
        thumbPool.shutdown()
    }

    // ───────────── 화면 구성 ─────────────

    private fun buildUi() {
        val ctx = this
        val root = Ui.col(ctx)

        // 윗줄: 제목, 보기, 도구 — 단추는 한 번 만들고, 화면 너비에 따라 한 줄 또는 두 줄로 늘어놓는다(layoutTop)
        backBtn = Ui.icon(ctx, R.drawable.ic_arrow_back, "문서함으로") { finish() }
        titleView = Ui.text(ctx, doc.title, 17f, bold = true).apply {
            maxWidth = Ui.dpi(ctx, 220); isSingleLine = true
            ellipsize = android.text.TextUtils.TruncateAt.END
        }
        subView = Ui.text(ctx, "", 11f, Ui.DIM).apply { isSingleLine = true; ellipsize = android.text.TextUtils.TruncateAt.END }
        // 제목 + 작은 줄(몇 쪽 중 몇 쪽 · 상태). 누르면 이름 바꾸기
        titleBox = Ui.col(ctx).apply {
            setPadding(Ui.dpi(ctx, 6), 0, Ui.dpi(ctx, 14), 0)
            addView(titleView); addView(subView)
            contentDescription = "제목(누르면 이름 바꾸기)"
            setOnClickListener { rename() }
        }
        // 보기: 넓은 화면은 이름이 붙은 나눔 단추(재구성|스캔|원본)
        modeSeg = Ui.Seg(ctx, listOf(R.drawable.ic_format_shapes to "변환본", R.drawable.ic_document_scanner to "스캔",
            R.drawable.ic_image to "원본"), 14f, 40) { i ->
            setViewMode(MODES[i].first)
            updateModeButtons()   // 바꿀 수 없을 때(변환 중 등) 표시를 되돌린다
        }
        // 좁은 화면: 보기 세 단추 대신 하나(누르면 고르기)
        modeMenuBtn = Ui.icon(ctx, R.drawable.ic_format_shapes, "보기 바꾸기") { pickMode(it) }
        for ((t, res, label) in listOf(Triple(PageView.TOOL_SELECT, R.drawable.ic_arrow_selector_tool, "고르기·고치기(글자·도형)"),
                Triple(PageView.TOOL_PEN, R.drawable.ic_stylus, "펜"), Triple(PageView.TOOL_HL, R.drawable.ic_ink_highlighter, "형광펜"),
                Triple(PageView.TOOL_ERASER, R.drawable.ic_ink_eraser, "지우개"), Triple(PageView.TOOL_LASSO, R.drawable.ic_lasso_select, "올가미(필기 고르기)"))) {
            // 켜져 있는 펜·형광펜·지우개를 한 번 더 누르면 그 상자(즐겨찾기·종류·색)가 열린다
            val b = Ui.icon(ctx, res, label) { v ->
                if (pageView.tool == t && t in listOf(PageView.TOOL_PEN, PageView.TOOL_HL, PageView.TOOL_ERASER)) pickPen(v) else setTool(t)
            }
            toolButtons[t] = b
        }
        // 지금 펜 색·굵기를 보여 주는 동그라미 단추(누르면 색·굵기 고르기)
        colorBtn = LinearLayout(ctx).apply {
            gravity = Gravity.CENTER
            contentDescription = "펜 종류·색·굵기"
            if (android.os.Build.VERSION.SDK_INT >= 26) tooltipText = "펜 종류·색·굵기"
            setOnClickListener { pickPen(it) }
        }
        colorDot = View(ctx)
        colorBtn.addView(colorDot, LinearLayout.LayoutParams(Ui.dpi(ctx, 25), Ui.dpi(ctx, 25)))
        // 도구 다섯 + 펜 색을 한 칸에 모은다(어느 것이 도구인지 한눈에)
        toolGroup = Ui.group(ctx)
        toolSlot = FrameLayout(ctx)
        undoBtn = Ui.icon(ctx, R.drawable.ic_undo, "되돌리기") { undo() }
        redoBtn = Ui.icon(ctx, R.drawable.ic_redo, "다시 하기") { redo() }
        val save = { _: View ->
            if (pending()) confirmMove()   // 스캔에 쓰던 필기를 변환한 쪽으로 옮긴 뒤 저장한다
            Saver.dialog(this, doc, index) { saveInkNow() }
        }
        saveIcon = Ui.icon(ctx, R.drawable.ic_download, "저장하기", onClick = save)
        savePrimary = Ui.primary(ctx, R.drawable.ic_download, "저장", save)
        lockBtn = Ui.icon(ctx, R.drawable.ic_lock_open, "화면 고정(확대·이동 막기)") { setLocked(!pageView.locked, tell = true) }
        moreBtn = Ui.icon(ctx, R.drawable.ic_more_vert, "더 보기") { moreMenu() }
        topBox = Ui.col(ctx)
        root.addView(topBox, Ui.lp(-1, -2))
        layoutTop()

        // 고치기 막대(재구성 요소를 고른 뒤): 쪽 위에 떠 있는 칸. 감싼 칸도 함께 보이고 숨는다(Editor는 막대만 켜고 끈다)
        editBar = object : LinearLayout(ctx) {
            override fun setVisibility(v: Int) {
                super.setVisibility(v)
                (parent as? View)?.visibility = v
                if (v == View.VISIBLE) post { placeEditBar() }
            }
        }.apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            setPadding(Ui.dpi(ctx, 6), Ui.dpi(ctx, 4), Ui.dpi(ctx, 6), Ui.dpi(ctx, 4))
        }
        editWrap = HorizontalScrollView(ctx).apply {
            isHorizontalScrollBarEnabled = false
            Ui.floating(this); clipToOutline = true      // 막대가 길어 옆으로 밀어도 양 끝이 둥근 칸 안에 있다
            addView(editBar)
            visibility = View.GONE
        }
        editBar.visibility = View.GONE

        // 선택 막대(올가미로 필기를 고른 뒤): 같은 모양으로 떠 있다
        selBar = Ui.row(ctx).apply {
            setPadding(Ui.dpi(ctx, 4), Ui.dpi(ctx, 4), Ui.dpi(ctx, 6), Ui.dpi(ctx, 4))
        }
        selLabel = Ui.text(ctx, "", 14f, bold = true).apply { setPadding(0, 0, Ui.dpi(ctx, 10), 0) }
        // 닫기는 맨 앞: 좁은 화면에서 막대가 옆으로 밀려도 늘 보인다
        selBar.addView(Ui.icon(ctx, R.drawable.ic_close, "고르기 해제", 40) { pageView.clearSelection() })
        selBar.addView(selLabel)
        for ((res, label, act) in listOf<Triple<Int, String, (View) -> Unit>>(
            Triple(R.drawable.ic_content_copy, "복제") { _ -> pageView.duplicateSelection() },
            Triple(R.drawable.ic_share, "복사") { _ -> Ui.toast(this, "필기 ${pageView.copySelection()}획을 복사했어요. 다른 쪽에서 '더 보기 → 붙여넣기'") },
            Triple(R.drawable.ic_text_increase, "크게") { _ -> pageView.scaleSelection(1.2f) },
            Triple(R.drawable.ic_text_decrease, "작게") { _ -> pageView.scaleSelection(1 / 1.2f) },
            Triple(R.drawable.ic_palette, "색") { v -> pickColorFor(v) },
            Triple(R.drawable.ic_delete, "지우기") { _ -> pageView.deleteSelection() })) {
            selBar.addView(Ui.labeled(ctx, res, label, danger = res == R.drawable.ic_delete) { act(it); updateUndo() })
        }
        selWrap = HorizontalScrollView(ctx).apply {
            isHorizontalScrollBarEnabled = false
            Ui.floating(this); clipToOutline = true
            addView(selBar)
            visibility = View.GONE
        }

        // 쪽
        val frame = FrameLayout(ctx)
        pageView = PageView(ctx).also { it.callback = this }
        frame.addView(pageView, FrameLayout.LayoutParams(-1, -1))
        for (w in listOf(editWrap, selWrap)) frame.addView(w, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.CENTER_HORIZONTAL).apply {
            val q = Ui.dpi(ctx, 14); setMargins(q, Ui.dpi(ctx, 10), q, 0)
        })
        editor = Editor(this, pageView, editBar) { msg -> busyMsg = msg; updateStatus(); updateUndo() }
        editor.onHistory = { updateUndo() }
        editor.pickImage = {
            startActivityForResult(Intent.createChooser(Intent(Intent.ACTION_GET_CONTENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE), "넣을 그림 고르기"), REQ_INSERT)
        }
        statusBox = Ui.col(ctx).apply {
            Ui.floating(this, Ui.ACCENT)      // 흰 종이 위에 뜨는 알림: 종이와 섞이지 않게 잉크색
            setPadding(Ui.dpi(ctx, 16), Ui.dpi(ctx, 8), Ui.dpi(ctx, 16), Ui.dpi(ctx, 8))
        }
        status = Ui.text(ctx, "", 13f, Ui.ON_ACCENT)
        statusBox.addView(status)
        frame.addView(statusBox, FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply {
            bottomMargin = Ui.dpi(ctx, 14); leftMargin = Ui.dpi(ctx, 28); rightMargin = Ui.dpi(ctx, 28)
        })
        // 변환이 끝났다는 알림: 확인을 눌러야 변환한 쪽으로 넘어간다(쓰던 획이 끊기지 않게 창 대신 띠로)
        moveBar = Ui.row(ctx).apply {
            Ui.floating(this)
            setPadding(Ui.dpi(ctx, 18), Ui.dpi(ctx, 8), Ui.dpi(ctx, 8), Ui.dpi(ctx, 8))
            moveText = Ui.text(ctx, "", 14f, bold = true)
            addView(moveText, Ui.lp().apply { marginEnd = Ui.dpi(ctx, 14) })
            addView(Ui.button(ctx, "확인", 0) { confirmMove() }, LinearLayout.LayoutParams(-2, Ui.dpi(ctx, 40)))
            visibility = View.GONE
        }
        frame.addView(moveBar, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.CENTER_HORIZONTAL).apply { topMargin = Ui.dpi(ctx, 12) })
        // 가운데: [왼쪽 칸] 쪽 [오른쪽 칸], 아래 칸 — 쪽 띠(미리보기·넘기기)는 아래·왼쪽·오른쪽 어디에나 붙일 수 있다
        val middle = Ui.row(ctx, Gravity.TOP)
        leftSlot = FrameLayout(ctx); rightSlot = FrameLayout(ctx); bottomSlot = FrameLayout(ctx)
        middle.addView(leftSlot, LinearLayout.LayoutParams(-2, -1))
        middle.addView(frame, LinearLayout.LayoutParams(0, -1, 1f))
        middle.addView(rightSlot, LinearLayout.LayoutParams(-2, -1))
        root.addView(middle, Ui.lp(-1, 0, 1f))
        root.addView(toolSlot, Ui.lp(-1, -2))
        pageBar = PageBar(ctx, { if (it != index) showPage(it) }) { if (doc.pages.isNotEmpty()) PagePicker(this@DocActivity, doc, index) { showPage(it) }.show() }
        root.addView(pageBar, LinearLayout.LayoutParams(-1, Ui.dpi(ctx, 40)).apply { val e = Ui.dpi(ctx, 16); setMargins(e, Ui.dpi(ctx, 2), e, 0) })
        root.addView(bottomSlot, Ui.lp(-1, -2))
        // 알약 하나에 ◁ 3쪽 / 8쪽 ▷ (사용자가 그린 모양). 가운데를 누르면 쪽 번호로 바로 간다
        prevBtn = Ui.icon(ctx, R.drawable.ic_chevron_left, "앞 쪽", 40) { if (index > 0) showPage(index - 1) }
        nextBtn = Ui.icon(ctx, R.drawable.ic_chevron_right, "다음 쪽", 40) { if (index < doc.pages.size - 1) showPage(index + 1) }
        turnText = Ui.press(Ui.text(ctx, "", 14f, bold = true)).apply { gravity = Gravity.CENTER; setOnClickListener { if (doc.pages.isNotEmpty()) PagePicker(this@DocActivity, doc, index) { showPage(it) }.show() } }
        turnPill = Ui.row(ctx).apply {
            background = Ui.Snip(Ui.SURFACE2, Ui.dp(ctx, 12f), Ui.dp(ctx, 11f))
            addView(prevBtn, LinearLayout.LayoutParams(Ui.dpi(ctx, 56), -1))
            addView(turnText, LinearLayout.LayoutParams(0, -1, 1f))
            addView(nextBtn, LinearLayout.LayoutParams(Ui.dpi(ctx, 56), -1))
        }
        root.addView(turnPill, root.indexOfChild(bottomSlot), LinearLayout.LayoutParams(minOf(Ui.dpi(ctx, 300), resources.displayMetrics.widthPixels - Ui.dpi(ctx, 32)), Ui.dpi(ctx, 36)).apply {
            gravity = Gravity.CENTER_HORIZONTAL; topMargin = Ui.dpi(ctx, 4)
        })
        strip = Ui.row(ctx)
        statusFrame = frame
        buildProgPanel()
        dock = getPreferences(MODE_PRIVATE).getInt("dock", DOCK_BOTTOM)
        applyDock()
        statusBox.setOnClickListener {
            val p = current()
            if (p?.status == Page.STATUS_ASK) { askLater.remove(p.id); askNext() } else statusTapped()
        }

        val base = FrameLayout(ctx).apply { setBackgroundColor(Ui.BG) }
        base.addView(root, FrameLayout.LayoutParams(-1, -1))
        setContentView(base)
    }

    /** 좁은 화면에서 필기 도구가 놓이는 자리(쪽 아래) */
    private lateinit var toolSlot: FrameLayout

    // ───────────── 쪽 띠 붙이기(아래·왼쪽·오른쪽) ─────────────

    private lateinit var leftSlot: FrameLayout
    private lateinit var rightSlot: FrameLayout
    private lateinit var bottomSlot: FrameLayout
    private lateinit var statusFrame: FrameLayout
    private var dock = DOCK_BOTTOM

    private lateinit var pageBar: PageBar
    private lateinit var prevBtn: View
    private lateinit var nextBtn: View
    private lateinit var turnText: TextView
    private lateinit var turnPill: LinearLayout

    /** 쪽 넘기기를 설정대로: 바 아니면 단추. 한 쪽뿐이면 둘 다 감춘다 */
    private fun updateTurn() {
        if (!::pageBar.isInitialized) return
        val many = doc.pages.size > 1
        val style = Settings.turnStyle(this)
        pageBar.visibility = if (style != Settings.TURN_BUTTONS && many) View.VISIBLE else View.GONE
        pageBar.pill = style == Settings.TURN_DRAG
        pageBar.set(index, doc.pages.size)
        turnPill.visibility = if (style == Settings.TURN_BUTTONS && many) View.VISIBLE else View.GONE
        turnText.text = "${index + 1}쪽 / ${doc.pages.size}쪽"
        turnText.contentDescription = "${doc.pages.size}쪽 중 ${index + 1}쪽, 누르면 다른 쪽으로 가기"
        for ((b, ok) in listOf(prevBtn to (index > 0), nextBtn to (index < doc.pages.size - 1))) {
            b.isEnabled = ok; b.alpha = if (ok) 1f else 0.3f
        }
    }

    override fun canTurn(dir: Int): Boolean? = if (Settings.swipeTurn(this)) index + dir in doc.pages.indices else null
    override fun onTurn(dir: Int) { if (index + dir in doc.pages.indices) showPage(index + dir) }

    private fun setDock(d: Int) {
        dock = d
        getPreferences(MODE_PRIVATE).edit().putInt("dock", d).apply()
        applyDock()
    }

    private fun askDock() {
        val at = listOf(DOCK_BOTTOM, DOCK_LEFT, DOCK_RIGHT)
        Ui.choose(this, "쪽 목록을 어디에 둘까요?", listOf("아래", "왼쪽", "오른쪽").mapIndexed { i, n -> if (at[i] == dock) "$n (지금)" else n }) { i -> if (at[i] != dock) setDock(at[i]) }
    }

    private fun applyDock() {
        val ctx = this
        for (slot in listOf(leftSlot, rightSlot, bottomSlot)) slot.removeAllViews()
        (strip.parent as? ViewGroup)?.removeView(strip)
        val side = dock != DOCK_BOTTOM
        bottomWrap = null
        strip.orientation = if (side) LinearLayout.VERTICAL else LinearLayout.HORIZONTAL
        val panel: LinearLayout
        // 자리는 단추로만 바꾼다(1064, 사용자: 쪽을 넘겨 보려고 밀 때마다 옆으로 가 버리고, 아래로 되돌리는 법을 찾을 수 없었다)
        val move = Ui.icon(ctx, when (dock) { DOCK_LEFT -> R.drawable.ic_dock_to_right; DOCK_RIGHT -> R.drawable.ic_dock_to_left; else -> R.drawable.ic_dock_to_bottom },
            "쪽 목록 자리 바꾸기", 40) { askDock() }
        if (side) {
            panel = Ui.col(ctx).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(Ui.dpi(ctx, 4), Ui.dpi(ctx, 4), Ui.dpi(ctx, 4), Ui.dpi(ctx, 10))
            }
            val sc = android.widget.ScrollView(ctx).apply { isVerticalScrollBarEnabled = false; addView(strip) }
            panel.addView(sc, LinearLayout.LayoutParams(-2, 0, 1f))
            panel.addView(move)
            (if (dock == DOCK_LEFT) leftSlot else rightSlot).addView(panel, FrameLayout.LayoutParams(Ui.dpi(ctx, 72), -1))
        } else {
            panel = Ui.row(ctx).apply {
                setPadding(Ui.dpi(ctx, 12), Ui.dpi(ctx, 6), Ui.dpi(ctx, 16), Ui.dpi(ctx, 10))
            }
            val sc = HorizontalScrollView(ctx).apply { addView(strip); isHorizontalScrollBarEnabled = false }
            panel.addView(sc, Ui.lp(0, -2, 1f))
            panel.addView(move, LinearLayout.LayoutParams(Ui.dpi(ctx, 36), Ui.dpi(ctx, 40)))
            if (narrow()) {
                // 좁은 화면: 진행판을 띠 안에 끼우면 띠가 잘린다 → 띠 위에 한 줄로
                val col = Ui.col(ctx)
                bottomWrap = col
                col.addView(panel, LinearLayout.LayoutParams(-1, -2))
                bottomSlot.addView(col, FrameLayout.LayoutParams(-1, -2))
            } else bottomSlot.addView(panel, FrameLayout.LayoutParams(-1, -2))
        }
        // 변환 진행판: 쪽 띠가 아래에 있으면 띠 왼쪽에, 옆에 있으면 맨 아래 줄에 크게
        (progPanel.parent as? ViewGroup)?.removeView(progPanel)
        val nar = narrow()
        val m = Ui.dpi(ctx, 12)
        if (!side && nar) bottomWrap?.addView(progPanel, 0, LinearLayout.LayoutParams(-1, -2).apply { val e = Ui.dpi(ctx, 16); setMargins(e, Ui.dpi(ctx, 4), e, Ui.dpi(ctx, 8)) })
        else if (side) bottomSlot.addView(progPanel, FrameLayout.LayoutParams(-1, -2).apply { setMargins(m, 0, m, m) })
        else panel.addView(progPanel, 0, LinearLayout.LayoutParams(Ui.dpi(ctx, 300), -2).apply { marginEnd = m })
        placeStatus()
    }

    // ───────────── 변환 진행판 ─────────────

    private lateinit var progPanel: LinearLayout
    private lateinit var progTitle: TextView
    private lateinit var progPct: TextView
    private lateinit var progStop: TextView
    private var progPage: Page? = null
    private lateinit var progBar: android.widget.ProgressBar
    private lateinit var progDetail: TextView
    private var bottomWrap: LinearLayout? = null

    private fun askStop(q: Page? = progPage) {
        val p = q ?: return
        AlertDialog.Builder(this).say("${doc.pages.indexOf(p) + 1}쪽의 변환을 멈출까요? 스캔과 필기는 그대로 있고, 나중에 다시 변환할 수 있어요.")
            .setPositiveButton("멈추기") { _, _ -> Engine.stop(this, doc, p) }
            .setNegativeButton("계속하기", null)
            .apply {
                // 쪽이 많은 PDF를 한꺼번에 변환하다 그만두고 싶을 때
                val busy = doc.pages.count { it.status == Page.STATUS_QUEUED || it.status == Page.STATUS_RUNNING }
                if (busy > 1) setNeutralButton("${busy}쪽 모두 멈추기") { _, _ -> Engine.stopAll(this@DocActivity, doc); refreshStrip() }
            }.show()
    }

    private fun buildProgPanel() {
        val ctx = this
        progPanel = Ui.press(Ui.col(ctx)).apply {
            background = Ui.round(Ui.SURFACE, Ui.dp(ctx, 20f))
            setPadding(Ui.dpi(ctx, 16), Ui.dpi(ctx, 12), Ui.dpi(ctx, 16), Ui.dpi(ctx, 13))
            visibility = View.GONE
            // 다른 쪽을 변환하는 중이라는 한 줄을 누르면 그 쪽으로(1064, 사용자)
            setOnClickListener { if (progPanel.tag == true && !progFailed) goRunning(progPage) else statusTapped() }
        }
        val head = Ui.row(ctx)
        progTitle = Ui.text(ctx, "", 16f, bold = true)
        progPct = Ui.text(ctx, "", 16f, Ui.KEY, bold = true)
        progStop = Ui.text(ctx, "멈추기", 13f, Ui.DIM, bold = true).apply {
            setPadding(Ui.dpi(ctx, 12), Ui.dpi(ctx, 6), 0, Ui.dpi(ctx, 6))
            contentDescription = "변환 멈추기"
            setOnClickListener { if (progFailed) statusTapped() else askStop() }
        }
        head.addView(progTitle, Ui.lp(0, -2, 1f)); head.addView(progPct); head.addView(progStop)
        progBar = Ui.bar(ctx)
        progDetail = Ui.text(ctx, "", 13f, Ui.DIM)
        progPanel.addView(head, Ui.lp(-1, -2))
        progPanel.addView(progBar, LinearLayout.LayoutParams(-1, Ui.dpi(ctx, 5)).apply { topMargin = Ui.dpi(ctx, 9); bottomMargin = Ui.dpi(ctx, 7) })
        progPanel.addView(progDetail, Ui.lp(-1, -2))
    }

    /** 변환 단계 이름(엔진이 주는 이름) → 쉬운 설명 */
    private fun stepInfo(label: String): String = when {
        label.startsWith("준비") -> "사진을 여는 중이에요"
        label.startsWith("용지") -> "종이를 반듯하게 펴고 있어요"
        label.startsWith("수식") -> "수식을 찾고 있어요"
        label.startsWith("색") -> "글자와 바탕의 색을 나누고 있어요"
        label.startsWith("글자 읽기") -> "글자를 읽고 있어요"
        label.startsWith("글꼴") -> "닮은 글꼴을 고르고 있어요"
        label.startsWith("다시 읽기") -> "헷갈리는 줄을 다시 읽고 있어요"
        label.startsWith("문맥") -> "읽은 낱말이 맞는지 살피고 있어요"
        label.startsWith("조각") || label.startsWith("빠진") -> "빠진 글이 없는지 찾고 있어요"
        label.startsWith("마지막") -> "원본과 견주어 확인하고 있어요"
        label.startsWith("저장") -> "마무리하고 있어요"
        label.startsWith("도형") -> "상자와 선, 그림을 그리고 있어요"
        else -> "변환하고 있어요"
    }

    private var progFailed = false

    /** 진행 막대를 쉬지 않고 올린다(1063). 단계 소식은 몇십 초에 한 번이라 그 사이는 여기서 */
    private var ticking = false
    private val tick = object : Runnable {
        override fun run() {
            val p = progPage
            val v = if (p == null || !resumed) null else Engine.progress(doc.id, p.id)
            if (v == null) { ticking = false; return }
            progBar.progress = (v.first * 4000).toInt()
            val s = "${(v.first * 100).toInt()}%"
            if (progPct.text.toString() != s) {
                progPct.text = s
                wholeText().let { if (it.isNotEmpty() && progDetail.text.toString() != it) progDetail.text = it }
                (strip.getChildAt(doc.pages.indexOf(p)) as? FrameLayout)?.let { showLabel(it, p!!) }
            }
            progBar.postDelayed(this, 100)
        }
    }
    /** 문서 전체의 진행(1063, 사용자). 한 쪽짜리면 쪽의 진행과 같으므로 적지 않는다 */
    private fun wholeText(): String {
        val (done, n, f) = Engine.whole(doc)
        val some = doc.pages.any { it.status == Page.STATUS_FAILED }
        return if (n < 2) "" else "${if (some) "변환할" else "전체"} ${n}쪽 중 ${done}쪽 끝남, ${(f * 100).toInt()}%"
    }

    private fun goRunning(p: Page?) {
        val i = doc.pages.indexOfFirst { it.id == p?.id }
        if (i >= 0 && i != index) showPage(i)
    }

    /** 변환 알림을 눌렀다: 지금 변환하는 쪽으로. 막 끝났으면 알림이 가리키던 쪽 */
    private fun fromNote(i: Intent) {
        val id = i.getStringExtra(EXTRA_PAGE) ?: return
        if (current()?.let { Engine.progress(doc.id, it.id) } != null) return        // 이미 변환 중인 쪽을 보고 있다
        goRunning(doc.pages.firstOrNull { Engine.progress(doc.id, it.id) != null } ?: doc.pages.firstOrNull { it.id == id })
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        val id = intent.getStringExtra(EXTRA_DOC) ?: return
        if (id == doc.id) fromNote(intent)
        else startActivity(Intent(this, DocActivity::class.java).putExtras(intent))
    }

    private fun tickOn() { if (!ticking) { ticking = true; progBar.postDelayed(tick, 100) } }

    private fun updateProgPanel() {
        if (!::progPanel.isInitialized) return
        val cur = current()
        // 보고 있는 쪽이 변환 중이면 그 쪽, 아니면 이 묶음에서 변환 중인 다른 쪽
        val runP = cur?.takeIf { Engine.progress(doc.id, it.id) != null }
            ?: doc.pages.firstOrNull { Engine.progress(doc.id, it.id) != null }
        val waiting = doc.pages.count { it.status == Page.STATUS_QUEUED }
        // 아직 펴지도 않은 쪽에는 필기할 수 없으니 도구 대신 진행판만 보인다
        toolSlot.visibility = if (narrow() && cur != null && !(cur.scannable || cur.done)) View.GONE else View.VISIBLE
        // 이 쪽이 멈췄거나 안 됐으면 쪽을 가리지 않게 같은 자리에서 알리고, 바로 다시 할 수 있게 한다
        progFailed = cur?.status == Page.STATUS_FAILED && runP !== cur
        progStop.text = if (progFailed) "다시 변환" else "멈추기"
        progStop.contentDescription = if (progFailed) "다시 변환" else "변환 멈추기"
        progStop.setTextColor(if (progFailed) Ui.KEY else Ui.DIM); progStop.textSize = if (progFailed) 15f else 13f
        progBar.visibility = if (progFailed) View.GONE else View.VISIBLE
        progPct.visibility = progBar.visibility
        if (runP == null && !progFailed) { progPanel.visibility = View.GONE; return }
        if (progFailed) {
            progPanel.visibility = View.VISIBLE
            progPage = null
            progTitle.text = if ("멈췄" in cur!!.message || "멈춰" in cur.message) "변환이 멈췄어요" else "변환하지 못했어요"
            val why = cur.message.substringBefore(" 쪽 메뉴의").trim()
            progDetail.text = why
            progDetail.visibility = if (why.isEmpty() || why == progTitle.text.toString()) View.GONE else View.VISIBLE
            shapePanel(false)
            return
        }
        if (runP == null) return
        val (frac, label) = Engine.progress(doc.id, runP.id) ?: return
        val explain = stepInfo(label)
        val k = doc.pages.indexOf(runP) + 1
        progPanel.visibility = View.VISIBLE
        progPage = runP
        progTitle.text = explain
        progPct.text = "${(frac * 100).toInt()}%"
        progBar.progress = (frac * 4000).toInt()
        tickOn()
        progDetail.text = wholeText()
        // 다른 쪽을 변환하는 중이면 판 없이 얇은 한 줄로만(보고 있는 쪽을 방해하지 않게)
        val slim = runP !== cur
        if (slim) progTitle.text = "${k}쪽을 변환하고 있어요 ›"
        progPanel.contentDescription = if (slim) "${k}쪽으로 가기" else null
        progDetail.visibility = if (progDetail.text.isEmpty()) View.GONE else View.VISIBLE
        shapePanel(slim)
    }

    /** 진행 칸의 모양: 보고 있는 쪽이면 넉넉한 칸, 다른 쪽이면 얇은 한 줄 */
    private fun shapePanel(slim: Boolean) {
        if (progPanel.tag != slim) {
            progPanel.tag = slim
            progPanel.background = if (slim) null else Ui.round(Ui.SURFACE, Ui.dp(this, 20f))
            val h = Ui.dpi(this, if (slim) 4 else 16)
            progPanel.setPadding(h, Ui.dpi(this, if (slim) 4 else 12), h, Ui.dpi(this, if (slim) 0 else 13))
            for (v in listOf(progTitle, progPct)) v.textSize = if (slim) 13f else 16f
            (progBar.layoutParams as LinearLayout.LayoutParams).apply { topMargin = Ui.dpi(this@DocActivity, if (slim) 5 else 9); bottomMargin = Ui.dpi(this@DocActivity, if (slim) 2 else 7) }
            progBar.requestLayout()
        }
    }

    private fun placeStatus() {
        val lp = statusBox.layoutParams as? FrameLayout.LayoutParams ?: return
        lp.gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        lp.marginStart = Ui.dpi(this, 28); lp.marginEnd = Ui.dpi(this, 28)
        statusBox.layoutParams = lp
    }

    // ───────────── 윗줄 늘어놓기(넓은 화면 한 줄 / 좁은 화면 두 줄) ─────────────

    private lateinit var topBox: LinearLayout
    private lateinit var backBtn: View
    private lateinit var modeMenuBtn: android.widget.ImageButton
    private lateinit var colorBtn: LinearLayout
    /** 폴드 바깥 화면·보통 폰처럼 좁은 화면(단추가 한 줄에 다 안 들어감) */
    private fun narrow() = resources.configuration.screenWidthDp < 600

    /** 태블릿 가로처럼 아주 넓은 화면: 보기 단추에 이름을 붙이고 저장을 큰 단추로 */
    private fun roomy() = resources.configuration.screenWidthDp >= 1100

    /**
     * 넓은 화면(한 줄): ← 제목/작은 줄, [재구성|스캔|원본], [도구 다섯 + 펜 색 | ↶ ↷], [저장], ⋮
     * 중간(세로 태블릿 등): 보기는 한 단추(누르면 고르기), 저장은 아이콘
     * 좁은 화면: 윗줄은 ← 제목 [보기][저장][더 보기]뿐이고 도구 막대는 쪽 아래(toolSlot). 쪽 추가는 쪽 띠 끝의 +
     */
    private fun layoutTop() {
        val ctx = this
        val nar = narrow()
        val big = roomy()
        val sz = if (nar) 40 else 44
        val all = listOf(backBtn, titleBox, modeMenuBtn, modeSeg, colorBtn, undoBtn, redoBtn, toolGroup, saveIcon, savePrimary, moreBtn, lockBtn) +
            toolButtons.values
        for (v in all) (v.parent as? ViewGroup)?.removeView(v)
        topBox.removeAllViews()
        fun row() = Ui.row(ctx).apply { setPadding(Ui.dpi(ctx, 8), Ui.dpi(ctx, 8), Ui.dpi(ctx, 8), Ui.dpi(ctx, 4)) }
        fun put(r: LinearLayout, v: View, s: Int = sz) = r.addView(v, LinearLayout.LayoutParams(Ui.dpi(ctx, s), Ui.dpi(ctx, s)))
        fun gap(r: LinearLayout, d: Int) = r.addView(View(ctx), LinearLayout.LayoutParams(Ui.dpi(ctx, d), 1))
        fun spring(r: LinearLayout) = r.addView(View(ctx), LinearLayout.LayoutParams(0, 1, 1f))
        // 도구 막대 안에: 도구 다섯 + 펜 색 | 되돌리기. 좁은 화면은 쪽 아래에 화면 너비만큼, 넓은 화면은 윗줄에
        toolGroup.removeAllViews(); toolSlot.removeAllViews()
        for (v in toolButtons.values + colorBtn + null + undoBtn + redoBtn) {
            if (v == null) toolGroup.addView(View(ctx).apply { setBackgroundColor(Ui.LINE) },
                LinearLayout.LayoutParams(Ui.dpi(ctx, 1), Ui.dpi(ctx, 24)).apply { marginStart = Ui.dpi(ctx, 3); marginEnd = Ui.dpi(ctx, 3) })
            else toolGroup.addView(v, if (nar) LinearLayout.LayoutParams(0, Ui.dpi(ctx, 44), 1f) else LinearLayout.LayoutParams(Ui.dpi(ctx, 44), Ui.dpi(ctx, 44)))
        }
        subView.visibility = if (nar) View.GONE else View.VISIBLE
        if (nar) {
            titleView.maxWidth = Int.MAX_VALUE
            val r1 = row()
            put(r1, backBtn)
            r1.addView(titleBox, Ui.lp(0, -2, 1f))
            put(r1, modeMenuBtn); put(r1, lockBtn)
            put(r1, saveIcon); put(r1, moreBtn)
            topBox.addView(r1, Ui.lp(-1, -2))
            toolSlot.addView(toolGroup, FrameLayout.LayoutParams(-1, -2).apply {
                val m = Ui.dpi(ctx, 16); setMargins(m, Ui.dpi(ctx, 8), m, Ui.dpi(ctx, 8))
            })
        } else {
            titleView.maxWidth = Ui.dpi(ctx, if (big) 240 else 170)
            val r = row()
            put(r, backBtn)
            r.addView(titleBox, Ui.lp())
            if (big) r.addView(modeSeg, Ui.lp()) else put(r, modeMenuBtn)
            gap(r, if (big) 16 else 6)
            r.addView(toolGroup, Ui.lp())
            spring(r)
            put(r, lockBtn)
            if (big) r.addView(savePrimary, LinearLayout.LayoutParams(-2, Ui.dpi(ctx, 40)).apply {
                marginStart = Ui.dpi(ctx, 6); marginEnd = Ui.dpi(ctx, 4)
            }) else put(r, saveIcon)
            put(r, moreBtn)
            topBox.addView(r, Ui.lp(-1, -2))
        }
        updateModeButtons()
    }

    /** 좁은 화면의 보기 단추: 재구성·스캔·원본 중 고르기 */
    private fun pickMode(anchor: View) {
        val row = Ui.row(this)
        var pw: android.widget.PopupWindow? = null
        for ((m, res, label) in MODES) row.addView(Ui.tile(this, res, label.removeSuffix(" 보기"), m == pageView.mode) { pw?.dismiss(); setViewMode(m) }.also {
            it.contentDescription = label
            if (m != pageView.mode) it.background = null      // 고른 것만 칠한다
        }, LinearLayout.LayoutParams(Ui.dpi(this, 80), -2).apply { if (row.childCount > 0) marginStart = Ui.dpi(this@DocActivity, 4) })
        pw = Ui.popup(anchor, row)
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        // 다크 모드를 켜고 끄면 색을 다시 골라 화면을 새로 만든다(보던 쪽은 onSaveInstanceState로 이어짐)
        if (Ui.isNight(this) != night) { recreate(); return }
        // 폴드를 접거나 펴면 화면 너비가 바뀐다: 윗줄과 쪽 띠를 다시 늘어놓는다
        if (::topBox.isInitialized) { layoutTop(); applyDock(); onSelectionChanged(selCount) }
    }

    private fun sep() = View(this).apply {
        setBackgroundColor(Ui.LINE)
        layoutParams = LinearLayout.LayoutParams(Ui.dpi(context, 1), Ui.dpi(context, 26)).apply {
            marginStart = Ui.dpi(context, 6); marginEnd = Ui.dpi(context, 8)
        }
    }

    // ───────────── 쪽 보기 ─────────────

    private fun current(): Page? = doc.pages.getOrNull(index)

    private fun showPage(i: Int) {
        if (doc.pages.isEmpty()) {
            index = 0
            pageView.setPage(null, null, null, 0, 0, PageView.Mode.PHOTO, mutableListOf())
            editor.setPage(doc, null)
            updateCounter(); updateStatus(); refreshStrip()
            return
        }
        saveInkNow()
        index = i.coerceIn(0, doc.pages.size - 1)
        val p = doc.pages[index]
        // 빠른 스캔에 아직 쓴 것이 없으면 다듬은 스캔으로 바로 바꾼다. 쓴 것이 있으면 변환이 끝나 확인을 누를 때 옮긴다
        if (p.onQuick && p.scanReady && Ink.load(p.ink(doc)).isEmpty()) { p.onQuick = false; Store.save(doc) }
        if (p.done && p.onQuick) moving.add(p.id)
        val wait = p.done && p.id in moving
        val mode = when {
            wait -> PageView.Mode.SCAN
            !p.done && p.scannable -> PageView.Mode.SCAN
            !p.done -> PageView.Mode.PHOTO
            p.bg == Page.BG_SCAN -> PageView.Mode.SCAN
            else -> PageView.Mode.VECTOR
        }
        pageView.setPage(p.pdf(doc), p.viewScan(doc), p.src(doc), p.inkW, p.inkH, mode, Ink.load(p.ink(doc)),
            p.sourcePdf(doc), p.pdfIndex, if (p.kind == Page.KIND_NOTE) p.paper.ifEmpty { "plain" } else "")
        editor.setPage(doc, if (wait) null else p)
        if (mode != PageView.Mode.VECTOR && pageView.tool == PageView.TOOL_SELECT) setTool(PageView.TOOL_PEN)
        shownPage = p.id
        shownStatus = p.stage
        updateMoveBar()
        updateModeButtons(); updateCounter(); updateStatus(); updateUndo(); highlightStrip()
        // 고치기 준비: 이 쪽의 글꼴(쓰인 글자만 남긴 것)을 뒤에서 미리 만들어 기억해 둔다 → 첫 고치기부터 빠르게
        if (p.done && p.svg(doc).exists() && warmed.add(p.id)) {
            val dir = p.dir(doc)
            Engine.background({ Pipeline.warmEdit(this, dir) }) {}
        }
        if (p.done && !wait && p.spread > 0 && !p.spreadAsked && doc.splitAll != "keep") askSplit(p)
        if (p.status == Page.STATUS_ASK) { askLater.remove(p.id); askNext() }
    }

    // ───────────── 변환이 끝난 뒤: 스캔에 쓰던 필기를 변환한 쪽으로 ─────────────

    private lateinit var moveBar: LinearLayout
    private lateinit var moveText: TextView
    private val moving = HashSet<String>()   // 변환은 끝났지만 아직 '확인'을 누르지 않은 쪽(스캔 보기에 머문다)

    private fun pending() = current()?.let { it.done && it.id in moving } == true

    private fun updateMoveBar() {
        val on = pending()
        moveBar.visibility = if (on) View.VISIBLE else View.GONE
        if (on) moveText.text = if (pageView.strokes.isEmpty()) "변환이 끝났어요" else "변환이 끝났어요. 필기도 함께 옮겨요"
        val p = current()
        pageView.hideInk = p != null && p.done && !on && !p.isSheet && !p.inkOnScan && pageView.mode == PageView.Mode.SCAN
    }

    private fun confirmMove() {
        val p = current() ?: return
        saveInkNow()
        shownPage = null   // 옮긴 필기를 옛 자리의 것으로 덮어쓰지 않게
        moving.remove(p.id)
        Ink.settle(doc, p)
        p.bg = Page.BG_VECTOR
        Store.save(doc)
        showPage(index)
        refreshThumb(p)
    }

    override fun onInkBlocked() {
        Ui.toast(this, "필기는 변환한 쪽에 있어요. 스캔에도 쓰려면 '더 보기 → 스캔에도 필기 보이기'를 켜세요")
    }
    private val warmed = HashSet<String>()

    private var asking = false
    private val askLater = HashSet<String>()   // 답하지 않고 닫은 쪽. 그 쪽을 다시 열거나 알림을 누르면 또 묻는다

    /** 답을 기다리는 쪽이 있으면 묻는다(보고 있는 쪽 먼저). 쓰는 중이면 손을 뗀 뒤에 */
    private fun askNext() {
        if (asking || isFinishing || !resumed) return
        val p = current()?.takeIf { it.status == Page.STATUS_ASK && it.id !in askLater }
            ?: doc.pages.firstOrNull { it.status == Page.STATUS_ASK && it.id !in askLater } ?: return
        if (pageView.busyDrawing) { main.postDelayed({ askNext() }, 1500); return }
        when (doc.splitAll) {
            "split" -> splitPage(p)
            "keep" -> keepWhole(p)
            else -> askSplit(p)
        }
    }

    private fun keepWhole(p: Page) {
        p.spreadAsked = true
        if (p.status == Page.STATUS_ASK) Engine.enqueue(this, doc, p) else Store.save(doc)
        main.post { askNext() }
    }

    /** 펼친 책 두 쪽으로 보이는 쪽: 변환하기 전에 왼쪽·오른쪽으로 나눌지 묻는다. 나눌 줄은 끌어서 옮길 수 있다 */
    private fun askSplit(p: Page) {
        if (asking) return
        val bmp = decodeSmall(p.viewScan(doc), 500) ?: run { keepWhole(p); return }
        asking = true
        val v = SplitView(this, bmp, p.spread.toFloat())
        val all = android.widget.CheckBox(this).apply { text = "이 문서의 다른 쪽도 똑같이 하기"; textSize = 14f; setTextColor(Ui.ON) }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val q = Ui.dpi(context, 20); setPadding(q, q / 3, q, 0)
            addView(TextView(context).apply {
                filters = Ui.wholeWords; textSize = 14f; setTextColor(Ui.DIM)
                text = if (p.done) "책처럼 두 쪽이 펼쳐진 것 같아요. 나누면 다시 변환하고, 고친 글자는 옮겨지지 않아요."
                    else "책처럼 두 쪽이 펼쳐진 것 같아요. 나누면 글자 순서가 더 정확해요. 빨간 줄을 끌면 나눌 자리가 바뀌어요."
            })
            addView(v, LinearLayout.LayoutParams(-1, -2).apply { topMargin = q / 2 })
            if (doc.pages.size > 1 && !p.done) addView(all, LinearLayout.LayoutParams(-1, -2).apply { topMargin = q / 3 })
        }
        var answered = false
        AlertDialog.Builder(this).setTitle("두 쪽으로 나눌까요?").setView(box)
            .setPositiveButton("두 쪽으로 나누기") { _, _ ->
                answered = true; asking = false
                if (all.isChecked) doc.splitAll = "split"
                splitPage(p, v.at.toDouble())
            }
            .setNegativeButton("한 쪽으로 두기") { _, _ ->
                answered = true; asking = false
                if (all.isChecked) doc.splitAll = "keep"
                keepWhole(p)
            }
            .setOnDismissListener {
                if (!answered) {
                    asking = false
                    if (p.done) { p.spreadAsked = true; Store.save(doc) } else askLater.add(p.id)
                    main.post { askNext() }
                }
            }.show()
    }

    /** 두 쪽으로 나누기(직접): 스캔 위에서 나눌 줄을 끌어 정한다 */
    private fun splitByHand(p: Page) {
        if (!p.scannable) { Ui.toast(this, "스캔을 만드는 중이에요. 조금 뒤에 나눌 수 있어요"); return }
        if (pending()) confirmMove()
        val bmp = decodeSmall(p.viewScan(doc), 500) ?: run { Ui.toast(this, "스캔 그림을 읽지 못했어요"); return }
        val v = SplitView(this, bmp, if (p.spread > 0) p.spread.toFloat() else 0.5f)
        AlertDialog.Builder(this).setTitle("나눌 자리를 끌어서 맞춰 주세요").setView(FrameLayout(this).apply {
            val q = Ui.dpi(context, 16); setPadding(q, q / 2, q, 0)
            addView(v, FrameLayout.LayoutParams(-1, -2, Gravity.CENTER))
        }).setPositiveButton("두 쪽으로 나누기") { _, _ -> splitPage(p, v.at.toDouble()) }
            .setNegativeButton("취소", null).show()
    }

    // ───────────── 고른 부분만 가까이서 다시 찍기 ─────────────

    /** 스캔 위에 4:3 상자를 놓아 다시 찍을 곳을 고른다 */
    private fun pickPart(p: Page) {
        val bmp = decodeSmall(p.scan(doc), 1100) ?: run { Ui.toast(this, "스캔 그림을 읽지 못했어요"); return }
        val v = PartView(this, bmp)
        val turn = TextView(this).apply {
            text = "상자 세우기"; textSize = 15f; setTextColor(Ui.SELECT); gravity = Gravity.CENTER
            minHeight = Ui.dpi(context, 48); setPadding(Ui.dpi(context, 16), 0, Ui.dpi(context, 16), 0)
            Ui.press(this)
            setOnClickListener { v.turn(); text = if (v.tall) "상자 눕히기" else "상자 세우기" }
        }
        AlertDialog.Builder(this).setTitle("다시 찍을 곳을 골라 주세요").setView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val q = Ui.dpi(context, 16); setPadding(q, q / 2, q, 0)
            addView(TextView(context).apply {
                filters = Ui.wholeWords; textSize = 14f; setTextColor(Ui.DIM)
                text = "상자를 끌어 옮기고, 모서리를 끌면 크기가 바뀌어요. 작게 고를수록 더 또렷하게 찍혀요."
            })
            addView(v, LinearLayout.LayoutParams(-1, -2).apply { topMargin = q / 2 })
            addView(turn, LinearLayout.LayoutParams(-2, -2).apply { gravity = Gravity.CENTER_HORIZONTAL })
        }).setPositiveButton("찍으러 가기") { _, _ -> shootPart(p, v.part()) }.setNegativeButton("취소", null).show()
    }

    private fun shootPart(p: Page, b: FloatArray) {
        val thumb = File(cacheDir, "part.jpg")
        try {
            val s = decodeSmall(p.scan(doc), 1600)!!
            val x = (b[0] * s.width).toInt(); val y = (b[1] * s.height).toInt()
            val c = Bitmap.createBitmap(s, x, y, ((b[2] - b[0]) * s.width).toInt().coerceIn(1, s.width - x), ((b[3] - b[1]) * s.height).toInt().coerceIn(1, s.height - y))
            thumb.outputStream().use { c.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        } catch (_: Exception) { Ui.toast(this, "스캔 그림을 읽지 못했어요"); return }
        // 카메라에 가 있는 동안 이 화면이 닫혔다 다시 열려도 이어지게
        getPreferences(MODE_PRIVATE).edit().putString("part", p.id + "|" + b.joinToString(",")).apply()
        if (!Settings.silentShot(this)) {
            Ui.toast(this, "종이를 펴고, 고른 부분이 화면에 가득 차게 찍어 주세요")
            takeSystemPhoto(REQ_PART_PHONE)
            return
        }
        startActivityForResult(Intent(this, ScanCameraActivity::class.java).putExtra(ScanCameraActivity.EXTRA_PART, thumb.path), REQ_PART)
    }

    /** 찍어 온 사진을 스캔에 맞춰 넣어 보고, 바뀐 모습을 보여 준 뒤 정하게 한다 */
    private fun gotPart(f: File) {
        val (id, at) = (getPreferences(MODE_PRIVATE).getString("part", null) ?: return).split("|")
        val p = doc.pages.firstOrNull { it.id == id } ?: return
        val b = at.split(",").map { it.toFloat() }.toFloatArray()
        val dir = File(p.dir(doc), "retake").apply { deleteRecursively(); mkdirs() }
        f.copyTo(File(dir, "src.jpg"), overwrite = true); f.delete()
        for (k in 0..31) File(f.parentFile, f.nameWithoutExtension + "_b$k.yuv").let { if (it.exists() && !it.renameTo(File(dir, "burst_$k.yuv"))) { it.copyTo(File(dir, "burst_$k.yuv"), true); it.delete() } }
        File(f.parentFile, f.nameWithoutExtension + "_focus.txt").let { if (it.exists()) { it.copyTo(File(dir, "focus.txt"), true); it.delete() } }
        File(f.parentFile, f.nameWithoutExtension + "_quad.txt").delete()
        busyMsg = "찍은 사진을 제자리에 맞추는 중이에요"
        updateStatus()
        Engine.background({ Pipeline.retakeTry(applicationContext, p.dir(doc), dir, b).also { dir.deleteRecursively() } }) { err ->
            busyMsg = null
            updateStatus()
            if (isFinishing || isDestroyed) return@background
            if (err.isNotEmpty()) {
                AlertDialog.Builder(this).setTitle("넣지 못했어요").say("$err. 고른 부분이 화면에 가득 차게, 종이를 편 채로 다시 찍어 주세요.")
                    .setPositiveButton("다시 찍기") { _, _ -> shootPart(p, b) }.setNegativeButton("그만두기", null).show()
                return@background
            }
            val shown = File(p.dir(doc), "retake_view.jpg")
            val img = android.widget.ImageView(this).apply {
                setImageBitmap(decodeSmall(shown, 1400)); adjustViewBounds = true
                maxHeight = (resources.displayMetrics.heightPixels * 0.5f).toInt()
                contentDescription = "바뀐 모습"
            }
            AlertDialog.Builder(this).setTitle("이렇게 바꿀까요?").setView(LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                val q = Ui.dpi(context, 16); setPadding(q, q / 2, q, 0)
                addView(img, LinearLayout.LayoutParams(-1, -2))
                addView(TextView(context).apply {
                    filters = Ui.wholeWords; textSize = 14f; setTextColor(Ui.DIM)
                    text = "바꾸면 이 쪽을 다시 변환해요. 필기는 남지만, 고친 글자는 옮겨지지 않아요."
                }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = q / 2 })
            }).setPositiveButton("바꾸기") { _, _ ->
                try { Pipeline.retakeKeep(this, p.dir(doc), b); again(p) } catch (e: Throwable) { Ui.toast(this, "바꾸지 못했어요") }
            }.setNeutralButton("다시 찍기") { _, _ -> shootPart(p, b) }.setNegativeButton("취소", null)
                .setOnDismissListener { shown.delete() }.show()
        }
    }

    /** 스캔 위의 4:3 상자. 안쪽을 끌면 옮기고 모서리를 끌면 비율을 지키며 크기가 바뀐다 */
    private class PartView(ctx: Context, private val b: Bitmap) : View(ctx) {
        var tall = false
            private set
        private val at = android.graphics.RectF()          // 그림 화소로
        private val pic = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
        private val shade = android.graphics.Paint().apply { color = 0x73000000 }
        private val line = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = Ui.SELECT; style = android.graphics.Paint.Style.STROKE; strokeWidth = Ui.dp(ctx, 2f) }
        private val knob = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = Ui.SELECT }
        private var corner = -1
        private var lx = 0f
        private var ly = 0f
        private val ratio get() = if (tall) 3f / 4 else 4f / 3
        init {
            contentDescription = "다시 찍을 곳을 고르는 상자"
            place(b.width / 2f, b.height / 2f, b.width * 0.5f)
        }
        fun part() = floatArrayOf(at.left / b.width, at.top / b.height, at.right / b.width, at.bottom / b.height)
        fun turn() { tall = !tall; place(at.centerX(), at.centerY(), if (tall) at.width() * 3 / 4 else at.width() * 4 / 3) ; invalidate() }
        private fun place(cx: Float, cy: Float, w0: Float) {
            val w = w0.coerceIn(b.width * 0.16f, minOf(b.width.toFloat(), b.height * ratio))
            val h = w / ratio
            val x = (cx - w / 2).coerceIn(0f, b.width - w)
            val y = (cy - h / 2).coerceIn(0f, b.height - h)
            at.set(x, y, x + w, y + h)
        }
        override fun onMeasure(ws: Int, hs: Int) {
            val w = MeasureSpec.getSize(ws)
            setMeasuredDimension(w, (w.toFloat() * b.height / b.width).toInt().coerceAtMost((resources.displayMetrics.heightPixels * 0.52f).toInt()))
        }
        private fun scale() = minOf(width / b.width.toFloat(), height / b.height.toFloat())
        private fun left() = (width - b.width * scale()) / 2
        override fun onDraw(c: android.graphics.Canvas) {
            val s = scale(); val x = left()
            val all = android.graphics.RectF(x, 0f, x + b.width * s, b.height * s)
            c.drawBitmap(b, null, all, pic)
            val r = android.graphics.RectF(x + at.left * s, at.top * s, x + at.right * s, at.bottom * s)
            c.drawRect(all.left, all.top, all.right, r.top, shade); c.drawRect(all.left, r.bottom, all.right, all.bottom, shade)
            c.drawRect(all.left, r.top, r.left, r.bottom, shade); c.drawRect(r.right, r.top, all.right, r.bottom, shade)
            c.drawRect(r, line)
            for (k in 0..3) c.drawCircle(if (k % 2 == 0) r.left else r.right, if (k < 2) r.top else r.bottom, Ui.dp(context, 6f), knob)
        }
        @android.annotation.SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(e: android.view.MotionEvent): Boolean {
            parent?.requestDisallowInterceptTouchEvent(true)
            val s = scale(); val x = (e.x - left()) / s; val y = e.y / s
            when (e.actionMasked) {
                android.view.MotionEvent.ACTION_DOWN -> {
                    val near = Ui.dp(context, 28f) / s
                    corner = (0..3).minByOrNull { k -> kotlin.math.hypot(x - (if (k % 2 == 0) at.left else at.right), y - (if (k < 2) at.top else at.bottom)) }!!
                    if (kotlin.math.hypot(x - (if (corner % 2 == 0) at.left else at.right), y - (if (corner < 2) at.top else at.bottom)) > near) {
                        corner = -1
                        if (!at.contains(x, y)) place(x, y, at.width())      // 밖을 누르면 그리로 옮긴다
                    }
                }
                android.view.MotionEvent.ACTION_MOVE -> if (corner < 0) place(at.centerX() + x - lx, at.centerY() + y - ly, at.width()) else {
                    // 맞은편 모서리는 그대로 두고 비율을 지킨다
                    val fx = if (corner % 2 == 0) at.right else at.left
                    val fy = if (corner < 2) at.bottom else at.top
                    val roomX = if (corner % 2 == 0) fx else b.width - fx
                    val roomY = if (corner < 2) fy else b.height - fy
                    val w = maxOf(kotlin.math.abs(x - fx), kotlin.math.abs(y - fy) * ratio).coerceAtMost(minOf(roomX, roomY * ratio)).coerceAtLeast(b.width * 0.16f)
                    place(if (corner % 2 == 0) fx - w / 2 else fx + w / 2, if (corner < 2) fy - w / ratio / 2 else fy + w / ratio / 2, w)
                }
            }
            lx = x; ly = y
            invalidate()
            return true
        }
    }

    private class SplitView(ctx: Context, private val b: Bitmap, var at: Float) : View(ctx) {
        private val line = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFD62828.toInt(); strokeWidth = Ui.dp(ctx, 2.5f) }
        private val paint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
        init { contentDescription = "나눌 자리" }
        override fun onMeasure(ws: Int, hs: Int) {
            val w = MeasureSpec.getSize(ws)
            val h = (w.toFloat() * b.height / b.width).toInt().coerceAtMost((resources.displayMetrics.heightPixels * 0.55f).toInt())
            setMeasuredDimension(w, h)
        }
        private fun box(): android.graphics.RectF {
            val s = minOf(width / b.width.toFloat(), height / b.height.toFloat())
            val x = (width - b.width * s) / 2
            return android.graphics.RectF(x, 0f, x + b.width * s, b.height * s)
        }
        override fun onDraw(c: android.graphics.Canvas) {
            val r = box()
            c.drawBitmap(b, null, r, paint)
            val x = r.left + at * r.width()
            c.drawLine(x, r.top, x, r.bottom, line)
            c.drawCircle(x, r.centerY(), Ui.dp(context, 11f), line)
        }
        @android.annotation.SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(e: android.view.MotionEvent): Boolean {
            parent?.requestDisallowInterceptTouchEvent(true)
            val r = box()
            at = ((e.x - r.left) / r.width()).coerceIn(0.1f, 0.9f)
            invalidate()
            return true
        }
    }

    private fun splitPage(p: Page, frac: Double = p.spread) {
        if (asking) return
        asking = true   // 나누는 동안 다른 쪽을 또 묻지 않는다
        val pw = p.inkW; val ph = p.inkH   // 필기 좌표 = 지금 보는 스캔의 크기
        val mine = p === current()
        busyMsg = "두 쪽으로 나누는 중이에요"
        updateStatus()
        Engine.background({
            // 아직 변환하지 않은 쪽은 찍은 사진에서 큰 스캔을 새로 만들어 자른다(반쪽이 되어도 글자가 작아지지 않게)
            val big = File(cacheDir, "split_${p.id}.jpg")
            val scan = if (!p.onQuick) p.scan(doc)
                else if (Pipeline.quickScan(applicationContext, p.src(doc), p.dir(doc), p.flat, big) != null) big else p.quick(doc)
            val bmp = android.graphics.BitmapFactory.decodeFile(scan.path)
            big.delete()
            if (bmp == null) return@background emptyList<File>()
            val sx = (bmp.width * frac).toInt().coerceIn(1, bmp.width - 1)
            val parts = listOf(android.graphics.Bitmap.createBitmap(bmp, 0, 0, sx, bmp.height),
                android.graphics.Bitmap.createBitmap(bmp, sx, 0, bmp.width - sx, bmp.height))
            parts.mapIndexed { k, b ->
                File(cacheDir, "split_${System.currentTimeMillis()}_$k.jpg").also { f ->
                    f.outputStream().use { b.compress(android.graphics.Bitmap.CompressFormat.JPEG, 95, it) }
                    b.recycle()
                }
            }.also { bmp.recycle() }
        }) { got ->
            asking = false
            busyMsg = null
            val files = got
            val at = doc.pages.indexOf(p)
            if (files.size < 2 || at < 0) {
                files.forEach { it.delete() }
                if (at >= 0) { Ui.toast(this, "스캔 그림을 읽지 못해 나누지 못했어요"); keepWhole(p) }
                updateStatus()
                return@background
            }
            saveInkNow()
            val ink = Ink.load(p.ink(doc))   // 나누는 동안 쓴 것까지
            val seen = current()?.id
            val a = Store.addPage(doc, files[0], at + 1)
            val b = Store.addPage(doc, files[1], at + 2)
            a.flat = true; b.flat = true   // 이미 편 스캔의 반쪽: 다시 종이를 찾지 않는다(안쪽 상자를 종이로 잘라 도형이 빠지던 것)
            // 쓴 필기는 놓인 쪽으로 따라간다. 반쪽 그림은 이미 편 스캔이므로 바로 보여 준다
            for ((k, q) in listOf(a, b).withIndex()) {
                val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeFile(files[k].path, o)
                files[k].copyTo(q.quick(doc), overwrite = true)
                q.quickW = o.outWidth; q.quickH = o.outHeight; q.onQuick = true
                val s = o.outHeight / ph.coerceAtLeast(1).toFloat()
                val x0 = if (k == 0) 0f else (pw * frac).toFloat()
                val part = ink.filter { t -> (t.bounds.centerX() < pw * frac) == (k == 0) }.map { it.moved(-x0, 0f).scaled(0f, 0f, s) }
                if (part.isNotEmpty()) Ink.save(q.ink(doc), part)
            }
            files.forEach { it.delete() }
            shownPage = null
            Store.deletePage(doc, p)
            a.turn = p.turn; b.turn = p.turn      // 나누기 전 쪽의 차례를 그대로 물려받는다
            Engine.enqueue(this, doc, a)
            Engine.enqueue(this, doc, b)
            refreshStrip()
            showPage(if (mine) at else doc.pages.indexOfFirst { it.id == seen }.coerceAtLeast(0))
            if (mine) Ui.toast(this, "두 쪽으로 나눴어요. 변환은 뒤에서 이어져요")
            askNext()
        }
    }

    /** 이 쪽의 스캔에서 손글씨만 지운 새 쪽을 바로 뒤에 만든다. 이 쪽은 그대로 둔다. */
    private fun makeCleanPage(p: Page) {
        if (busyMsg != null) return
        busyMsg = "손글씨를 찾아 지우는 중…"
        updateStatus()
        val scan = p.scan(doc)
        val out = File(cacheDir, "clean_${System.currentTimeMillis()}.jpg")
        Engine.background({ Pipeline.removeHandwriting(this, scan, out) }) { r ->
            busyMsg = null
            updateStatus()
            val at = doc.pages.indexOf(p)
            when {
                !r.optBoolean("ok") -> Ui.toast(this, "손글씨를 지우지 못했어요: " + r.optString("error"))
                at < 0 -> {}
                r.optDouble("erased", 0.0) <= 0.0 || !out.exists() -> Ui.toast(this, "이 쪽에서 손글씨를 찾지 못했어요")
                else -> {
                    saveInkNow()
                    val a = Store.addPage(doc, out, at + 1)
                    a.flat = true   // 이미 편 스캔이다
                    Engine.enqueue(this, doc, a)
                    refreshStrip()
                    showPage(at + 1)
                    Ui.toast(this, "손글씨를 지운 쪽을 바로 뒤에 만들었어요. 원래 쪽은 그대로 있어요")
                }
            }
            out.delete()
        }
    }

    private fun setViewMode(m: PageView.Mode) {
        val p = current() ?: return
        if (m == PageView.Mode.VECTOR && !p.done) {
            Ui.toast(this, if (p.isSheet) "이 쪽은 변환하지 않은 쪽이에요. PDF 쪽은 '더 보기'의 '고칠 수 있게 변환하기'로 바꿀 수 있어요"
                else "아직 변환 중이에요. 끝날 때까지 스캔에 필기할 수 있어요"); return
        }
        if (m == PageView.Mode.VECTOR && pending()) { confirmMove(); return }
        if (m == PageView.Mode.PHOTO && p.kind == Page.KIND_NOTE) return
        if (m == PageView.Mode.SCAN && !p.scannable) {
            Ui.toast(this, "스캔을 준비하는 중이에요"); return
        }
        if (m != PageView.Mode.PHOTO && p.done && !pending()) {
            val bg = if (m == PageView.Mode.SCAN) Page.BG_SCAN else Page.BG_VECTOR
            if (p.bg != bg) { p.bg = bg; Store.save(doc) }
        }
        if (m != PageView.Mode.VECTOR) leaveEdit()
        pageView.setMode(m)
        updateMoveBar()
        updateModeButtons()
        updateStatus()
    }

    /** 고치기는 변환한 쪽에서만 한다. 스캔이나 사진으로 넘어가면 고치던 글은 저장하고 고른 것은 놓는다.
     *  전에는 고른 채로 넘어가면 스캔 위에 편집 막대가 남았다(1063, 사용자) */
    private fun leaveEdit() {
        if (editor.editingText) editor.finishPara(true)
        editor.clear()
        if (pageView.tool == PageView.TOOL_SELECT) setTool(PageView.TOOL_PEN)
    }

    private fun updateModeButtons() {
        if (!::pageView.isInitialized) return
        if (::modeSeg.isInitialized) modeSeg.set(MODES.indexOfFirst { it.first == pageView.mode })
        if (::modeMenuBtn.isInitialized) MODES.firstOrNull { it.first == pageView.mode }?.let { modeMenuBtn.setImageResource(it.second) }
    }

    private fun updateCounter() {
        updateTurn()
        updateSub()
    }

    /** 제목 아래 작은 줄: 몇 쪽 중 몇 쪽 · 이 쪽 상태 */
    private fun updateSub() {
        if (!::subView.isInitialized) return
        val p = current()
        subView.text = if (p == null) "쪽 없음" else buildString {
            append("${doc.pages.size}쪽 중 ${index + 1}쪽, ")
            append(when {
                p.kind == Page.KIND_NOTE -> "노트"
                p.status == Page.STATUS_FAILED -> if ("멈췄" in p.message) "변환 멈춤" else "변환하지 못함"
                p.status == Page.STATUS_ASK -> "나눌지 묻는 중"
                p.done -> "변환 끝"
                p.isSheet -> "변환하지 않은 쪽"
                Engine.progress(doc.id, p.id) != null -> "변환 중"
                else -> "변환 기다림"
            })
        }
    }

    private var busyMsg: String? = null
    private var statusSeen = ""
    private val tipSeen = HashSet<String>()          // 한 번 보여 준 안내는 고칠 때마다 다시 띄우지 않는다
    private val hideStatus = Runnable { statusBox.visibility = View.GONE }

    private fun updateStatus() {
        val p = current()
        val prog = p?.let { Engine.progress(doc.id, it.id) }
        updateSub()
        val text = when {
            busyMsg != null -> busyMsg!!
            p == null -> "아래 +를 눌러 쪽을 넣으세요"
            prog != null && !p.scannable -> ""   // 진행은 아래 진행판에 크게 보인다
            prog != null -> "변환하는 동안 스캔에 필기할 수 있어요"
            p.status == Page.STATUS_FAILED -> ""   // 쪽 아래의 칸(updateProgPanel)에서 알린다
            p.status == Page.STATUS_QUEUED -> ""   // 아래 띠의 "대기"로 넉넉하다
            p.status == Page.STATUS_DONE && pageView.tool == PageView.TOOL_SELECT ->
                "글자나 도형을 누르면 고칠 수 있어요. 끌면 여러 글자를 골라요"
            p.status == Page.STATUS_DONE && pageView.mode == PageView.Mode.PHOTO -> "찍은 사진 그대로예요"
            p.status == Page.STATUS_DONE && pageView.mode == PageView.Mode.SCAN -> "스캔으로 보고 있어요. 이 쪽은 PDF에 사진으로 들어가요"
            p.status == Page.STATUS_DONE -> p.message
            else -> p.message.ifEmpty { "변환을 기다리고 있어요" }
        }
        // 알림은 쪽을 가리므로 잠깐만 보인다. 하던 일·실패·빈 문서 알림은 계속 둔다
        val stay = busyMsg != null || p == null || p.status == Page.STATUS_FAILED || p.status == Page.STATUS_ASK
        val key = "${p?.id} $text"
        main.removeCallbacks(hideStatus)
        if (text.isEmpty() || !stay && key != statusSeen && !tipSeen.add(key)) { statusBox.visibility = View.GONE; statusSeen = key }
        else if (stay || key != statusSeen) {
            status.text = text
            statusBox.visibility = View.VISIBLE
            statusSeen = key
            if (!stay) main.postDelayed(hideStatus, 3500)
        } else if (statusBox.visibility == View.VISIBLE) main.postDelayed(hideStatus, 3500)
        updateProgPanel()
    }

    override fun onPageChanged(docId: String, pageId: String) {
        if (docId != doc.id) return
        val p = doc.page(pageId) ?: return
        val st = shownStatus ?: ""
        if (p.id == shownPage && p.stage != st) {
            val clean = pageView.strokes.isEmpty() && !pageView.busyDrawing
            when {
                // 다 됐다: 스캔을 보고 있었으면 그대로 두고 알리기만 한다. 확인을 눌러야 넘어간다
                p.done && !st.startsWith(Page.STATUS_DONE) && pageView.mode == PageView.Mode.SCAN && !p.isSheet -> {
                    moving.add(p.id)
                    shownStatus = p.stage
                    updateMoveBar(); updateSub()
                }
                p.done || st.startsWith(Page.STATUS_DONE) || (p.scannable && "+" !in st) -> showPage(index)
                p.onQuick && p.scanReady && clean -> showPage(index)   // 쓴 것이 없으면 다듬은 스캔으로
                else -> shownStatus = p.stage
            }
        }
        updateStatus()
        updateThumbLabel(pageId)
        if (p.status == Page.STATUS_ASK) askNext()
    }

    // ───────────── 미리보기 띠 ─────────────

    private fun refreshStrip() {
        if (!::strip.isInitialized) return
        strip.removeAllViews()
        for ((k, p) in doc.pages.withIndex()) {
            val cell = FrameLayout(this).apply {
                tag = p.id
                contentDescription = "${k + 1}쪽"
                val q = Ui.dpi(context, 4); setPadding(q, q, q, q)
                setOnClickListener { showPage(doc.pages.indexOfFirst { it.id == p.id }) }
            }
            val img = ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER_CROP
                cropToPadding = true
                clipToOutline = true
            }
            cell.addView(img, FrameLayout.LayoutParams(Ui.dpi(this, 54), Ui.dpi(this, 72)))
            // 끝나지 않은 쪽만 아래에 상태를 적는다
            cell.addView(Ui.text(this, "", 11f, bold = true).apply {
                gravity = Gravity.CENTER
                setPadding(0, Ui.dpi(context, 2), 0, Ui.dpi(context, 2))
            }, FrameLayout.LayoutParams(Ui.dpi(this, 46), -2, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL).apply { bottomMargin = Ui.dpi(this@DocActivity, 4) })
            strip.addView(cell)
            shownThumb[p.id] = p.stage
            thumbPool.execute {
                val b = thumb(p)
                runOnUiThread { img.setImageBitmap(b) }
            }
        }
        for (i in 0 until strip.childCount) showLabel(strip.getChildAt(i) as FrameLayout, doc.pages[i])
        strip.addView(Ui.press(FrameLayout(this)).apply {
            background = Ui.round(Ui.SURFACE2, Ui.dp(context, 10f))
            contentDescription = "쪽 추가"
            addView(ImageView(context).apply {
                setImageResource(R.drawable.ic_add); imageTintList = android.content.res.ColorStateList.valueOf(Ui.ON)
            }, FrameLayout.LayoutParams(Ui.dpi(context, 24), Ui.dpi(context, 24), Gravity.CENTER))
            setOnClickListener { addPagesMenu() }
        }, LinearLayout.LayoutParams(Ui.dpi(this, 54), Ui.dpi(this, 72)).apply { val q = Ui.dpi(this@DocActivity, 4); setMargins(q, q, q, q) })
        highlightStrip()
        updateCounter()
    }

    private fun showLabel(cell: FrameLayout, p: Page) {
        val s = when (p.status) {
            Page.STATUS_DONE, Page.STATUS_SHEET -> ""
            Page.STATUS_FAILED -> if ("멈췄" in p.message) "멈춤" else "실패"
            Page.STATUS_ASK -> "나눌까요?"
            Page.STATUS_RUNNING -> Engine.progress(doc.id, p.id)?.let { "${(it.first * 100).toInt()}%" } ?: "…"
            else -> "대기"
        }
        (cell.getChildAt(1) as TextView).apply {
            val red = p.status == Page.STATUS_FAILED
            background = Ui.round(if (red) Ui.DANGER_PALE else Ui.KEY_PALE, Ui.dp(context, 8f)); setTextColor(if (red) Ui.DANGER else Ui.KEY)
            text = s; visibility = if (s.isEmpty()) View.GONE else View.VISIBLE }
    }

    private fun updateThumbLabel(pageId: String) {
        for (i in 0 until strip.childCount) {
            val cell = strip.getChildAt(i) as FrameLayout
            if (cell.tag == pageId) {
                val k = doc.pages.indexOfFirst { it.id == pageId }
                val p = doc.pages.getOrNull(k) ?: return
                showLabel(cell, p)
                if (p.scannable && p.stage != shownThumb[p.id]) thumbPool.execute {
                    val b = thumb(p)
                    runOnUiThread { (cell.getChildAt(0) as ImageView).setImageBitmap(b) }
                }
                shownThumb[p.id] = p.stage
            }
        }
    }

    private fun highlightStrip() {
        // 지금 쪽: 둘레에 강조색 테두리
        for (i in 0 until minOf(strip.childCount, doc.pages.size)) {
            val cell = strip.getChildAt(i) as? FrameLayout ?: continue
            val on = i == index
            cell.getChildAt(0).background = Ui.round(Color.WHITE, Ui.dp(this, 9f))
            cell.background = if (on) Ui.Box(Color.TRANSPARENT, Ui.dp(this, 12f), Ui.KEY, Ui.dp(this, 2.5f)) else null
            cell.isSelected = on
            // 지금 쪽이 띠 밖에 있으면 보이는 데까지 민다
            if (on) cell.post {
                (strip.parent as? HorizontalScrollView)?.let { s -> if (cell.left < s.scrollX || cell.right > s.scrollX + s.width) s.smoothScrollTo(cell.left - s.width / 3, 0) }
                (strip.parent as? ScrollView)?.let { s -> if (cell.top < s.scrollY || cell.bottom > s.scrollY + s.height) s.smoothScrollTo(0, cell.top - s.height / 3) }
            }
        }
    }

    private val shownThumb = HashMap<String, String>()

    private fun thumb(p: Page): Bitmap? = Thumbs.make(doc, p, 160)

    /** 쪽의 필기가 바뀌었다 → 띠의 그림만 다시 */
    private fun refreshThumb(p: Page) {
        val cell = (0 until strip.childCount).map { strip.getChildAt(it) }.firstOrNull { it.tag == p.id } as? FrameLayout ?: return
        if (!thumbPool.isShutdown) thumbPool.execute {
            val b = thumb(p)
            runOnUiThread { (cell.getChildAt(0) as ImageView).setImageBitmap(b) }
        }
    }

    private fun decodeSmall(f: File, target: Int): Bitmap? {
        if (!f.exists()) return null
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(f.absolutePath, o)
        var s = 1
        while (maxOf(o.outWidth, o.outHeight) / s > target * 3) s *= 2
        // 찍은 사진은 돌리는 방향을 EXIF에만 적어 둔다(1052: 변환을 기다리는 동안 작은 그림이 90도 누워 보였다)
        return BitmapFactory.decodeFile(f.absolutePath, BitmapFactory.Options().apply { inSampleSize = s })?.let { PageView.rotateByExif(f, it) }
    }

    // ───────────── 필기 도구 ─────────────

    private fun setTool(t: Int) {
        if (t == PageView.TOOL_SELECT) {
            val p = current()
            if (p == null || !p.done) { Ui.toast(this, "변환이 끝난 쪽에서 고를 수 있어요"); return }
            if (pending()) confirmMove()
            if (pageView.mode != PageView.Mode.VECTOR) setViewMode(PageView.Mode.VECTOR)
        } else editor.clear()
        pageView.tool = t
        for ((k, b) in toolButtons) Ui.setActive(b, k == t)
        updateColorButton()
        updateUndo()
        updateStatus()
    }

    private fun updateColorButton() {
        val c = if (pageView.tool == PageView.TOOL_HL) pageView.hlColor else pageView.penColor
        // 고리 모양: 바깥 가는 선 + 안쪽 바탕색 띠 + 펜 색(검정 펜도 잘 보이게)
        val outer = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.OVAL
            setColor(Ui.SURFACE); setStroke(Ui.dpi(this@DocActivity, 1), Ui.LINE)
        }
        val inner = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.OVAL
            setColor(c or 0xFF000000.toInt())
        }
        colorDot.background = android.graphics.drawable.LayerDrawable(arrayOf(outer, inner)).apply {
            val k = Ui.dpi(this@DocActivity, 2); setLayerInset(1, k, k, k, k)
        }
    }

    /** 지금 쥔 펜(형광펜 도구면 형광펜) */
    private fun curPen() = if (pageView.tool == PageView.TOOL_HL) Pen(Stroke.TOOL_HL, pageView.hlColor, pageView.hlWidth)
        else Pen(pageView.penType, pageView.penColor, pageView.penWidth)

    private fun usePen(p: Pen) {
        if (p.type == Stroke.TOOL_HL) {
            pageView.hlColor = p.color; pageView.hlWidth = p.width
            if (pageView.tool != PageView.TOOL_HL) setTool(PageView.TOOL_HL)
        } else {
            pageView.penType = p.type; pageView.penColor = p.color; pageView.penWidth = p.width
            if (pageView.tool != PageView.TOOL_PEN) setTool(PageView.TOOL_PEN)
        }
        PenStore.saveWidth(this, p.type, p.width)
        updateColorButton()
    }

    /** 펜 상자: 즐겨찾기·종류·굵기·색. 지우개를 쥐고 있으면 지우개 종류 */
    private fun pickPen(anchor: View) {
        if (pageView.tool == PageView.TOOL_ERASER) pickEraser(anchor) else PenBox.show(this, anchor, ::curPen, ::usePen)
    }

    /** 지우개: 닿은 획 통째로 / 닿은 부분만 / 둘러싼 범위 */
    private fun pickEraser(anchor: View) {
        val row = Ui.row(this).apply { setPadding(Ui.dpi(context, 4), Ui.dpi(context, 4), 0, Ui.dpi(context, 4)) }
        var pw: android.widget.PopupWindow? = null
        val now = if (pageView.areaErase) 2 else if (pageView.partialErase) 1 else 0
        for ((k, label) in listOf("획 통째로", "닿은 부분만", "범위로").withIndex())
            row.addView(Ui.chip(this, label, k == now) {
                pageView.areaErase = k == 2; if (k != 2) pageView.partialErase = k == 1
                if (k == 2) Ui.toast(this, "지울 곳을 둥글게 둘러싸세요")
                pw?.dismiss()
            }, Ui.lp().apply { marginEnd = Ui.dpi(this@DocActivity, 6) })
        pw = Ui.popup(anchor, row)
    }

    /** 올가미로 고른 필기의 색 */
    private fun pickColorFor(anchor: View) {
        val box = android.widget.FrameLayout(this)
        var pw: android.widget.PopupWindow? = null
        fun build() {
            box.removeAllViews()
            box.addView(PenBox.palette(this, false, null, { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }) { c ->
                pageView.recolorSelection(c); updateUndo(); pw?.dismiss()
            })
        }
        build()
        pw = Ui.popup(anchor, box)
    }

    /** 화면 고정: 확대·축소·이동을 막는다 */
    private fun setLocked(on: Boolean, tell: Boolean = false) {
        pageView.locked = on
        lockBtn.setImageResource(if (on) R.drawable.ic_lock else R.drawable.ic_lock_open)
        lockBtn.contentDescription = if (on) "화면 고정 풀기" else "화면 고정(확대·이동 막기)"
        Ui.setActive(lockBtn, on)
        if (tell) Ui.toast(this, if (on) "화면을 고정했어요. 다시 누르면 풀려요" else "화면 고정을 풀었어요")
    }

    private fun undo() {
        if (pageView.tool == PageView.TOOL_SELECT) editor.undo() else if (!pageView.hideInk) pageView.undo()
        updateUndo()
    }

    private fun redo() {
        if (pageView.tool == PageView.TOOL_SELECT) editor.redo() else if (!pageView.hideInk) pageView.redo()
        updateUndo()
    }

    override fun onSelectTap(x: Float, y: Float) = editor.touch(x, y)
    override fun onSelectHold(x: Float, y: Float) = editor.hold(x, y)
    override fun onSelectDrag(x0: Float, y0: Float, x1: Float, y1: Float, done: Boolean) = editor.drag(x0, y0, x1, y1)
    override fun onSelectMoved(dx: Float, dy: Float) = editor.moved(dx, dy)
    override fun onGuide(row: Boolean, i: Int, d: Float) = editor.guided(row, i, d)
    override fun onSelectScaled(k: Float, ax: Float, ay: Float) = editor.scaled(k, ax, ay)
    override fun onSelectDoubleTap(x: Float, y: Float) = editor.editAt(x, y)

    private fun saveTools() {
        getPreferences(MODE_PRIVATE).edit()
            .putInt("penColor", pageView.penColor).putFloat("penWidth", pageView.penWidth)
            .putInt("hlColor", pageView.hlColor).putFloat("hlWidth", pageView.hlWidth)
            .putBoolean("finger", pageView.fingerDraws).putInt("tool", pageView.tool)
            .putString("penType", pageView.penType).putBoolean("areaErase", pageView.areaErase).putBoolean("locked", pageView.locked)
            .putBoolean("partialErase", pageView.partialErase).apply()
    }

    private fun restoreTools() {
        val pr = getPreferences(MODE_PRIVATE)
        pageView.penColor = pr.getInt("penColor", Color.BLACK)
        pageView.penWidth = pr.getFloat("penWidth", 3f)
        pageView.hlColor = pr.getInt("hlColor", 0xFFFFD400.toInt())
        pageView.hlWidth = pr.getFloat("hlWidth", 28f)
        pageView.fingerDraws = pr.getBoolean("finger", false)
        pageView.partialErase = pr.getBoolean("partialErase", false)
        pageView.penType = pr.getString("penType", null)?.takeIf { t -> PenStore.TYPES.any { it.first == t } } ?: Stroke.TOOL_PEN
        pageView.areaErase = pr.getBoolean("areaErase", false)
        setLocked(pr.getBoolean("locked", false))
        setTool(pr.getInt("tool", PageView.TOOL_PEN).let { if (it == PageView.TOOL_SELECT) PageView.TOOL_PEN else it })
    }

    override fun onInkChanged() {
        updateUndo()
        main.removeCallbacks(saveInk)
        main.postDelayed(saveInk, 600)
    }

    private var selCount = 0

    override fun onSelectionChanged(count: Int) {
        selCount = count
        selWrap.visibility = if (count > 0) View.VISIBLE else View.GONE
        selLabel.text = if (narrow()) "${count}획" else "필기 ${count}획, 끌어서 옮기기"
    }

    private val saveInk = Runnable { saveInkNow() }
    private var thumbPage: Page? = null
    private val thumbLater = Runnable { thumbPage?.let { refreshThumb(it) } }

    private fun saveInkNow() {
        main.removeCallbacks(saveInk)
        val p = doc.pages.firstOrNull { it.id == shownPage } ?: return
        if (!p.scannable) return
        val f = p.ink(doc)
        if (pageView.strokes.isEmpty() && !f.exists()) return
        try { Ink.save(f, pageView.strokes) } catch (e: Exception) { android.util.Log.e(Pipeline.TAG, "ink save failed", e); Ui.toast(this, "필기를 저장하지 못했어요. 저장 공간을 확인해 주세요") }
        // 띠의 작은 그림은 쓰기가 잠깐 멈춘 뒤에
        thumbPage = p
        main.removeCallbacks(thumbLater)
        main.postDelayed(thumbLater, 1500)
    }

    private fun updateUndo() {
        val sel = pageView.tool == PageView.TOOL_SELECT
        undoBtn.alpha = if (if (sel) editor.canUndo() else pageView.canUndo()) 1f else 0.35f
        redoBtn.alpha = if (if (sel) editor.canRedo() else pageView.canRedo()) 1f else 0.35f
    }

    // ───────────── 쪽 추가 ─────────────

    private fun addPagesMenu() {
        Ui.sheet(this, "쪽 추가", listOf(
            Triple(R.drawable.ic_photo_camera, "스캔하기(카메라)") { takePhoto() },
            Triple(R.drawable.ic_photo_library, "사진 가져오기") { importPhotos() },
            Triple(R.drawable.ic_picture_as_pdf, "PDF 불러오기") { importPdf() },
            Triple(R.drawable.ic_add, "빈 노트 쪽") { addNote() },
        ))
    }

    /** 빈 노트 쪽: 속지를 고르면 지금 쪽 뒤에 넣는다 */
    private fun addNote() {
        val kinds = listOf("plain" to "무지", "lined" to "줄 노트", "grid" to "모눈", "dot" to "점")
        Ui.choose(this, "속지", kinds.map { it.second }) { k ->
            saveInkNow()
            val at = if (doc.pages.isEmpty()) 0 else index + 1
            Store.addNotePage(doc, kinds[k].first, at)
            refreshStrip()
            showPage(at)
        }
    }

    private fun importPdf() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("application/pdf")
        try { startActivityForResult(i, REQ_PDF) } catch (e: Exception) { Ui.toast(this, "파일을 고를 수 없어요") }
    }

    /** PDF의 모든 쪽을 '변환하지 않은 쪽'으로 넣는다. 화면에는 원본 PDF를 그대로 그리고, 필기할 수 있다. 다 넣으면 모두 변환할지 묻는다(1063). */
    private fun loadPdf(u: Uri) {
        val name = "pdf_${Store.newId()}.pdf"
        val dst = File(doc.dir, name)
        val dlg = AlertDialog.Builder(this).say("PDF 불러오는 중…").setCancelable(false).show()
        val firstNew = doc.pages.size
        Engine.background({
            try {
                contentResolver.openInputStream(u)?.use { i -> dst.outputStream().use { i.copyTo(it) } }
                var n = 0
                android.os.ParcelFileDescriptor.open(dst, android.os.ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
                    android.graphics.pdf.PdfRenderer(fd).use { r ->
                        for (k in 0 until r.pageCount) {
                            r.openPage(k).use { pg ->
                                // 긴 변 2400px(재구성할 때 쓰는 크기와 같게: 필기 좌표가 어긋나지 않게)
                                val s = 2400f / maxOf(pg.width, pg.height)
                                val bmp = Bitmap.createBitmap((pg.width * s).toInt(), (pg.height * s).toInt(), Bitmap.Config.ARGB_8888)
                                bmp.eraseColor(Color.WHITE)
                                pg.render(bmp, null, null, android.graphics.pdf.PdfRenderer.Page.RENDER_MODE_FOR_PRINT)
                                Store.addPdfPage(doc, name, k, bmp, pg.width, pg.height)
                                bmp.recycle()
                                n++
                                runOnUiThread { dlg.setMessage("PDF 불러오는 중… ${k + 1} / ${r.pageCount}쪽") }
                            }
                        }
                    }
                }
                "ok:$n"
            } catch (e: Throwable) {
                "err:${e.message ?: e}"
            }
        }) { r ->
            dlg.dismiss()
            if (r.startsWith("err:")) { Ui.toast(this, "PDF를 읽지 못했어요: " + r.removePrefix("err:")); dropIfEmpty(); return@background }
            // 새 문서이고 이름을 아직 안 바꿨으면 PDF 파일 이름을 문서 이름으로
            if (firstNew == 0 && Store.isAutoTitle(doc.title)) {
                displayName(this, u)?.substringBeforeLast('.')?.trim()?.takeIf { it.isNotEmpty() }?.let {
                    doc.title = it; Store.save(doc); titleView.text = it
                }
            }
            refreshStrip()
            showPage(firstNew)
            askPdf(doc.pages.drop(firstNew).filter { it.kind == Page.KIND_PDF })
        }
    }

    /** 넣은 PDF를 글·표·수식까지 고칠 수 있게 바꿀지 묻는다(모든 쪽을 한 번에) */
    private fun askPdf(pages: List<Page>) {
        if (pages.isEmpty() || isFinishing) return
        AlertDialog.Builder(this).setTitle("PDF ${pages.size}쪽을 넣었어요")
            .say((if (pages.size > 1) "모든 쪽을 글과 표, 수식을 고칠 수 있게 변환할까요?" else "글과 표, 수식을 고칠 수 있게 변환할까요?") +
                " 변환하는 동안에도 필기할 수 있어요. 나중에 '더 보기'에서 변환해도 돼요.")
            .setPositiveButton(if (pages.size > 1) "모두 변환" else "변환") { _, _ -> convertPdf(pages) }
            .setNegativeButton("보기만", null).show()
    }

    /** 아직 변환하지 않은 PDF 쪽 */
    private fun rawPdf() = doc.pages.filter { it.kind == Page.KIND_PDF && (it.status == Page.STATUS_SHEET || it.status == Page.STATUS_FAILED) }

    /** PDF 쪽들을 차례대로 변환한다. 쪽이 많으면 줄 세우는 데도 시간이 걸려 뒤에서 한다 */
    private fun convertPdf(pages: List<Page>) {
        saveInkNow()
        Engine.background({ pages.forEach { Engine.enqueue(this, doc, it) }; true }) {
            if (!isDestroyed) { refreshStrip(); updateStatus() }
        }
    }

    /**
     * 스캔 전용 카메라(실시간 종이 찾기·자동 찍기·여러 장). '소리 없이 찍기'를 끄면 휴대폰의 기본 카메라를 연다:
     * 앱 안에서 셔터만 누르면 제조사의 보정(여러 장 합성·선명하게 하기)을 받지 못해 화질이 그대로였다(1065, 사용자)
     */
    private fun takePhoto() {
        if (!Settings.silentShot(this)) { takeSystemPhoto(); return }
        try {
            startActivityForResult(Intent(this, ScanCameraActivity::class.java).putExtra(ScanCameraActivity.EXTRA_DOC, doc.id), REQ_SCAN)
        } catch (e: Exception) {
            takeSystemPhoto()
        }
    }

    private var askedFor = 0

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_ALLOW) return
        if (grantResults.firstOrNull() == android.content.pm.PackageManager.PERMISSION_GRANTED) takeSystemPhoto(if (askedFor == 0) REQ_CAMERA else askedFor)
        else { Ui.toast(this, "휴대폰 설정에서 Scanote의 카메라 권한을 켜면 찍을 수 있어요"); dropIfEmpty() }
    }

    private fun takeSystemPhoto(request: Int = REQ_CAMERA) {
        // 카메라 권한을 쓰는 앱은 그 권한이 있어야 기본 카메라도 부를 수 있다
        if (checkSelfPermission(android.Manifest.permission.CAMERA) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            askedFor = request
            requestPermissions(arrayOf(android.Manifest.permission.CAMERA), REQ_ALLOW)
            return
        }
        val f = File(File(cacheDir, "camera").apply { mkdirs() }, "shot_${System.currentTimeMillis()}.jpg")
        pendingPhoto = f
        getPreferences(MODE_PRIVATE).edit().putString("pendingPhoto", f.absolutePath).apply()
        val i = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
            .putExtra(MediaStore.EXTRA_OUTPUT, Ui.uriFor(this, f))
            .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try {
            startActivityForResult(i, request)
        } catch (e: Exception) {
            Ui.toast(this, "카메라 앱을 열 수 없어요")
            dropIfEmpty()
        }
    }

    private fun importPhotos() {
        val i = Intent(Intent.ACTION_GET_CONTENT).setType("image/*").addCategory(Intent.CATEGORY_OPENABLE)
            .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        startActivityForResult(Intent.createChooser(i, "사진 고르기(여러 장 가능)"), REQ_IMPORT)
    }

    /** 예시: 가짜 사진(assets/samples, dev/tests/make_samples.py가 만든 것)을 모두 쪽으로 넣는다. 수학 시험지·한쪽이 휜 교과서·
     *  앞장을 넘긴 성도 활동지·구겨진 영어 학습지·접힌 시험지·말린 실험 보고서·손글씨 공책·펼친 책 */
    private fun addSample() {
        val names = assets.list("samples")?.sorted()?.map { "samples/$it" } ?: emptyList()
        if (doc.pages.isEmpty() && Store.isAutoTitle(doc.title) && names.size > 1) {
            doc.title = "예시 모음"; Store.save(doc); titleView.text = doc.title
        }
        val first = doc.pages.size
        for ((k, n) in names.withIndex()) {
            val f = File(cacheDir, "sample_$k.jpg")
            try {
                assets.open(n).use { i -> f.outputStream().use { i.copyTo(it) } }
                val p = Store.addPage(doc, f)
                Engine.enqueue(this, doc, p)
            } catch (e: Exception) {
                Ui.toast(this, "예시를 넣지 못했어요")
            } finally { f.delete() }
        }
        refreshStrip()
        showPage(first)
        Ui.toast(this, "예시 ${names.size}쪽을 넣었어요. 변환은 뒤에서 차례로 이어져요")
    }

    private fun addPhoto(f: File) {
        Shots.add(this, doc, f)
        refreshStrip()
        showPage(doc.pages.size - 1)
    }

    /** 쪽이 하나도 없는 새 묶음에서 취소하면 묶음을 지우고 나간다. */
    private fun dropIfEmpty() {
        if (doc.pages.isEmpty() && intent.getStringExtra(EXTRA_START) != null) {
            Store.delete(this, doc)
            finish()
        }
    }

    @Deprecated("framework API")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        when (requestCode) {
            REQ_CAMERA -> {
                val f = pendingPhoto
                pendingPhoto = null
                getPreferences(MODE_PRIVATE).edit().remove("pendingPhoto").apply()
                if (resultCode == RESULT_OK && f != null && f.exists() && f.length() > 0) {
                    addPhoto(f)
                    f.delete()
                    if (Settings.cameraLoop(this)) {
                        // 앞 장은 뒤에서 변환하고, 바로 다음 장을 찍는다(카메라에서 '뒤로'를 누르면 끝)
                        Ui.toast(this, "${doc.pages.size}쪽을 넣었어요. 다음 장을 찍거나 뒤로 가기로 끝내세요")
                        main.postDelayed({ if (!isFinishing) takePhoto() }, 350)
                    } else AlertDialog.Builder(this).say("${doc.pages.size}쪽을 넣었어요. 변환은 뒤에서 이어져요.")
                        .setPositiveButton("다음 장 찍기") { _, _ -> takePhoto() }
                        .setNegativeButton("그만 찍기", null).show()
                } else dropIfEmpty()
            }
            REQ_SCAN -> {
                if (resultCode == RESULT_FIRST_USER) { takeSystemPhoto(); return }   // 카메라 권한이 없거나 열 수 없음
                val files = data?.getStringArrayListExtra(ScanCameraActivity.EXTRA_FILES) ?: arrayListOf()      // 아직 쪽으로 넣지 못한 것
                val count = files.size + (data?.getIntExtra(ScanCameraActivity.EXTRA_ADDED, 0) ?: 0)            // 찍는 동안 이미 넣은 것
                if (resultCode != RESULT_OK || count == 0) { dropIfEmpty(); return }
                for (path in files) File(path).let { if (it.exists() && it.length() > 0) Shots.add(this, doc, it) }
                refreshStrip()
                showPage(doc.pages.size - 1)
                Ui.toast(this, "${count}쪽을 넣었어요. 변환은 뒤에서 이어져요")
            }
            REQ_PART_PHONE -> pendingPhoto?.takeIf { resultCode == RESULT_OK && it.length() > 0 }?.let { Shots.shrink(it); gotPart(it) }
            REQ_PART -> data?.getStringArrayListExtra(ScanCameraActivity.EXTRA_FILES)?.firstOrNull()?.let { File(it) }
                ?.takeIf { resultCode == RESULT_OK && it.length() > 0 }?.let { gotPart(it) }
            REQ_PDF -> {
                val u = data?.data
                if (resultCode != RESULT_OK || u == null) { dropIfEmpty(); return }
                loadPdf(u)
            }
            REQ_INSERT -> data?.data?.takeIf { resultCode == RESULT_OK }?.let { editor.insertImage(it) }
            REQ_IMPORT -> {
                if (resultCode != RESULT_OK || data == null) { dropIfEmpty(); return }
                val uris = ArrayList<Uri>()
                data.clipData?.let { c -> for (k in 0 until c.itemCount) uris.add(c.getItemAt(k).uri) }
                if (uris.isEmpty()) data.data?.let { uris.add(it) }
                // 새 문서이고 이름을 아직 안 바꿨으면 (첫) 사진 파일 이름을 문서 이름으로(저장할 때 이 이름을 쓴다)
                if (doc.pages.isEmpty() && Store.isAutoTitle(doc.title)) {
                    uris.firstOrNull()?.let { displayName(this, it) }?.substringBeforeLast('.')?.trim()
                        ?.takeIf { it.isNotEmpty() }?.let { doc.title = it; Store.save(doc); titleView.text = it }
                }
                importUris(this, doc, uris) {
                    if (doc.pages.isEmpty()) dropIfEmpty() else if (!isDestroyed) { refreshStrip(); showPage(doc.pages.size - 1) }
                }
            }
        }
    }

    // ───────────── 그 밖의 메뉴 ─────────────

    private fun moreMenu() {
        val p = current()
        val items = mutableListOf<Triple<Int, String, () -> Unit>>()
        items += Triple(R.drawable.ic_add_photo_alternate, "쪽 추가") { addPagesMenu() }
        if (p != null) {
            if (pageView.canPaste() && p.scannable) items += Triple(R.drawable.ic_content_copy, "필기 붙여넣기") {
                if (pageView.tool != PageView.TOOL_LASSO) setTool(PageView.TOOL_LASSO)
                pageView.paste(); updateUndo()
            }
            if (p.done) {
                items += Triple(R.drawable.ic_add, "넣기(글·표·그림·도형·수식)") { if (pageView.tool != PageView.TOOL_SELECT) setTool(PageView.TOOL_SELECT); editor.place() }
                items += Triple(R.drawable.ic_match_case, "찾아 바꾸기") { editor.findReplace() }
                items += Triple(R.drawable.ic_text_fields, "글 모아 보기") { editor.showAllText() }
                items += Triple(R.drawable.ic_spellcheck, "맞춤법 확인") { editor.showContext() }
            }
            if (p.status == Page.STATUS_QUEUED || p.status == Page.STATUS_RUNNING) items += Triple(R.drawable.ic_close, "변환 멈추기") { askStop(p) }
            else if (p.kind != Page.KIND_NOTE) items += Triple(R.drawable.ic_refresh, if (p.isSheet && !p.done) "고칠 수 있게 변환하기" else "다시 변환") { reconvert(p) }
            val raw = rawPdf()
            if (raw.size > 1) items += Triple(R.drawable.ic_picture_as_pdf, "PDF ${raw.size}쪽 모두 변환하기") { convertPdf(raw) }
            val all = redoable()
            if (all.size > 1 && all.any { it.done }) items += Triple(R.drawable.ic_refresh, "모든 쪽 다시 변환") { reconvertAll(all) }
            if (p.kind == Page.KIND_PHOTO && p.done && p.scan(doc).exists()) items += Triple(R.drawable.ic_photo_camera, "흐린 부분만 다시 찍기") { pickPart(p) }
            items += Triple(R.drawable.ic_document_scanner, "이 쪽 관리") { pageMenu(p) }
        }
        items += Triple(R.drawable.ic_title, "제목 바꾸기") { rename() }
        items += Triple(R.drawable.ic_touch_app, "보기와 필기 설정") { viewMenu(p) }
        items += Triple(R.drawable.ic_settings, "설정") { SettingsActivity.show(this) }
        Ui.sheet(this, "더 보기", items)
    }

    /** 이 쪽 관리: 옮기기·나누기·지우기 */
    private fun pageMenu(p: Page) {
        val items = mutableListOf<Triple<Int, String, () -> Unit>>()
        if (index > 0) items += Triple(R.drawable.ic_arrow_upward, "앞으로 옮기기") { movePage(-1) }
        if (index < doc.pages.size - 1) items += Triple(R.drawable.ic_arrow_downward, "뒤로 옮기기") { movePage(1) }
        if (p.kind == Page.KIND_PHOTO && p.scannable) items += Triple(R.drawable.ic_dock_to_left, "두 쪽으로 나누기") { splitByHand(p) }
        if (p.kind != Page.KIND_NOTE && p.scannable && p.scan(doc).exists() && Ort.has(this, "hand"))
            items += Triple(R.drawable.ic_ink_eraser, "손글씨 지운 쪽 만들기") { makeCleanPage(p) }
        if (pageView.strokes.isNotEmpty()) items += Triple(R.drawable.ic_ink_eraser, "내 필기 지우기") { clearInk() }
        items += Triple(R.drawable.ic_delete, "쪽 삭제") { deletePage(p) }
        Ui.sheet(this, "${index + 1}쪽", items)
    }

    /** 보기와 필기 설정: 가끔 한 번 바꾸는 것들 */
    private fun viewMenu(p: Page?) {
        val items = mutableListOf<Triple<Int, String, () -> Unit>>()
        items += Triple(R.drawable.ic_touch_app, if (pageView.fingerDraws) "펜으로만 필기하기" else "손가락으로도 필기하기") {
            pageView.fingerDraws = !pageView.fingerDraws
            Ui.toast(this, if (pageView.fingerDraws) "손가락으로도 필기해요. 쪽은 두 손가락으로 옮겨요" else "펜으로만 필기해요")
        }
        if (p != null && p.kind == Page.KIND_PHOTO && p.done && !pending())
            items += Triple(R.drawable.ic_stylus, if (p.inkOnScan) "스캔본에는 필기 감추기" else "스캔본에도 필기 보이기") {
                p.inkOnScan = !p.inkOnScan
                Store.save(doc)
                if (p.inkOnScan) setViewMode(PageView.Mode.SCAN) else updateMoveBar()
            }
        for ((d, res, name) in listOf(Triple(DOCK_BOTTOM, R.drawable.ic_dock_to_bottom, "아래"), Triple(DOCK_LEFT, R.drawable.ic_dock_to_right, "왼쪽"),
            Triple(DOCK_RIGHT, R.drawable.ic_dock_to_left, "오른쪽")))
            if (d != dock) items += Triple(res, "쪽 목록을 ${name}에 두기") { setDock(d) }
        Ui.sheet(this, "보기와 필기 설정", items)
    }

    /** 진행 알림을 눌렀을 때: 못 한 쪽이면 다시 해 볼지 묻는다 */
    private fun statusTapped() {
        val p = current() ?: return
        if (p.status == Page.STATUS_FAILED) reconvert(p)
    }

    private fun reconvert(p: Page) {
        val first = p.isSheet && !p.done
        AlertDialog.Builder(this).say(if (first) "이 쪽의 글과 표, 수식을 고칠 수 있게 변환할까요? 필기는 그대로 둬요." else "이 쪽을 다시 변환할까요? 필기는 그대로 둬요.")
            .setPositiveButton(if (first) "변환" else "다시 변환") { _, _ -> again(p) }.setNegativeButton("취소", null).show()
    }

    /** 다시 변환할 수 있는 쪽: 빈 노트와 지금 변환하거나 기다리는 쪽은 뺀다 */
    private fun redoable() = doc.pages.filter { it.kind != Page.KIND_NOTE && (it.done || it.status == Page.STATUS_FAILED || it.status == Page.STATUS_SHEET) }

    /** 문서의 모든 쪽을 처음부터 다시(새 판에서 더 정확해졌을 때). 못 한 쪽이 섞여 있으면 그 쪽만 고를 수도 있다 */
    private fun reconvertAll(all: List<Page>) {
        val rest = all.filter { !it.done }
        AlertDialog.Builder(this).setTitle("${all.size}쪽을 다시 변환할까요?")
            .say("필기는 그대로 두지만, 고친 글자는 옮겨지지 않아요. 앞쪽부터 차례대로 하고, 중간에 멈추면 기다리던 쪽은 전에 변환한 그대로 남아요.")
            .setPositiveButton("모두 다시 변환") { _, _ -> againAll(all) }
            .setNegativeButton("취소", null)
            .apply { if (rest.isNotEmpty()) setNeutralButton("못 한 ${rest.size}쪽만") { _, _ -> againAll(rest) } }
            .show()
    }

    private fun againAll(pages: List<Page>) {
        if (pending()) confirmMove()
        saveInkNow()
        Engine.background({
            for (p in pages) { keepInkPlace(p, Ink.load(p.ink(doc)).isNotEmpty()); Engine.enqueue(this, doc, p) }
            true
        }) { if (!isDestroyed) { refreshStrip(); showPage(index) } }
    }

    private fun again(p: Page) {
        if (pending()) confirmMove()
        saveInkNow()
        keepInkPlace(p, pageView.strokes.isNotEmpty())
        Engine.enqueue(this, doc, p)
        showPage(index)
        refreshStrip()
    }

    private fun keepInkPlace(p: Page, ink: Boolean) {
        // 쓴 필기가 있으면 지금 스캔을 그대로 보여 주다가, 새로 편 쪽의 같은 자리로 옮긴다
        if (p.kind == Page.KIND_PHOTO && !p.onQuick && p.scanReady && p.widthPx > 0 && p.scan(doc).exists() && ink) {
            p.scan(doc).copyTo(p.quick(doc), overwrite = true)
            p.quickW = p.widthPx; p.quickH = p.heightPx; p.onQuick = true; p.scanReady = false
        }
    }

    private fun movePage(d: Int) {
        val j = index + d
        if (j !in doc.pages.indices) return
        saveInkNow()
        val p = doc.pages.removeAt(index)
        doc.pages.add(j, p)
        Store.save(doc)
        index = j
        refreshStrip()
        showPage(j)
    }

    private fun clearInk() {
        if (pageView.strokes.isEmpty()) return
        AlertDialog.Builder(this).say("이 쪽의 필기를 모두 지울까요? (되돌리기로 살릴 수 있어요)")
            .setPositiveButton("지우기") { _, _ ->
                pageView.replaceAll(emptyList())
                updateUndo()
            }.setNegativeButton("취소", null).show()
    }

    private fun deletePage(p: Page) {
        AlertDialog.Builder(this).say("${index + 1}쪽을 지울까요? 필기도 함께 지워져요.")
            .setPositiveButton("삭제") { _, _ ->
                shownPage = null
                Engine.stop(this, doc, p)              // 변환하던 쪽이면 멈추고 지운다
                Store.deletePage(doc, p)
                refreshStrip()
                showPage(index)
            }.setNegativeButton("취소", null).show()
    }

    private fun rename() {
        val e = EditText(this).apply { setText(doc.title); setSelection(text.length) }
        AlertDialog.Builder(this).setTitle("제목").setView(e)
            .setPositiveButton("확인") { _, _ ->
                doc.title = e.text.toString().trim().ifEmpty { doc.title }
                Store.save(doc)
                titleView.text = doc.title
            }.setNegativeButton("취소", null).show()
    }

    companion object {
        const val EXTRA_DOC = "doc"
        const val EXTRA_START = "start"
        const val EXTRA_PAGE = "page"
        const val START_CAMERA = "camera"
        const val START_IMPORT = "import"
        const val START_SAMPLE = "sample"
        const val DOCK_BOTTOM = 0
        const val DOCK_LEFT = 1
        const val DOCK_RIGHT = 2
        const val REQ_CAMERA = 1
        const val REQ_IMPORT = 2
        const val REQ_PDF = 3
        const val REQ_SCAN = 4
        const val REQ_ALLOW = 41
        const val REQ_PART_PHONE = 42
        const val REQ_INSERT = 5
        const val REQ_PART = 6
        val MODES = listOf(Triple(PageView.Mode.VECTOR, R.drawable.ic_format_shapes, "변환본 보기"),
            Triple(PageView.Mode.SCAN, R.drawable.ic_document_scanner, "스캔본 보기"),
            Triple(PageView.Mode.PHOTO, R.drawable.ic_image, "원본 사진 보기"))
        const val START_PDF = "pdf"
        const val START_NOTE = "note"

        /** 다른 앱이 준 사진들(content://)을 새 쪽으로 넣고 변환 대기열에 올린다. 사진은 뒤에서 받는다:
         *  화면 스레드에서 받으면 여러 장일 때 앱이 멈춘 것으로 보여 꺼지고, 클라우드에 있는 사진은 더 오래 걸린다 */
        fun importUris(a: Activity, doc: Doc, uris: List<Uri>, done: () -> Unit) {
            val app = a.applicationContext
            val dlg = AlertDialog.Builder(a).say("사진 불러오는 중…").setCancelable(false).show()
            Engine.background({
                val dir = File(app.cacheDir, "import").apply { mkdirs() }
                val got = ArrayList<File>()
                for ((k, u) in uris.withIndex()) {
                    if (uris.size > 1) a.runOnUiThread { if (dlg.isShowing) dlg.setMessage("사진 불러오는 중… ${k + 1} / ${uris.size}장") }
                    val tmp = File(dir, "in_${System.currentTimeMillis()}_$k.jpg")
                    try {
                        a.contentResolver.openInputStream(u)?.use { i -> tmp.outputStream().use { i.copyTo(it, 1 shl 16) } }
                    } catch (e: Exception) {
                        android.util.Log.w(Pipeline.TAG, "사진 읽기 실패 $u", e)
                        tmp.delete()
                    }
                    if (tmp.length() > 0) got.add(tmp)
                }
                got
            }) { got ->
                try { if (!a.isDestroyed) dlg.dismiss() } catch (_: Exception) {}
                val ps = got.map { Store.movePage(doc, it) }
                ps.forEach { Engine.enqueue(app, doc, it) }
                if (got.size < uris.size) Ui.toast(app, "사진 ${uris.size - got.size}장을 읽지 못했어요")
                done()
            }
        }

        fun displayName(ctx: Context, u: Uri): String? = try {
            ctx.contentResolver.query(u, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        } catch (e: Exception) {
            null
        }
    }
}
