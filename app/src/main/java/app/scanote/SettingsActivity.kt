package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import java.io.File
import app.scanote.Ui.say

/** 설정 화면 */
class SettingsActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Ui.applyTheme(this)
        window.statusBarColor = Ui.BG
        window.navigationBarColor = Ui.BG
        build()
    }

    private var scroll: android.widget.ScrollView? = null

    private fun build() {
        val at = scroll?.scrollY ?: 0                      // 다시 그려도 보던 자리 그대로
        val a = this
        val pad = Ui.dpi(a, 20)
        val box = Ui.col(a).apply { setPadding(pad, 0, pad, Ui.dpi(a, 40)) }
        // 갈래마다 흰 칸 하나: 이름과 한 줄 설명은 칸 밖에, 켜고 끄는 줄은 칸 안에
        lateinit var card: LinearLayout
        fun head(s: String, note: String = "") {
            box.addView(Ui.text(a, s, 16f, bold = true).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 28), 0, 0) })
            if (note.isNotEmpty()) box.addView(Ui.text(a, note, 13f, Ui.DIM).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 4), 0, 0) })
            card = Ui.col(a).apply { background = Ui.round(Ui.SURFACE, Ui.dp(a, 20f)); clipToOutline = true; setPadding(0, Ui.dpi(a, 4), 0, Ui.dpi(a, 4)) }
            box.addView(card, Ui.lp(-1, -2).apply { topMargin = Ui.dpi(a, 12) })
        }
        fun row(title: String, desc: String, end: View?, act: () -> Unit) = card.addView(Ui.press(Ui.row(a)).apply {
            setPadding(Ui.dpi(a, 16), Ui.dpi(a, 12), Ui.dpi(a, 16), Ui.dpi(a, 12))
            addView(Ui.col(a).apply {
                addView(Ui.text(a, title, 16f))
                if (desc.isNotEmpty()) addView(Ui.text(a, desc, 13f, Ui.DIM).apply { setPadding(0, Ui.dpi(a, 2), 0, 0) })
            }, LinearLayout.LayoutParams(0, -2, 1f))
            end?.let { addView(it, Ui.lp().apply { marginStart = Ui.dpi(a, 16) }) }
            setOnClickListener { act() }
        })
        fun switch(title: String, desc: String, on: Boolean, set: (Boolean) -> Unit) {
            val t = Ui.Toggle(a).apply { isChecked = on; contentDescription = title; setOnCheckedChangeListener { _, v -> set(v) } }
            row(title, desc, t) { t.toggle() }
        }
        head("첫 화면")
        switch("그림과 큰 단추", "끄면 문서가 맨 위부터 보이고, 스캔하기는 아래에 있어요", Settings.bigHome(a)) { Settings.setBigHome(a, it) }
        head("찍기")
        switch("자동으로 찍기", "소리 없이 찍을 때, 종이가 가만히 잡히면 찍어요", Settings.autoShoot(a)) { Settings.setAutoShoot(a, it) }
        switch("소리 없이 찍기", "끄면 휴대폰의 기본 카메라로 찍어요. 글자가 더 선명하지만 셔터 소리가 나요", Settings.silentShot(a)) { Settings.setSilentShot(a, it) }
        switch("이어 찍기", "기본 카메라로 찍을 때, 한 장을 찍으면 바로 다음 장을 찍어요", Settings.cameraLoop(a)) { Settings.setCameraLoop(a, it) }
        head("쪽 보기")
        val turn = Ui.Seg(a, listOf(null to "단추", null to "바", null to "끌기"), 14f, 38) { Settings.setTurnStyle(a, it) }      // 차례가 TURN_* 번호와 같다
        turn.set(Settings.turnStyle(a))
        switch("쪽을 밀어서 넘기기", "쪽을 옆으로 밀면 앞뒤 쪽으로 가요. 손가락으로 필기할 때는 두 손가락으로 밀어요", Settings.swipeTurn(a)) { Settings.setSwipeTurn(a, it) }
        row("쪽 넘기기", "아래에 놓이는 모양이에요", turn) { val i = (Settings.turnStyle(a) + 1) % 3; turn.set(i); Settings.setTurnStyle(a, i) }
        head("필기")
        switch("문질러서 지우기", "펜으로 쓴 것 위를 여러 번 문지르면 지워져요", Settings.rubErase(a)) { Settings.setRubErase(a, it) }
        fun under(title: String, v: View) { row(title, "", null) {}; card.addView(v, LinearLayout.LayoutParams(-1, -2).apply { val q = Ui.dpi(a, 16); setMargins(q, 0, q, q) }) }
        under("팔레트 칸 모양", PenBox.shapeChoice(a))
        val pick = Ui.Seg(a, listOf(null to "네모 판", null to "색상환"), 14f, 38) { PenStore.setWheel(a, it == 1) }
        pick.set(if (PenStore.wheel(a)) 1 else 0)
        row("색 고르는 창", "팔레트에 색을 넣을 때 열려요", pick) { val i = if (PenStore.wheel(a)) 0 else 1; pick.set(i); PenStore.setWheel(a, i == 1) }
        head("변환", "바꾸면 다음에 변환하는 쪽부터 달라져요")
        switch("A4 비율로 펴기", "영수증이나 카드처럼 A4와 먼 종이는 제 비율로 펴요", Settings.paperA4(a)) { Settings.setPaperA4(a, it) }
        switch("틀린 낱말 고치기", "사전에 없는 낱말을 모양이 비슷한 낱말로 바꿔요(목묘일 → 목요일)", Settings.contextCheck(a)) { Settings.setContextCheck(a, it) }
        switch("맞는 글꼴이 없으면 기본 글꼴로", "끄면 그런 줄은 원래 모양 그대로 남겨요", Settings.fallbackFont(a)) { Settings.setFallbackFont(a, it) }
        val n = Pipeline.userFontDir(a).listFiles()?.count { it.isFile } ?: 0
        row("글꼴 추가", if (n > 0) "지금까지 ${n}개 추가했어요" else "원본에 쓰인 글꼴 파일을 넣으면 더 똑같아져요", null) { pickFonts() }
        row("CPU 대신 다른 칩에 맡긴 일", "변환이 없을 때 같은 그림으로 재어 보고, 답이 같고 CPU가 절반 아래로 일할 때만 GPU 같은 칩에 맡겨요\n" + Chip.lines(a), null) { build() }
        head("앱")
        if (Outbox.available) switch("스캔 자료 보내기", "변환한 쪽(불러온 PDF도)의 사진과 결과를 개발자에게 보내 인식을 더 정확하게 고쳐요. 한 쪽에 몇 MB이고 모바일 데이터도 써요. " +
            "앱이 갑자기 꺼졌을 때의 기록도 함께 보내요. 필기와 문서 이름은 보내지 않아요" + (Outbox.count(a).let { if (it > 0) ". ${it}쪽이 남았어요" else "" }),
            Settings.sendScans(a)) { Settings.setSendScans(a, it); if (!it) Outbox.clear(a) }
        row("예시 시험지로 해 보기", "연습용 사진으로 새 문서를 만들어요", null) {
            val d = Store.create(a, Store.autoTitle("예시"))
            startActivity(Intent(a, DocActivity::class.java).putExtra(DocActivity.EXTRA_DOC, d.id)
                .putExtra(DocActivity.EXTRA_START, DocActivity.START_SAMPLE))
        }
        row("저장 위치", Saver.WHERE, null) {}
        if (Updater.available) {
            val t = Ui.text(a, "업데이트 확인", 14f, bold = true)
            row("버전 ${Updater.installed(a)}", "", t) {
                t.text = "확인하고 있어요"
                Updater.check(a, force = true) { r ->
                    t.text = "업데이트 확인"
                    Ui.toast(a, when (r) {
                        true -> "새 버전이 있어요(${Updater.info?.code}). 첫 화면 위의 '업데이트'를 누르세요"
                        false -> "지금 최신 버전이에요"
                        null -> "지금은 확인할 수 없어요. 잠시 뒤 다시 해 보세요"
                    })
                }
            }
        } else row("버전 ${Updater.installed(a)}", "", null) {}

        val sc = android.widget.ScrollView(a).apply { isVerticalScrollBarEnabled = false; addView(box) }
        scroll = sc
        if (at > 0) sc.post { sc.scrollTo(0, at) }
        val top = Ui.row(a).apply {
            setPadding(Ui.dpi(a, 8), Ui.dpi(a, 6), pad, 0)
            addView(Ui.icon(a, R.drawable.ic_arrow_back, "뒤로") { finish() })
            addView(Ui.text(a, "설정", 20f, bold = true).apply { setPadding(Ui.dpi(a, 8), 0, 0, 0) })
        }
        val col = Ui.col(a).apply { addView(top, Ui.lp(-1, -2)); addView(sc, Ui.lp(-1, 0, 1f)) }
        // 넓은 화면에서는 줄이 너무 길어지지 않게
        val wide = resources.configuration.screenWidthDp > 640
        setContentView(FrameLayout(a).apply {
            setBackgroundColor(Ui.BG)
            addView(col, FrameLayout.LayoutParams(if (wide) Ui.dpi(a, 640) else -1, -1))
        })
    }

    override fun onConfigurationChanged(c: android.content.res.Configuration) { super.onConfigurationChanged(c); build() }

    private fun pickFonts() {
        // 무엇을 넣으면 좋은지 먼저 알려 준다(한컴 문서의 본문 글꼴은 무료로 앱에 넣을 수 없어서, 사용자가 가진 글꼴을 넣는 게 가장 정확하다)
        AlertDialog.Builder(this).setTitle("글꼴 추가")
            .say(
                "원래 문서에 쓰인 글꼴 파일(.ttf .otf .ttc)을 넣으면 변환본이 더 똑같아져요. 없으면 닮은 무료 글꼴을 써요.\n\n" +
                "학교 시험지와 유인물에는 함초롬바탕, HY신명조, 맑은 고딕이 많이 쓰여요. PC에 있는 글꼴 파일을 폰으로 옮긴 뒤 골라 주세요.\n\n" +
                "넣은 글꼴은 이 기기 안에서만 써요."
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
        build()
    }

    companion object {
        const val REQ_FONTS = 6
        fun show(a: Activity) = a.startActivity(Intent(a, SettingsActivity::class.java))
    }
}
