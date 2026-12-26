package app.scanote

import android.app.Activity
import android.app.AlertDialog
import android.view.Gravity
import android.widget.LinearLayout
import android.widget.Switch

/** 설정 창: 켜고 끄는 것들을 한눈에 */
object SettingsDialog {
    fun show(a: Activity) {
        val box = Ui.col(a).apply { setPadding(Ui.dpi(a, 20), Ui.dpi(a, 8), Ui.dpi(a, 20), 0) }
        fun row(title: String, desc: String, on: Boolean, set: (Boolean) -> Unit) {
            val r = Ui.row(a).apply { setPadding(0, Ui.dpi(a, 10), 0, Ui.dpi(a, 10)); gravity = Gravity.CENTER_VERTICAL }
            val t = Ui.col(a)
            t.addView(Ui.text(a, title, 16f, Ui.ON, bold = true))
            t.addView(Ui.text(a, desc, 13f, Ui.DIM))
            r.addView(t, LinearLayout.LayoutParams(0, -2, 1f))
            r.addView(Switch(a).apply { isChecked = on; setOnCheckedChangeListener { _, v -> set(v) } })
            box.addView(r)
        }
        row("맞는 글꼴이 없으면 기본 글꼴로", "끄면 그런 줄은 원래 모양 그대로 윤곽(곡선)으로 남겨요. 다음 변환부터 적용",
            Settings.fallbackFont(a)) { Settings.setFallbackFont(a, it) }
        row("문맥 검사", "사전에 없는 낱말을 모양이 비슷한 아는 낱말로 고쳐요(목묘일 → 목요일). 다음 변환부터 적용",
            Settings.contextCheck(a)) { Settings.setContextCheck(a, it) }
        row("종이를 A4 비율로 펴기", "비율이 A4에 가까운 종이(대부분의 시험지·학습지)는 A4 비율(1:1.414)로 맞춰 펴요. " +
            "영수증·카드·정사각 메모지처럼 A4와 먼 종이는 저절로 실제 비율로 펴요. 끄면 언제나 실제 비율로. 다음 변환부터 적용",
            Settings.paperA4(a)) { Settings.setPaperA4(a, it) }
        row("카메라 자동 찍기", "종이가 화면에 가만히 잡히면 저절로 찍어요. 끄면 아래 셔터 단추로만 찍어요(카메라 화면 왼쪽 아래 단추로도 바꿀 수 있어요)",
            Settings.autoShoot(a)) { Settings.setAutoShoot(a, it) }
        row("소리 없이 찍기", "카메라 영상에서 12장을 떼어 합쳐 소리 없이 찍어요. 끄면 카메라의 사진 찍기를 써서 글자가 더 선명하지만 셔터 소리가 나요",
            Settings.silentShot(a)) { Settings.setSilentShot(a, it) }
        row("이어 찍기", "사진을 찍으면 앞 장은 뒤에서 변환하고 바로 다음 장을 찍어요",
            Settings.cameraLoop(a)) { Settings.setCameraLoop(a, it) }
        if (Outbox.available) row("스캔 자료 보내기", "변환이 끝날 때마다 그 쪽의 원래 사진·스캔본·변환본·기록을 이 앱을 만든 PC로 보내 인식을 고치는 데 써요" +
            "(한 쪽에 몇 MB, 모바일 데이터도 씀). 필기와 문서 이름은 보내지 않아요" +
            (Outbox.count(a).let { if (it > 0) ". 보낼 것 ${it}쪽 남음" else "" }),
            Settings.sendScans(a)) { Settings.setSendScans(a, it); if (!it) Outbox.clear(a) }
        box.addView(Ui.text(a, "저장 위치: ${Saver.WHERE}", 12f, Ui.DIM).apply { setPadding(0, Ui.dpi(a, 8), 0, Ui.dpi(a, 8)) })
        val ver = Ui.row(a)
        ver.addView(Ui.text(a, "버전 ${BuildConfig.VERSION_NAME}", 13f, Ui.DIM), LinearLayout.LayoutParams(0, -2, 1f))
        if (Updater.available) ver.addView(Ui.button(a, "업데이트 확인") { b ->
            b.isEnabled = false
            Updater.check(a, force = true) { r ->
                b.isEnabled = true
                Ui.toast(a, when (r) {
                    true -> "새 버전이 있어요(${Updater.info?.name}). 문서함 위의 '업데이트'를 누르세요"
                    false -> "지금 최신 버전이에요"
                    null -> "서버에 연결하지 못했어요. PC가 꺼져 있을 수 있어요"
                })
            }
        })
        box.addView(ver)
        AlertDialog.Builder(a).setTitle("설정").setView(android.widget.ScrollView(a).apply { addView(box) })
            .setPositiveButton("닫기", null).show()
    }
}
