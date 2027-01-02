package app.scanote

import android.content.Context
import org.json.JSONObject

/** 앱 설정(변환 방식). 파이썬 android_main._options가 읽는다. */
object Settings {
    private fun pr(ctx: Context) = ctx.getSharedPreferences("settings", Context.MODE_PRIVATE)

    /** 맞는 글꼴이 없을 때 기본 글꼴(고딕·명조·고정폭)로 글자를 만든다(끄면 원래 모양을 윤곽으로 남긴다) */
    fun fallbackFont(ctx: Context) = pr(ctx).getBoolean("fallback_font", true)
    fun setFallbackFont(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("fallback_font", v).apply()

    /** 문맥 검사: 사전에 없는 낱말을 모양이 비슷한 아는 낱말로 고친다 */
    fun contextCheck(ctx: Context) = pr(ctx).getBoolean("context_check", true)
    fun setContextCheck(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("context_check", v).apply()

    /** 사진을 찍은 뒤 바로 다음 장을 찍을 수 있게 카메라를 다시 연다 */
    fun cameraLoop(ctx: Context) = pr(ctx).getBoolean("camera_loop", true)
    fun setCameraLoop(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("camera_loop", v).apply()

    /** 카메라: 종이가 가만히 잡히면 저절로 찍는다 */
    fun autoShoot(ctx: Context) = pr(ctx).getBoolean("auto_shoot", true)
    fun setAutoShoot(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("auto_shoot", v).apply()

    /** 카메라: 소리 없이 찍기(영상에서 12장을 떼어 합침). 끄면 카메라의 사진 찍기(셔터 소리가 나지만 화질이 더 좋다) */
    fun silentShot(ctx: Context) = pr(ctx).getBoolean("silent_shot", true)
    fun setSilentShot(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("silent_shot", v).apply()

    /** 쪽 넘기기(1064, 사용자가 그린 세 가지): 앞뒤 단추가 달린 알약, 손잡이를 끄는 바, 그냥 옆으로 끄는 알약 */
    const val TURN_BUTTONS = 0
    const val TURN_BAR = 1
    const val TURN_DRAG = 2
    fun turnStyle(ctx: Context) = pr(ctx).getInt("turn_style", TURN_BUTTONS)
    fun setTurnStyle(ctx: Context, v: Int) = pr(ctx).edit().putInt("turn_style", v).apply()

    /** 첫 화면 위에 로고 그림과 큰 '스캔하기'를 둔다. 끄면 문서만 보이고 단추는 아래 막대에 있다(1065) */
    fun bigHome(ctx: Context) = pr(ctx).getBoolean("big_home", true)
    fun setBigHome(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("big_home", v).apply()

    /** 펜으로 쓴 것 위를 여러 번 문지르면 지운다(1066) */
    fun rubErase(ctx: Context) = pr(ctx).getBoolean("rub_erase", true)
    fun setRubErase(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("rub_erase", v).apply()

    /** 필기 장면 막대를 늘 보인다(끄면 장면을 나눈 쪽에서만) */

    /** 쪽을 손가락으로 옆으로 밀어 넘긴다(1064) */
    fun swipeTurn(ctx: Context) = pr(ctx).getBoolean("swipe_turn", true)
    fun setSwipeTurn(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("swipe_turn", v).apply()

    /** 저장 파일 이름의 앞부분(마지막에 쓴 것) */
    fun saveName(ctx: Context) = pr(ctx).getString("save_name", "") ?: ""
    fun setSaveName(ctx: Context, v: String) = pr(ctx).edit().putString("save_name", v).apply()

    fun saveKind(ctx: Context) = pr(ctx).getString("save_kind", "pdf") ?: "pdf"
    fun setSaveKind(ctx: Context, v: String) = pr(ctx).edit().putString("save_kind", v).apply()

    /** 종이를 A4 비율로 펴기: 잰 비율이 A4에 가까우면 A4(1:1.414)로 맞춘다. 끄면 언제나 잰 비율 그대로 */
    fun paperA4(ctx: Context) = pr(ctx).getBoolean("paper_a4", true)
    fun setPaperA4(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("paper_a4", v).apply()

    /** 변환이 끝난 쪽의 사진·스캔본·변환본을 인식 고치기용으로 보낸다(Outbox). 끄면 쌓인 것도 지운다 */
    fun sendScans(ctx: Context) = pr(ctx).getBoolean("send_scans", true)
    fun setSendScans(ctx: Context, v: Boolean) = pr(ctx).edit().putBoolean("send_scans", v).apply()

    fun options(ctx: Context): String = JSONObject()
        .put("fallback_font", fallbackFont(ctx))
        .put("context_check", contextCheck(ctx))
        .put("paper_a4", paperA4(ctx))
        .toString()
}
