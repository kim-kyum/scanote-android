package app.scanote

import android.app.Activity
import android.app.Application
import android.graphics.Rect
import android.os.Bundle
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.Window
import android.view.animation.DecelerateInterpolator
import android.view.animation.OvershootInterpolator
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.ScrollView
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sin

/**
 * 누르는 손맛(1065, 사용자: "움직이는 모션과 함께 타격감이 있으면").
 * 누를 수 있는 것은 손가락이 닿는 순간 살짝 눌리고, 떼면 톡 진동하며 튀어 돌아온다. 밀기가 되면 조용히 되돌린다.
 * 화면마다 창에 한 번 붙인다(install). 쪽·필기 자리처럼 큰 것은 건드리지 않는다.
 */
object Press {
    fun everywhere(app: Application) = app.registerActivityLifecycleCallbacks(object : Application.ActivityLifecycleCallbacks {
        override fun onActivityCreated(a: Activity, b: Bundle?) = install(a.window)
        override fun onActivityStarted(a: Activity) {}
        override fun onActivityResumed(a: Activity) = install(a.window)
        override fun onActivityPaused(a: Activity) {}
        override fun onActivityStopped(a: Activity) {}
        override fun onActivitySaveInstanceState(a: Activity, b: Bundle) {}
        override fun onActivityDestroyed(a: Activity) {}
    })

    fun install(window: Window?) {
        val orig = window?.callback ?: return
        if (orig !is Cb) window.callback = Cb(orig, window)
    }

    private class Cb(val orig: Window.Callback, val window: Window) : Window.Callback by orig {
        private var target: View? = null
        private var x0 = 0f
        private var y0 = 0f

        override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    release(false)
                    x0 = ev.rawX; y0 = ev.rawY
                    target = find(window.decorView, ev.rawX.toInt(), ev.rawY.toInt())?.also { down(it) }
                }
                MotionEvent.ACTION_MOVE -> target?.let { v ->
                    val slop = ViewConfiguration.get(v.context).scaledTouchSlop
                    if (abs(ev.rawX - x0) > slop || abs(ev.rawY - y0) > slop) release(false)
                }
                MotionEvent.ACTION_UP -> release(ev.eventTime - ev.downTime < ViewConfiguration.getLongPressTimeout())
                MotionEvent.ACTION_POINTER_DOWN, MotionEvent.ACTION_CANCEL -> release(false)
            }
            return orig.dispatchTouchEvent(ev)
        }

        private fun release(tap: Boolean) {
            val v = target ?: return
            target = null
            // 스위치·나눔 단추는 조각이 벽에 부딪치는 순간에 스스로 진동한다
            if (tap && v.isEnabled && !slides(v)) v.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            v.animate().cancel()
            v.animate().scaleX(1f).scaleY(1f).setDuration(if (tap) 220 else 140)
                .setInterpolator(if (tap) OvershootInterpolator(3f) else DecelerateInterpolator()).start()
        }
    }

    private fun slides(v: View): Boolean = v is Ui.Toggle || v.parent is Ui.Seg || v is ViewGroup && (0 until v.childCount).any { v.getChildAt(it) is Ui.Toggle }

    private fun down(v: View) {
        val dp = v.resources.displayMetrics.density
        val s = when {                    // 작은 단추는 또렷하게, 넓은 칸은 살짝만
            v.width > 260 * dp -> 0.98f
            v.width > 140 * dp -> 0.96f
            else -> 0.9f
        }
        v.pivotX = v.width / 2f; v.pivotY = v.height / 2f
        v.animate().cancel()
        v.animate().scaleX(s).scaleY(s).setDuration(70).setInterpolator(DecelerateInterpolator()).start()
    }

    private val box = Rect()
    private val loc = IntArray(2)

    /** 손가락 밑에 있는, 가장 안쪽의 누를 수 있는 것 */
    private fun find(v: View, x: Int, y: Int): View? {
        if (v.visibility != View.VISIBLE) return null
        v.getLocationOnScreen(loc)
        box.set(loc[0], loc[1], loc[0] + (v.width * v.scaleX).toInt(), loc[1] + (v.height * v.scaleY).toInt())
        if (!box.contains(x, y)) return null
        if (v is ViewGroup) for (i in v.childCount - 1 downTo 0) {
            val c = v.getChildAt(i)
            find(c, x, y)?.let { return it }
            // 위에 떠 있는 막대의 빈 곳을 눌렀을 때 그 밑의 것이 눌리지 않게
            if (c.visibility == View.VISIBLE && c.elevation > 0) { c.getLocationOnScreen(loc); box.set(loc[0], loc[1], loc[0] + c.width, loc[1] + c.height); if (box.contains(x, y)) return null }
        }
        return if (can(v)) v else null
    }

    private fun can(v: View): Boolean {
        if (!v.isEnabled || !v.hasOnClickListeners() && v !is Ui.Toggle) return false
        if (v is EditText || v is ScrollView || v is HorizontalScrollView || v is android.widget.AdapterView<*> || v is PageView || v is PageBar) return false
        val dm = v.resources.displayMetrics
        return v.width.toLong() * v.height < dm.widthPixels.toLong() * dm.heightPixels * 0.3
    }

    /**
     * 조각이 미끄러져 벽에 부딪치는 움직임. 진행 [t](0~1)에서 (앞 끝의 자리, 뒤 끝의 자리, 부딪친 뒤의 흔들림 -1~1).
     * 앞 끝이 먼저 달려 나가 늘어났다가, [HIT]에서 벽에 닿고, 뒤 끝이 따라와 눌렸다가 되튄다.
     */
    fun slide(t: Float): Triple<Float, Float, Float> {
        val a = (t / HIT).coerceAtMost(1f)
        val lead = a * a * (3 - 2 * a)
        val b = ((t - 0.12f) / (HIT + 0.02f)).coerceIn(0f, 1f)
        val tail = b * b
        val u = ((t - HIT) / (1 - HIT)).coerceIn(0f, 1f)
        return Triple(lead, tail, if (u > 0) (sin(u * 2.5 * PI) * exp(-3.2 * u) * (1 - u)).toFloat() else 0f)
    }

    const val HIT = 0.42f
    const val MS = 340L

    /** 부딪친 순간의 진동 */
    fun hit(v: View, on: Boolean = true) {
        val k = if (android.os.Build.VERSION.SDK_INT >= 34) (if (on) 21 else 22) else HapticFeedbackConstants.VIRTUAL_KEY      // TOGGLE_ON / TOGGLE_OFF
        v.performHapticFeedback(k)
    }
}
