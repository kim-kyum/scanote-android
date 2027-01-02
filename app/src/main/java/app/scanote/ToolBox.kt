package app.scanote

import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.EditText
import android.widget.LinearLayout

/** 도형·테이프·글상자 도구의 설정 상자(1066). 설정은 앱을 껐다 켜도 남는다 */
object ToolBox {
    private fun prefs(c: Context) = c.getSharedPreferences("tools", Context.MODE_PRIVATE)

    fun load(c: Context, v: PageView) {
        val p = prefs(c)
        v.shapeKind = p.getString("kind", null)?.takeIf { k -> Notes.KINDS.any { it.id == k } } ?: "rect"
        v.shapeColor = p.getInt("sc", 0xFF1A4FD6.toInt()); v.shapeWidth = p.getFloat("sw", 4f); v.shapeFill = p.getInt("fill", 0)
        v.shapeDash = p.getString("dash", "")!!; v.shapeEven = p.getBoolean("even", false); v.angleSnap = p.getBoolean("snap", true)
        v.straightPen = p.getBoolean("line", false); v.straightHl = p.getBoolean("lineHl", false)
        v.tapeColor = p.getInt("tc", 0xFF8FD3C4.toInt()); v.tapeWidth = p.getFloat("tw", 44f)
        v.textColor = p.getInt("xc", Color.BLACK); v.textSize = p.getFloat("xs", 30f)
    }
    fun save(c: Context, v: PageView) = prefs(c).edit().putString("kind", v.shapeKind).putInt("sc", v.shapeColor).putFloat("sw", v.shapeWidth).putInt("fill", v.shapeFill)
        .putString("dash", v.shapeDash).putBoolean("even", v.shapeEven).putBoolean("snap", v.angleSnap).putBoolean("line", v.straightPen).putBoolean("lineHl", v.straightHl)
        .putInt("tc", v.tapeColor).putFloat("tw", v.tapeWidth).putInt("xc", v.textColor).putFloat("xs", v.textSize).apply()

    /** 도형 하나를 작게 그린 칸 */
    @SuppressLint("ViewConstructor")
    private class Icon(ctx: Context, val kind: String, val color: Int, val dash: String = "", val fill: Int = 0) : View(ctx) {
        override fun onDraw(c: Canvas) {
            val d = Ui.dp(context, 1f); val m = 10 * d; val w = width - 2 * m; val h = height - 2 * m
            val flat = Notes.isLine(kind); val q = minOf(w, h)
            val x0 = if (flat) m else width / 2 - q / 2; val y0 = if (flat) height - m else height / 2 - q / 2
            val x1 = if (flat) width - m else if (kind == "brace") x0 + q * 0.45f else x0 + q; val y1 = if (flat) m else y0 + q * (if (kind in setOf("rect", "round", "para", "bubble", "sine")) 0.8f else 1f)
            Ink.draw(c, Notes.shape(kind, x0, y0, x1, y1, color, (if (Notes.isLine(kind) || kind == "axes") 1.6f else 2f) * d, fill, dash, snap = false))
        }
    }

    private fun head(a: Activity, t: String) = Ui.text(a, t, 13f, Ui.DIM, bold = true).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 10), 0, Ui.dpi(a, 4)) }

    private fun slide(a: Activity, label: String, now: Float, lo: Float, hi: Float, set: (Float) -> Unit) = android.widget.SeekBar(a).apply {
        max = 200; progress = (kotlin.math.sqrt(((now - lo) / (hi - lo)).coerceIn(0f, 1f)) * 200).toInt(); contentDescription = label
        progressTintList = android.content.res.ColorStateList.valueOf(Ui.ACCENT); thumbTintList = progressTintList
        setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: android.widget.SeekBar?, v: Int, fromUser: Boolean) { if (fromUser) { val k = v / 200f; set(lo + (hi - lo) * k * k) } }
            override fun onStartTrackingTouch(s: android.widget.SeekBar?) {}
            override fun onStopTrackingTouch(s: android.widget.SeekBar?) {}
        })
    }

    /** 켜고 끄는 작은 단추들 한 줄 */
    private fun chips(a: Activity, l: List<Triple<String, Boolean, () -> Unit>>) = Ui.row(a).apply { for ((t, on, f) in l) addView(Ui.chip(a, t, on) { f() }, Ui.lp().apply { marginEnd = Ui.dpi(a, 6) }) }

    fun shape(a: Activity, anchor: View, v: PageView, picked: () -> Unit) {
        val box = Ui.col(a); val w = Ui.dpi(a, 304)
        var pw: android.widget.PopupWindow? = null
        fun build() {
            box.removeAllViews()
            fun again() { save(a, v); picked(); build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }
            for (chunk in Notes.KINDS.chunked(6)) box.addView(Ui.row(a).apply {
                for (k in chunk) addView(Ui.press(Icon(a, k.id, if (k.id == v.shapeKind) Ui.KEY else Ui.ON)).apply {
                    contentDescription = k.name; isSelected = k.id == v.shapeKind
                    if (android.os.Build.VERSION.SDK_INT >= 26) tooltipText = k.name
                    background = Ui.round(if (k.id == v.shapeKind) Ui.KEY_PALE else Color.TRANSPARENT, Ui.dp(a, 12f))
                    setOnClickListener { v.shapeKind = k.id; again() }
                }, LinearLayout.LayoutParams(0, Ui.dpi(a, 48), 1f))
            }, LinearLayout.LayoutParams(w, -2))
            box.addView(head(a, "선"))
            box.addView(Ui.row(a).apply {
                for ((k, name) in listOf("" to "실선") + PenStore.DASHES) addView(Ui.press(Icon(a, "line", if (k == v.shapeDash) Ui.KEY else Ui.ON, k)).apply {
                    contentDescription = name; isSelected = k == v.shapeDash
                    background = Ui.round(if (k == v.shapeDash) Ui.KEY_PALE else Ui.SURFACE2, Ui.dp(a, 12f))
                    setOnClickListener { v.shapeDash = k; again() }
                }, LinearLayout.LayoutParams(0, Ui.dpi(a, 40), 1f).apply { val q = Ui.dpi(a, 2); setMargins(q, 0, q, 0) })
            }, LinearLayout.LayoutParams(w, -2))
            box.addView(slide(a, "선 굵기", v.shapeWidth, 1f, 24f) { v.shapeWidth = it; save(a, v) }, LinearLayout.LayoutParams(w, -2).apply { topMargin = Ui.dpi(a, 6) })
            if (Notes.closed(v.shapeKind)) {
                box.addView(head(a, "안쪽"))
                val c = v.shapeColor and 0xFFFFFF; val at = v.shapeFill ushr 24
                box.addView(chips(a, listOf(Triple("비우기", at == 0) { v.shapeFill = 0; again() }, Triple("옅게", at in 1..200) { v.shapeFill = 0x40000000 or c; again() }, Triple("꽉 채우기", at > 200) { v.shapeFill = 0xFF000000.toInt() or c; again() })))
            }
            box.addView(head(a, "맞추기"))
            box.addView(chips(a, listOf(Triple("각도 맞춤", v.angleSnap) { v.angleSnap = !v.angleSnap; again() }, Triple("가로세로 같게", v.shapeEven) { v.shapeEven = !v.shapeEven; again() })))
            box.addView(PenBox.palette(a, false, v.shapeColor, { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }) { c ->
                PenStore.used(a, false, c); v.shapeColor = c; if (v.shapeFill != 0) v.shapeFill = (v.shapeFill and 0xFF000000.toInt()) or (c and 0xFFFFFF); again()
            }, LinearLayout.LayoutParams(w, -2).apply { topMargin = Ui.dpi(a, 8) })
        }
        build()
        pw = Ui.popup(anchor, box)
    }

    fun tape(a: Activity, anchor: View, v: PageView) {
        val box = Ui.col(a); val w = Ui.dpi(a, 304)
        var pw: android.widget.PopupWindow? = null
        fun build() {
            box.removeAllViews()
            fun again() { save(a, v); build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }
            val see = object : View(a) { override fun onDraw(c: Canvas) { val y = height / 2f; val t = minOf(v.tapeWidth * 0.6f, height * 0.9f); Ink.draw(c, Stroke(Stroke.TOOL_TAPE, v.tapeColor, t, floatArrayOf(Ui.dp(a, 14f), y, 1f, width - Ui.dp(a, 14f), y, 1f))) } }
            box.addView(see, LinearLayout.LayoutParams(w, Ui.dpi(a, 52)))
            box.addView(slide(a, "테이프 너비", v.tapeWidth, 16f, 160f) { v.tapeWidth = it; save(a, v); see.invalidate() }, LinearLayout.LayoutParams(w, -2))
            box.addView(Ui.text(a, "외울 낱말 위에 그어 가리세요. 톡 누르면 떼었다 붙일 수 있어요.", 13f, Ui.DIM).apply { setPadding(Ui.dpi(a, 4), Ui.dpi(a, 4), 0, Ui.dpi(a, 8)) }, LinearLayout.LayoutParams(w, -2))
            if (v.hasTape) box.addView(chips(a, listOf(Triple("모두 떼기", false) { v.allTapes(true); pw?.dismiss() }, Triple("모두 붙이기", false) { v.allTapes(false); pw?.dismiss() })))
            box.addView(PenBox.palette(a, true, v.tapeColor, { build(); pw?.let { if (it.isShowing) Ui.fitPopup(it, anchor) } }) { c -> v.tapeColor = c; again() }, LinearLayout.LayoutParams(w, -2).apply { topMargin = Ui.dpi(a, 8) })
        }
        build()
        pw = Ui.popup(anchor, box)
    }

    /** 글상자 쓰기: 아래에서 적는 동안 쪽에 바로 나타난다 */
    fun write(a: Activity, v: PageView, old: Stroke?, x: Float, y: Float, w: Float) {
        val dlg = android.app.Dialog(a, R.style.Scanote_Sheet)
        var s = old ?: Notes.newText(x, y, w, v.textSize, v.textColor).with(id = Stroke.newId())
        v.draftOf = old; v.draft = s
        val box = Ui.col(a).apply { val p = Ui.dpi(a, 12); setPadding(p, p, p, p) }
        val edit = EditText(a).apply {
            setText(old?.let { Notes.words(it) } ?: ""); setSelection(text.length)
            hint = "글을 적어 주세요"; textSize = 17f; setTextColor(Ui.ON); setHintTextColor(Ui.DIM); maxLines = 4
            inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE
            background = Ui.round(Ui.BG, Ui.dp(a, 12f)); val q = Ui.dpi(a, 12); setPadding(q, q, q, q)
        }
        fun show(t: String = edit.text.toString(), size: Float = s.width, color: Int = s.color) { s = Notes.text(s, t, size, color); v.draft = s }
        edit.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(q: CharSequence?, st: Int, c: Int, af: Int) {}
            override fun onTextChanged(q: CharSequence?, st: Int, b: Int, c: Int) {}
            override fun afterTextChanged(q: android.text.Editable?) { show() }
        })
        val colors = Ui.row(a)
        fun paint() {
            colors.removeAllViews()
            val l = (PenStore.recent(a, false) + PenStore.palettes(a, false)[0].colors).map { it or 0xFF000000.toInt() }.distinct().take(12)
            for (c in l) colors.addView(PenBox.cell(a, c, c == (s.color or 0xFF000000.toInt())).apply { contentDescription = "글자 색"; setOnClickListener { show(color = c); v.textColor = c; PenStore.used(a, false, c); paint() } }, LinearLayout.LayoutParams(Ui.dpi(a, 44), Ui.dpi(a, 44)))
        }
        paint()
        box.addView(edit, LinearLayout.LayoutParams(-1, -2))
        box.addView(Ui.row(a).apply {
            addView(Ui.icon(a, R.drawable.ic_text_decrease, "글자 작게", 44) { show(size = (s.width / 1.15f).coerceAtLeast(8f)); v.textSize = s.width })
            addView(Ui.icon(a, R.drawable.ic_text_increase, "글자 크게", 44) { show(size = (s.width * 1.15f).coerceAtMost(300f)); v.textSize = s.width })
            addView(android.widget.HorizontalScrollView(a).apply { isHorizontalScrollBarEnabled = false; addView(colors) }, LinearLayout.LayoutParams(0, -2, 1f))
            addView(Ui.button(a, "완료", 0) { dlg.dismiss() }, LinearLayout.LayoutParams(-2, Ui.dpi(a, 44)).apply { marginStart = Ui.dpi(a, 6) })
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = Ui.dpi(a, 6) })
        dlg.setContentView(box.apply { val q = Ui.dp(a, 24f); background = android.graphics.drawable.GradientDrawable().apply { setColor(Ui.SURFACE); cornerRadii = floatArrayOf(q, q, q, q, 0f, 0f, 0f, 0f) } })
        dlg.setOnDismissListener {
            save(a, v); v.lookAway(); v.draft = null; v.draftOf = null
            val t = edit.text.toString().trim()
            if (t.isEmpty()) { if (old != null) v.putNote(old, null) }
            else if (old == null || t != Notes.words(old) || s.width != old.width || s.color != old.color) v.putNote(old, Notes.text(s, t))
        }
        dlg.window?.apply {
            setGravity(Gravity.BOTTOM); setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            clearFlags(android.view.WindowManager.LayoutParams.FLAG_DIM_BEHIND); navigationBarColor = Ui.SURFACE
            setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE or android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE)
        }
        dlg.show(); edit.requestFocus()
        v.lookAt(s.pts[0], s.pts[1], s.width)
    }
}
