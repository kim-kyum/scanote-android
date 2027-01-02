"""안드로이드 앱에서 scan2svg를 부르는 진입점.

앱(Kotlin)이 넘겨주는 bridge 객체로 진행 메시지를 보내고, OCR은 기기 내장 엔진(ML Kit)에 맡긴다.
  bridge.log(문자열)            진행 메시지
  bridge.ocr(PNG 경로) -> JSON  {"words": [{text,x,y,w,h,conf}], "chars": [[글자, 왼쪽, 오른쪽], ...]}
"""
import json
import os
import re
import traceback

import cv2

import scan2svg as S

cv2.setNumThreads(2)      # 여러 쪽을 함께 바꿀 때 쪽마다 코어 수만큼 스레드를 만들었다. 늘려도 빨라지지 않는다(1065에 잼)


class Stopped(BaseException):
    """사용자가 멈추었거나 너무 오래 걸려 앱이 멈춘 변환. Exception이 아니어야 중간의 except Exception에 걸리지 않는다"""


_RUN = dict(tid=None, stop=False)


def stop():
    """변환하고 있는 스레드를 그 자리에서 그만두게 한다(1057: 한 쪽이 멈추면 뒤의 쪽이 모두 막히던 것). 다른 스레드에서 부른다"""
    import ctypes
    _RUN["stop"] = True          # 다음 진행 알림에서도 멈춘다
    t = _RUN["tid"]
    if t is None:
        return False
    for lib in (lambda: ctypes.PyDLL("libpython3.10.so"), lambda: ctypes.pythonapi):
        try:
            return lib().PyThreadState_SetAsyncExc(ctypes.c_ulong(t), ctypes.py_object(Stopped)) > 0
        except Exception:
            pass
    return False


def _alive():
    if _RUN["stop"]:
        raise Stopped()


class _DeviceOcr:
    char_y = True  # 글자 상자의 세로 중심도 준다 → 다시 읽기를 줄들을 쌓은 몇 장으로 끝낼 수 있다

    def __init__(self, bridge, tmp_dir, debug_dir=None, trace_dir=None):
        self.bridge, self.tmp_dir, self.n, self.debug_dir, self.trace_dir = bridge, tmp_dir, 0, debug_dir, trace_dir

    def __call__(self, img, single_line, lang):
        self.n += 1
        path = os.path.join(self.tmp_dir, "ocr_in.png")
        cv2.imwrite(path, img)
        raw = str(self.bridge.ocr(path))
        if self.debug_dir:  # 시험용: OCR에 준 그림과 ML Kit가 돌려준 단어 상자를 그대로 남긴다
            cv2.imwrite(os.path.join(self.debug_dir, f"ocr_{self.n:02d}.png"), img)
            with open(os.path.join(self.debug_dir, f"ocr_{self.n:02d}.json"), "w", encoding="utf-8") as fp:
                fp.write(raw)
        if self.trace_dir:  # 진단 묶음용(늘): ML Kit가 돌려준 그대로 + 준 그림 크기. PC에서 기기 결과를 다시 틀어 볼 수 있게
            try:
                d0 = json.loads(raw)
                d0["shape"] = [int(img.shape[0]), int(img.shape[1])]
                d0["single_line"], d0["lang"] = bool(single_line), str(lang)
                with open(os.path.join(self.trace_dir, f"ocr_{self.n:02d}.json"), "w", encoding="utf-8") as fp:
                    json.dump(d0, fp, ensure_ascii=False)
            except Exception:
                pass
        d = json.loads(raw)
        words = [dict(text=w["text"], x=float(w["x"]), y=float(w["y"]), w=float(w["w"]), h=float(w["h"]),
                      conf=float(w["conf"])) for w in d.get("words", []) if w.get("text", "").strip()]
        chars = [(c[0], float(c[1]), float(c[2])) + ((float(c[3]),) if len(c) > 3 else ()) for c in d.get("chars", [])]
        return words, chars


class _DeviceMath:
    """수식 찾기·읽기를 앱의 ONNX Runtime으로(math_ocr.py의 전·후처리 + Kotlin Ort.kt의 실행)."""

    def __init__(self, bridge, model_dir, cache_dir, font_dirs):
        import math_ocr
        runner = math_ocr.DeviceRunner(bridge, os.path.join(cache_dir, "ort"))
        self.finder = math_ocr.MathFinder(runner)
        self.reader = math_ocr.MathReader(runner, model_dir)
        self.font = math_ocr.math_font(list(font_dirs) + [model_dir])

    def find(self, bgr):
        return self.finder.find(bgr)

    def read(self, crop):
        return self.reader.read(crop)


_FAULT = None


def _fault_on(cache_dir):
    """파이썬·네이티브 코드가 멈추면(SIGSEGV 등) 그때의 파이썬 호출 위치를 파일에 남긴다(다음 실행 때 앱이 보여 준다)."""
    global _FAULT
    try:
        import faulthandler
        if _FAULT is None:
            _FAULT = open(os.path.join(str(cache_dir), "py_fault.txt"), "w")
            faulthandler.enable(_FAULT, all_threads=True)
    except Exception:
        pass


def _shared(cache_dir):
    """글꼴 색인·사전을 두는 폴더: 일꾼(…/w1)마다 새로 만들지 않고 위 폴더의 것을 함께 쓴다(1064)"""
    d = str(cache_dir)
    return os.path.dirname(d) if re.fullmatch(r"w\d", os.path.basename(d)) else d


def _options(opts):
    """앱 설정(JSON 문자열): {"fallback_font": true, "context_check": true}"""
    try:
        o = json.loads(str(opts)) if opts else {}
    except Exception:
        o = {}
    S.FALLBACK_FONT = bool(o.get("fallback_font", True))
    S.CONTEXT_CHECK = bool(o.get("context_check", True))
    S.PAPER_A4 = bool(o.get("paper_a4", True))
    return o


def _progress(bridge):
    def p(frac, label=""):
        import turn
        turn.breathe()
        try:
            bridge.progress(float(frac), str(label))
        except Exception:
            pass
    return p


def quick_scan(image_path, page_dir, flat=False, opts="", bridge=None, model_dir="", cache_dir="", large=""):
    """찍자마자 보여 줄 스캔(result_quick.jpg). 다른 쪽을 변환하는 동안에도 다른 스레드에서 부른다. 돌려주는 값(JSON): {"ok", "w", "h", "sec", "spread"}
    large: 두 쪽으로 나눌 큰 스캔을 이 파일에 만든다(같은 자리, 더 촘촘하게)"""
    try:
        import time as _t
        import quick
        if cache_dir:
            _fault_on(cache_dir)
        t0 = _t.time()
        try:
            a4 = bool(json.loads(str(opts)).get("paper_a4", True)) if opts else True
        except Exception:
            a4 = True
        runner = None
        try:
            import crumple
            import math_ocr
            if bridge is not None and crumple.available(model_dir):
                runner = math_ocr.DeviceRunner(bridge, os.path.join(str(cache_dir), "ort_quick"))
        except Exception:
            pass
        info = {}
        big = str(large or "")
        w, h = quick.scan(str(image_path), big or os.path.join(str(page_dir), "result_quick.jpg"), flat=bool(flat), a4=a4, runner=runner,
                          side=3400 if big else 2400, sharp=not big, info=info)
        r = json.dumps(dict(ok=True, w=w, h=h, sec=round(_t.time() - t0, 2), spread=round(info.get("spread") or 0.0, 4)))
        with open(os.path.join(str(page_dir), "quick.json"), "w") as fp:          # 폰에서 바로 스캔에 걸린 시간을 진단 묶음에
            fp.write(r)
        return r
    except BaseException as e:
        return json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}"), ensure_ascii=False)


def run(image_path, out_dir, font_dirs, cache_dir, bridge, model_dir="", opts=""):
    """사진 한 장을 변환한다. 결과 파일은 out_dir에: result.svg, result_preview.png, result_compare.jpg, result_report.json
    돌려주는 값은 JSON 문자열: {"ok": true, "stats": {...}} 또는 {"ok": false, "error": "...", "trace": "..."}"""
    try:
        image_path, out_dir, cache_dir = str(image_path), str(out_dir), str(cache_dir)
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
        _fault_on(cache_dir)
        def sink(s):
            _alive()
            bridge.log(str(s))
        S.LOG_SINK = sink
        S.PROGRESS = _progress(bridge)
        o = _options(opts)
        rect = not bool(o.get("no_rectify"))  # 불러온 PDF 쪽: 이미 반듯하다
        S.CACHE_DIR = _shared(cache_dir)
        try:   # 사전은 용지를 펴는 동안 옆에서 미리 읽어 둔다
            import threading
            import korean_lm
            threading.Thread(target=korean_lm.lexicon, daemon=True).start()
        except Exception:
            pass
        dbg = os.path.join(out_dir, "debug") if o.get("debug") else None
        if dbg:
            os.makedirs(dbg, exist_ok=True)
        # 진단 묶음에 넣을 기기 OCR 기록(작은 JSON들 + 편 쪽 그림). 지난 변환의 것은 지운다
        trace = os.path.join(out_dir, "trace")
        try:
            import shutil
            shutil.rmtree(trace, ignore_errors=True)
            os.makedirs(trace, exist_ok=True)
        except Exception:
            trace = None
        import memory
        memory.PEAK.clear()
        memory.FILE = os.path.join(trace, "memory.json") if trace else None
        ocr = _DeviceOcr(bridge, cache_dir, dbg, trace)
        S.OCR_BACKEND = ocr
        S.MATH_BACKEND = None
        if model_dir and os.path.exists(os.path.join(str(model_dir), "mfd.onnx")):
            try:
                S.MATH_BACKEND = _DeviceMath(bridge, str(model_dir), cache_dir, [str(d) for d in font_dirs])
            except Exception as e:
                bridge.log(f"    ! 수식 인식을 준비하지 못함({type(e).__name__}: {e})")
        S.LINE_READER = None
        S.HAND_RUNNER = S.UNWARP_RUNNER = None
        try:
            import crumple
            import math_ocr
            if bridge is not None and crumple.available(model_dir):
                S.UNWARP_RUNNER = math_ocr.DeviceRunner(bridge, os.path.join(cache_dir, "ort_unwarp"))
        except Exception:
            pass
        try:
            import hand
            import math_ocr
            if bridge is not None and hand.available(model_dir):
                S.HAND_RUNNER = math_ocr.DeviceRunner(bridge, os.path.join(cache_dir, "ort_hand"))
        except Exception:
            pass
        try:   # 둘째 읽기(한국어 PP-OCRv5): 모델이 들어 있을 때만
            import math_ocr
            import ppocr
            if ppocr.available(model_dir):
                S.LINE_READER = ppocr.LineReader(math_ocr.DeviceRunner(bridge, os.path.join(cache_dir, "ort")), str(model_dir))
            S.FONT_NET = None
            if os.path.exists(os.path.join(str(model_dir), "font.onnx")) and os.path.exists(os.path.join(str(model_dir), "font_proto.npz")):
                import fontnet
                S.FONT_NET = fontnet.FontNet(math_ocr.DeviceRunner(bridge, os.path.join(cache_dir, "ort")), str(model_dir))
        except Exception as e:
            bridge.log(f"    ! 둘째 읽기를 준비하지 못함({type(e).__name__}: {e})")
        seen = os.path.join(os.path.dirname(os.path.abspath(out_dir)), "fonts_seen.json")   # 같은 문서의 앞 쪽에서 찾은 글꼴(1064)
        S.DOC_FONTS = None
        try:
            with open(seen, encoding="utf-8") as fp:
                S.DOC_FONTS = json.load(fp)
        except Exception:
            pass
        # 1단계: 펴기·보정만 먼저 해서 '스캔'을 내놓는다(앱이 바로 열고 필기할 수 있게)
        import time as _t
        t0 = _t.time()
        prepared = S.prepare(image_path, max_side=2400, do_rectify=rect)
        flat = prepared[0]
        import cv2
        import retake
        if retake.items(out_dir):                    # 가까이서 다시 찍은 곳(1061)
            flat = retake.apply(flat, out_dir, S, bridge.log)
            prepared = (flat, *prepared[1:])
        tmp = os.path.join(out_dir, "result_scan.jpg.tmp")
        cv2.imwrite(tmp + ".jpg", flat, [cv2.IMWRITE_JPEG_QUALITY, 90])
        os.replace(tmp + ".jpg", os.path.join(out_dir, "result_scan.jpg"))
        h, w = flat.shape[:2]
        early = os.path.join(out_dir, "result_quick.jpg")   # 먼저 보여 준 스캔에 쓴 필기를 옮길 자리표
        try:
            os.remove(os.path.join(out_dir, "ink_map.json"))
        except OSError:
            pass
        if os.path.exists(early):
            try:
                import quick
                quick.remap(early, flat, os.path.join(out_dir, "ink_map.json"))
            except Exception as e:
                bridge.log(f"    (필기 자리표를 만들지 못함: {type(e).__name__}: {e})")
        if trace:  # 재구성에 들어가는 그대로(무손실): PC에서 같은 입력으로 다시 돌린다(dev_local/run_replay.py)
            try:
                cv2.imwrite(os.path.join(trace, "prepared.png"), flat)
                with open(os.path.join(trace, "prepared.json"), "w", encoding="utf-8") as fp:
                    json.dump(dict(page_mm=list(prepared[1]) if prepared[1] else None, found=bool(prepared[2])), fp)
            except Exception:
                pass
        bridge.log(f"[1] 스캔 준비 {w}x{h} ({_t.time() - t0:.1f}s)")
        try:
            bridge.scanReady(int(w), int(h))
        except Exception:
            pass
        # 2단계: 재구성
        prof = None
        if os.path.exists(os.path.join(cache_dir, "profile.on")):   # 개발용: 어디서 시간이 드는지(adb로 이 파일을 만들었을 때만)
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
        stats = S.process(image_path, os.path.join(out_dir, "result.svg"),
                          font_dirs=[str(d) for d in font_dirs], max_side=2400, do_rectify=rect, prepared=prepared,
                          debug_dir=dbg)
        if prof is not None:
            import pstats
            prof.disable()
            with open(os.path.join(out_dir, "profile.txt"), "w", encoding="utf-8") as fp:
                for key in ("tottime", "cumulative"):
                    pstats.Stats(prof, stream=fp).strip_dirs().sort_stats(key).print_stats(60)
        stats["ocr_calls"] = ocr.n
        stats["memory"] = dict(memory.PEAK)
        if S.FOUND_FONTS:
            try:
                with open(f"{seen}.{os.getpid()}", "w", encoding="utf-8") as fp:
                    json.dump({**(S.DOC_FONTS or {}), **S.FOUND_FONTS}, fp, ensure_ascii=False)
                os.replace(f"{seen}.{os.getpid()}", seen)
            except Exception:
                pass
        return json.dumps(dict(ok=True, stats=stats), ensure_ascii=False, default=str)
    except BaseException as e:  # process()는 입력이 잘못되면 SystemExit를 던진다
        return json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()), ensure_ascii=False)


def retake_try(page_dir, shot_dir, box):
    """가까이서 다시 찍은 사진을 스캔에 넣어 본다 → {"ok":…, "error":…}. 남기는 그림은 retake.trial"""
    try:
        import retake
        import scan2svg as S
        return json.dumps(retake.trial(str(page_dir), str(shot_dir), json.loads(box), S), ensure_ascii=False)
    except BaseException as e:
        return json.dumps(dict(ok=False, error="다시 찍은 사진을 넣지 못했어요", why=f"{type(e).__name__}: {e}"), ensure_ascii=False)


def retake_keep(page_dir, box):
    import retake
    retake.keep(str(page_dir), json.loads(box))


def formula_preview(tex):
    """수식 고치기 창의 미리보기: LaTeX → {"box": [x, y, 너비, 높이], "d": 경로 하나로 이은 글}. 아직 덜 쓴 식이면 ""."""
    try:
        import math_ocr
        import xml.etree.ElementTree as ET
        r = math_ocr.latex_svg(str(tex), 100, None)
        if r is None:
            return ""
        root = ET.fromstring(r[0])
        d = []
        for e in root.iter():
            t = e.tag.rsplit("}", 1)[-1]
            if t == "path":
                d.append(e.get("d") or "")
            elif t == "rect":
                x, y, w, h = (float(e.get(k) or 0) for k in ("x", "y", "width", "height"))
                d.append(f"M {x} {y} L {x + w} {y} L {x + w} {y + h} L {x} {y + h} Z")
        d = " ".join(d).strip()
        return json.dumps({"box": [float(v) for v in root.get("viewBox").split()], "d": d}) if d else ""
    except Exception:
        return ""


def warm_edit(page_dir, font_dirs, cache_dir):
    """고치기 준비: result.svg를 임시 PDF로 한 번 만들어 글꼴 자료(svg2pdf의 기억)를 채운다. 첫 고치기가 빨라진다."""
    try:
        import svg2pdf
        svg = os.path.join(str(page_dir), "result.svg")
        if os.path.isfile(svg):
            tmp = os.path.join(str(cache_dir), "warm_edit.pdf")
            svg2pdf.svg_to_pdf(svg, tmp, _faces(font_dirs, cache_dir))
            os.remove(tmp)
        return "ok"
    except BaseException as e:
        return f"{type(e).__name__}: {e}"


_FACES = {}


def _faces(font_dirs, cache_dir):
    """글꼴 목록. 고치기마다 글꼴 폴더 수백 개를 다시 훑지 않게, 폴더의 파일 목록이 그대로면 기억해 둔 것을 쓴다."""
    S.CACHE_DIR = _shared(cache_dir)
    dirs = [str(d) for d in font_dirs] + S.default_font_dirs()
    sig = []
    for d in dirs:
        try:
            sig.append((d, tuple(sorted(os.listdir(d))), os.path.getmtime(d)))
        except OSError:
            sig.append((d, None, 0))
    sig = tuple(sig)
    got = _FACES.get("sig")
    if got != sig:
        _FACES["faces"] = S.load_fonts(dirs)  # 변환 때와 같은 글꼴 색인 캐시
        _FACES["sig"] = sig
    return _FACES["faces"]


def run_page(image_path, page_dir, font_dirs, cache_dir, bridge, model_dir="", opts=""):
    """문서함의 한 쪽을 변환한다. page_dir에 result.svg, result_scan.jpg(펴고 보정한 원본), page.pdf(화면 표시·내보내기용),
    result_report.json을 남긴다. 돌려주는 값은 run()과 같은 JSON."""
    import threading
    import time
    import turn
    _RUN.update(tid=threading.get_ident(), stop=False)
    turn.converting(True)
    try:
        r = json.loads(run(image_path, page_dir, font_dirs, cache_dir, bridge, model_dir, opts))
    except Stopped:
        r = dict(ok=False, error="Stopped")
    finally:
        _RUN["tid"] = None
        turn.converting(False)
    if not r.get("ok"):
        return json.dumps(r, ensure_ascii=False)
    try:
        import svg2pdf
        t = time.time()
        page_dir = str(page_dir)
        info = svg2pdf.svg_to_pdf(os.path.join(page_dir, "result.svg"), os.path.join(page_dir, "page.pdf"),
                                  _faces(font_dirs, cache_dir))
        r["stats"]["pdf_sec"] = round(time.time() - t, 2)
        r["stats"]["pdf"] = info
        bridge.log(f"[7] PDF 쪽 만들기 ({r['stats']['pdf_sec']}s)")
    except BaseException as e:
        r["stats"]["pdf_error"] = f"{type(e).__name__}: {e}"
        r["pdf_trace"] = traceback.format_exc()
    return json.dumps(r, ensure_ascii=False, default=str)


def apply_edits(page_dir, edits_json, font_dirs, cache_dir):
    """편집 작업 목록(JSON 배열)을 원본 요소에 처음부터 적용해 result.svg·page.pdf·elements.json을 다시 만든다.
    돌려주는 값: {"ok": true, "applied": n, "failed": [...]} 또는 {"ok": false, "error": ...}"""
    try:
        import edit
        _fault_on(cache_dir)
        edits = json.loads(str(edits_json)) if edits_json else []
        import turn
        with turn.first():
            r = edit.apply_edits(str(page_dir), edits, _faces(font_dirs, cache_dir))
        return json.dumps(dict(ok=True, **r), ensure_ascii=False)
    except BaseException as e:
        return json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()), ensure_ascii=False)


def font_families(font_dirs, cache_dir):
    """글꼴 모음 이름과 굵기들 [[이름, [굵기…], 고정폭?, 명조?], …] (이름순)"""
    try:
        fam = {}
        for f in _faces(font_dirs, cache_dir):
            if f.italic:
                continue
            fam.setdefault(f.family, set()).add(int(f.weight))
            fam.setdefault("__mono__" + f.family, S.is_mono(f))
            fam.setdefault("__serif__" + f.family, S.is_serif(f))
            fam.setdefault("__ko__" + f.family, bool(f.supports("가") and f.supports("한")))
            fam.setdefault("__path__" + f.family, {})[str(int(f.weight))] = [getattr(f, "path", None), int(getattr(f, "index", 0) or 0), [float(v) for v in (getattr(f, "var", None) or [])]]
        out = [[k, sorted(v), fam["__mono__" + k], fam["__serif__" + k], fam["__path__" + k], fam["__ko__" + k]] for k, v in fam.items() if not k.startswith("__")]
        out.sort(key=lambda x: (not fam["__ko__" + x[0]], x[0].lower()))    # 한글이 되는 글꼴 먼저
        return json.dumps(out, ensure_ascii=False)
    except BaseException:
        return "[]"


def page_text(page_dir):
    """쪽의 글자 줄 [[id, 글], ...] (위에서 아래로)"""
    try:
        import edit
        return json.dumps(edit.text_of(str(page_dir)), ensure_ascii=False)
    except BaseException:
        return "[]"


def remove_handwriting(scan_path, out_path, cache_dir, bridge, model_dir):
    """편 스캔에서 손글씨만 지운 그림을 out_path에. 돌려주는 값(JSON): {"ok": true, "erased": 지운 잉크 비율} — 손글씨가 없으면 erased 0"""
    try:
        import hand
        import math_ocr
        img = cv2.imread(str(scan_path))
        if img is None:
            raise IOError("스캔 그림을 읽지 못함")
        os.makedirs(str(cache_dir), exist_ok=True)
        out, frac = hand.clean(math_ocr.DeviceRunner(bridge, os.path.join(str(cache_dir), "ort_hand")), img)
        if frac > 0:
            cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return json.dumps(dict(ok=True, erased=frac))
    except BaseException as e:
        return json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()), ensure_ascii=False)


def export_pdf(spec_json, out_pdf, font_dirs, cache_dir, tell=None):
    """여러 쪽을 PDF 하나로 묶는다(필기 포함).
    spec_json: {"title": "...", "pages": [{"svg": 경로, "ink": 경로|null, "scan": 경로|null}, ...]}"""
    try:
        import svg2pdf
        spec = json.loads(str(spec_json))
        info = svg2pdf.pages_to_pdf(spec["pages"], str(out_pdf), _faces(font_dirs, cache_dir), spec.get("title"), tell, spec.get("pics"))
        return json.dumps(dict(ok=True, info=info), ensure_ascii=False)
    except BaseException as e:
        return json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()), ensure_ascii=False)


def export_docx(spec_json, out_docx, font_dirs, cache_dir, tell=None):
    """여러 쪽을 워드 문서 하나로. spec_json: {"title": "...", "pages": [wordfile.pages_to_docx의 쪽, ...]}"""
    try:
        import wordfile
        spec = json.loads(str(spec_json))
        info = wordfile.pages_to_docx(spec["pages"], str(out_docx), _faces(font_dirs, cache_dir), spec.get("title"), tell)
        return json.dumps(dict(ok=True, info=info), ensure_ascii=False)
    except BaseException as e:
        return json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()), ensure_ascii=False)


def find_quad_nv21(data, w, h):
    """스캔 카메라용: 작은 미리보기 한 장(NV21 바이트)에서 엔진과 같은 방법으로 종이 네 모서리를 찾는다.
    돌려주는 값: "x0,y0,x1,y1,x2,y2,x3,y3"(0..1, TL TR BR BL) 또는 ""(못 찾음)."""
    try:
        import numpy as np
        w, h = int(w), int(h)
        a = np.frombuffer(bytes(data), np.uint8)
        img = cv2.cvtColor(a[:w * h * 3 // 2].reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV21)
        q = S.find_page_quad(img, side=max(w, h), refine=False)
        if q is None:
            return ""
        return ",".join(f"{v / (w if i % 2 == 0 else h):.5f}" for i, v in enumerate(q.ravel().tolist()))
    except BaseException:
        return ""


OUTLINE_N = 8  # 변마다 나누는 칸 수(점은 n+1개, 양 끝이 꼭짓점)


def find_outline_nv21(data, w, h):
    """스캔 카메라용: 작은 미리보기 한 장(NV21)에서 종이 네 모서리와, 휜 대로의 네 변(곡선)을 찾는다.
    돌려주는 값: "x0,y0,…,x3,y3|위 변 점들,오른쪽,아래,왼쪽"(0..1, 꼭짓점 TL TR BR BL, 변마다 OUTLINE_N+1점이
    꼭짓점 i → i+1 차례, 양 끝은 꼭짓점과 같음) 또는 ""(못 찾음)."""
    try:
        import numpy as np
        import page3d
        w, h = int(w), int(h)
        a = np.frombuffer(bytes(data), np.uint8)
        img = cv2.cvtColor(a[:w * h * 3 // 2].reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV21)
        sx = np.array([w, h], np.float64)

        def fmt(p):
            return ",".join(f"{v:.5f}" for v in (np.clip(np.asarray(p, np.float64) / sx, 0, 1)).ravel().tolist())
        # 종이 색으로 먼저(제목 띠·옆 공책·스프링에 속지 않는다). 작게 잡혔으면 색 있는 종이 안의 흰 상자가 아닌지 예전 방법과 견준다
        r = None
        try:
            import paper
            r = paper.find(img, side=320, fine=0, n=OUTLINE_N)
            if r is not None and r["area"] < 0.15:
                q = S.find_page_quad(img, side=max(w, h), refine=False)
                if q is not None and paper.outside_uniform(img, r["poly"], [np.linspace(q[i], q[(i + 1) % 4], 9) for i in range(4)]):
                    r = None
        except Exception:
            r = None
        if r is not None:
            return fmt(r["quad"]) + "|" + fmt(np.concatenate(r["edges"]))
        q = S.find_page_quad(img, side=max(w, h), refine=False)
        if q is None:
            return ""
        q = np.asarray(q, np.float64)
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
        best = page3d.outline(gray, q, n=OUTLINE_N)
        if sum(best[2]) < 4:  # 밝기로 못 찾은 변(연한 색 책상)은 '종이다움'으로
            P = cv2.GaussianBlur(S._paperness(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)).astype(np.float32), (0, 0), 1.0)
            o2 = page3d.outline(P, q, n=OUTLINE_N)
            if sum(o2[2]) > sum(best[2]):
                best = o2
        corners, edges, found = best
        # 찾은 꼭짓점이 사각형에서 너무 멀면(엉뚱한 곳을 경계로 잡음) 사각형 그대로
        if np.max(np.linalg.norm(corners - q, axis=1)) > 0.12 * max(w, h):
            corners, edges = q, [np.linspace(q[i], q[(i + 1) % 4], OUTLINE_N + 1) for i in range(4)]
        return fmt(corners) + "|" + fmt(np.concatenate(edges))
    except BaseException:
        return ""


def versions():
    """앱 정보 화면·테스트용: 들어 있는 라이브러리 버전과 조판 방식."""
    import numpy
    import PIL
    from PIL import features
    return json.dumps(dict(opencv=cv2.__version__, numpy=numpy.__version__, pillow=PIL.__version__,
                           raqm=bool(features.check("raqm")), freetype=features.version("freetype2")))


def font_probe(out_dir, font_dirs, text="요일 과학 동아리 Abc 2026"):
    """검사용: 글꼴이 이 기기에서 제대로 그려지는지 눈으로 볼 표본 그림(font_probe.png)을 만든다.
    font_dirs의 글꼴 전부와, 기기 글꼴 가운데 몇 가지를 한 줄씩 그리고 글자 폭도 적어 돌려준다."""
    from PIL import Image, ImageDraw
    out_dir = str(out_dir)
    rows, notes = [], []
    picked = []
    for d in [str(x) for x in font_dirs]:
        for root, _, files in os.walk(d):
            for fn in sorted(files):
                if fn.lower().endswith((".ttf", ".otf", ".ttc", ".otc")):
                    try:
                        picked += [S.Face(f) for f in S._scan_font_file(os.path.join(root, fn))]
                    except Exception as e:
                        notes.append(f"{fn}: 읽지 못함 {type(e).__name__}: {e}")
    system = S.load_fonts(S.default_font_dirs(), cache_path=os.path.join(out_dir, "probe_fonts.json"))
    picked += [f for f in system if f.family in ("Noto Sans CJK KR", "Noto Serif CJK KR", "Roboto") and f.weight in (400, 700)
               and not f.italic][:8]
    for f in picked:
        label = f"{f.family} / {f.style} / {f.weight} / {os.path.basename(f.path)}" + (f" var={f.var}" if f.var else "")
        im = Image.new("L", (1100, 96), 255)
        d = ImageDraw.Draw(im)
        d.text((8, 2), label.encode("ascii", "replace").decode(), fill=0)
        try:
            font = f.pil(48.0)
            S.t_draw(d, (12, 76), text, font, fill=0)
            note = f"{label}: 폭 {S.t_len(font, text):.1f}px, 요={f.adv('요'):.3f} A={f.adv('A'):.3f} 먹 {int((255 - __import__('numpy').asarray(im)[18:]).sum() // 255)}"
            try:
                note += f" axes={[(a['minimum'], a['default'], a['maximum']) for a in font.get_variation_axes()]}"
            except Exception:
                pass
        except Exception as e:
            note = f"{label}: 그리지 못함 {type(e).__name__}: {e}"
        notes.append(note)
        rows.append(im)
    if rows:
        sheet = Image.new("L", (1100, 96 * len(rows)), 255)
        for i, im in enumerate(rows):
            sheet.paste(im, (0, 96 * i))
        sheet.save(os.path.join(out_dir, "font_probe.png"))
    return "\n".join(notes)

