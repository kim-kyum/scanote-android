"""폰에서 변환이 쓰는 메모리(1064). 여러 쪽을 함께 변환하면 일꾼마다 1~2GB가 들어 시스템이 일꾼을 끈다.
단계가 바뀔 때마다 그 단계의 꼭대기를 적어 두고(stats["memory"], 인식 자료로 함께 온다), 다 쓴 메모리를 시스템에 돌려준다."""
import ctypes
import gc
import json

PEAK = {}        # 단계 → 그 단계의 꼭대기(MB, 밀려난 것 포함)
FILE = None      # 적어 둘 곳: 일꾼이 꺼져도 어디까지 얼마나 썼는지 남는다
_on = None
_libc = None


def _read():
    """(지금 쓰는 MB, 밀려난 MB, 꼭대기 MB). 리눅스가 아니면 None"""
    try:
        v = {}
        with open("/proc/self/status") as fp:
            for s in fp:
                if s.startswith(("VmRSS", "VmSwap", "VmHWM")):
                    v[s.split(":")[0]] = int(s.split()[1]) / 1024
        return v["VmRSS"], v.get("VmSwap", 0.0), v["VmHWM"]
    except Exception:
        return None


def stage(label, heavy=False):
    """label 단계가 끝났다"""
    global _on, _libc
    if heavy:
        gc.collect()
    if _on is None:
        _on = _read() is not None
    if not _on:
        return
    m = _read()
    if m:
        PEAK[label] = max(PEAK.get(label, 0), int(max(m[2], m[0]) + m[1]))
        if FILE:
            try:
                with open(FILE, "w", encoding="utf-8") as fp:
                    json.dump(PEAK, fp, ensure_ascii=False)
            except Exception:
                pass
    try:
        if _libc is None:
            _libc = ctypes.CDLL("libc.so")
        _libc.mallopt(-101, 0)                 # M_PURGE: 풀어 둔 메모리를 시스템에 돌려준다
    except Exception:
        pass
    try:
        with open("/proc/self/clear_refs", "w") as fp:       # 꼭대기를 다시 0부터
            fp.write("5")
    except Exception:
        pass
