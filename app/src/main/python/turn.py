"""고치기가 먼저(1063, 사용자: "수정이 바로바로 안되는데?"). 파이썬은 한 번에 한 스레드만 돌아서, 다른 쪽을 변환하는 동안에는
글을 고친 저장이 몇 초씩 밀렸다(폰 녹화에서 11초). 저장하는 동안에는 변환이 자주 불리는 자리에서 잠깐 선다."""
import contextlib
import sys
import threading

_conv = None                     # 변환하는 스레드
_busy = 0                        # 지금 도는 급한 일의 수
_free = threading.Event()
_free.set()
_lock = threading.Lock()


def converting(on):
    global _conv
    _conv = threading.get_ident() if on else None


def breathe():
    """변환이 자주 부른다: 급한 일이 있으면 끝날 때까지 선다. 혹시 안 끝나도 20초 뒤에는 이어 간다"""
    if _busy and threading.get_ident() == _conv:
        _free.wait(20)


@contextlib.contextmanager
def first():
    """급한 일: with turn.first(): …"""
    global _busy
    with _lock:
        _busy += 1
        _free.clear()
        if _busy == 1:
            sys.setswitchinterval(0.0005)     # 변환이 서는 자리에 닿기 전에도 차례를 빨리 넘겨받게
    try:
        yield
    finally:
        with _lock:
            _busy -= 1
            if not _busy:
                sys.setswitchinterval(0.005)
                _free.set()
