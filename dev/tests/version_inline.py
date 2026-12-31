"""버전 번호가 옛것으로 남지 않는지(1062).
BuildConfig.VERSION_*는 상수라 코틀린이 값을 박아 넣고, 번호만 바꿔 지으면 그 파일은 다시 짓지 않는다
(1061 앱이 스스로를 1060으로 알고 계속 업데이트하라고 했다). 코틀린에서는 Updater.installed()만 쓴다."""
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[2] / "app/src/main/java"
bad = [f"{f.name}:{i}" for f in root.rglob("*.kt") for i, l in enumerate(f.read_text(encoding="utf-8").splitlines(), 1)
       if "BuildConfig.VERSION_" in l.split("//")[0] and not l.strip().startswith(("*", "/*"))]
print("상수 버전을 쓰는 곳:", bad or "없음")
sys.exit(1 if bad else 0)
