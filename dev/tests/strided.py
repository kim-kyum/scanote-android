"""폰용(arm64) numpy 1.26이 배열 끝을 넘겨 읽는 모양을 엔진 소스에서 찾는다: -x[..., k], abs(x[:, k]), isnan(x[..., 0]), x[:, 1] ** 2 …
(붙어 있지 않은 float32의 한 항 계산. x86에서는 멀쩡해서 PC·에뮬레이터 시험으로는 안 드러난다.) armsafe가 앱에서 한꺼번에 막지만, 소스에도 남기지 않는다.
하나라도 있으면 1로 끝난다. x[..., k].copy()로 고친다"""
import ast
import glob
import os
import sys

FN = {"abs", "absolute", "sqrt", "square", "negative", "reciprocal", "isnan", "isfinite", "isinf", "signbit", "fabs", "nan_to_num",
      "floor", "ceil", "rint", "round", "around", "trunc", "fix", "sin", "cos", "tan", "tanh", "exp", "log", "log2", "log10", "cbrt", "degrees", "radians"}


def strided(n):
    if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Tuple):
        last = n.slice.elts[-1]
        return not (isinstance(last, ast.Slice) and last.step is None) and \
            any(isinstance(e, ast.Slice) or isinstance(e, ast.Constant) and e.value is ... for e in n.slice.elts[:-1])
    if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice) and n.slice.step is not None:
        return True
    return isinstance(n, ast.Attribute) and n.attr == "T"


bad = 0
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../app/src/main/python/*.py"))):
    for n in ast.walk(ast.parse(open(f, encoding="utf-8").read())):
        o = None
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            o = n.operand
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            o = n.left
        elif isinstance(n, ast.Call) and n.args and (isinstance(n.func, ast.Attribute) and n.func.attr in FN or isinstance(n.func, ast.Name) and n.func.id == "abs"):
            o = n.args[0]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "round":      # x[:, 0].round()
            o = n.func.value
        if o is not None and strided(o):
            bad += 1
            print(f"{os.path.basename(f)}:{n.lineno}  {ast.unparse(n)[:80]}")
print("붙어 있지 않은 한 항 계산", bad, "곳")
sys.exit(bad > 0)
