#!/bin/bash
# 앱에 넣을 수식 모델을 준비한다: 찾기(MFD)는 그대로, 읽기(MFR)는 int8로 줄인 판. 글자 둘째 읽기(PP-OCRv5)도.
$(command -v python3 || command -v python) -m pip install -q onnxruntime onnx || echo "FAIL pip onnxruntime"
bash ci/fetch_models.sh models-src > models-src.log 2>&1 || true
grep -E "^(ok|FAIL|int8)" models-src.log
D=app/src/main/assets/models
mkdir -p "$D"
rm -f "$D"/*
cp models-src/mfd.onnx "$D"/ 2>/dev/null
cp models-src/q/mfr_encoder.onnx models-src/q/mfr_decoder.onnx "$D"/ 2>/dev/null
cp models-src/*.json "$D"/ 2>/dev/null
cp models-src/ko_rec.onnx models-src/ko_rec_dict.txt "$D"/ 2>/dev/null   # 둘째 읽기(한국어 PP-OCRv5)
cp models-src/unwarp.onnx "$D"/ 2>/dev/null   # 휜·구겨진 종이 펴기(UVDoc)
cp ci/hand/hand.onnx "$D"/   # 손글씨 찾기(우리가 합성 시험지로 학습한 것, hand-train 가지)
ls -la "$D"
du -sh "$D"
exit 0
