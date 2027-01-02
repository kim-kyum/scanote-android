#!/bin/bash
# 앱에 넣을 수식 모델을 준비한다: 찾기(MFD)는 그대로, 읽기(MFR)는 int8로 줄인 판. 글자 둘째 읽기(PP-OCRv5)도.
$(command -v python3 || command -v python) -m pip install -q onnxruntime onnx || echo "FAIL pip onnxruntime"
bash ci/fetch_models.sh models-src > models-src.log 2>&1 || true
grep -E "^(ok|FAIL|int8)" models-src.log
D=app/src/main/assets/models
mkdir -p "$D"
rm -f "$D"/*
cp models-src/mfd.onnx "$D"/ 2>/dev/null
cp models-src/q/mfr_encoder.onnx "$D"/ 2>/dev/null
$(command -v python3 || command -v python) ci/split_decoder.py models-src/q/mfr_decoder.onnx "$D" || cp models-src/q/mfr_decoder.onnx "$D"/   # 그림에만 달린 계산을 떼어 식마다 한 번만(1065)
cp models-src/*.json "$D"/ 2>/dev/null
cp ci/rec/ko_rec.onnx ci/rec/ko_rec_blur.onnx ci/rec/ko_rec_dict.txt "$D"/   # 둘째 읽기(한국어 PP-OCRv5를 합성 줄로 더 가르친 것, rec-train 가지)와 초점이 나간 줄용
cp ci/uw/unwarp.onnx "$D"/   # 휜·구겨진 종이 펴기(UVDoc을 합성 사진으로 더 가르친 것, uw-train 가지)
cp ci/hand/hand.onnx "$D"/   # 손글씨 찾기(우리가 합성 시험지로 학습한 것, hand-train 가지)
ls -la "$D"
du -sh "$D"
exit 0
