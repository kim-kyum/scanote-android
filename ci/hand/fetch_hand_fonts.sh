#!/bin/bash
# 학습용 손글씨 글꼴(Google Fonts, OFL/Apache). 앱에는 넣지 않는다. 사용: fetch_hand_fonts.sh <손글씨 폴더> <인쇄 글꼴 폴더>
mkdir -p "$1" "$2"
U=https://raw.githubusercontent.com/google/fonts/main
get() { curl -fsSL --retry 3 -g -o "$1/$(basename "$2" | tr -d '[]')" "$U/$2" || echo "FAIL $2"; }
for f in ofl/gaegu/Gaegu-Light.ttf ofl/gaegu/Gaegu-Regular.ttf ofl/nanumpenscript/NanumPenScript-Regular.ttf ofl/nanumbrushscript/NanumBrushScript-Regular.ttf \
  ofl/himelody/HiMelody-Regular.ttf ofl/gamjaflower/GamjaFlower-Regular.ttf ofl/eastseadokdo/EastSeaDokdo-Regular.ttf ofl/poorstory/PoorStory-Regular.ttf \
  ofl/singleday/SingleDay-Regular.ttf ofl/caveat/Caveat%5Bwght%5D.ttf ofl/patrickhand/PatrickHand-Regular.ttf ofl/indieflower/IndieFlower-Regular.ttf \
  ofl/kalam/Kalam-Light.ttf ofl/reeniebeanie/ReenieBeanie.ttf ofl/nothingyoucoulddo/NothingYouCouldDo.ttf ofl/coveredbyyourgrace/CoveredByYourGrace.ttf \
  ofl/shadowsintolight/ShadowsIntoLight.ttf ofl/zeyada/Zeyada.ttf ofl/gloriahallelujah/GloriaHallelujah.ttf ofl/architectsdaughter/ArchitectsDaughter-Regular.ttf \
  ofl/dawningofanewday/DawningofaNewDay.ttf ofl/overtherainbow/OvertheRainbow.ttf ofl/zhimangxing/ZhiMangXing-Regular.ttf ofl/liujianmaocao/LiuJianMaoCao-Regular.ttf \
  ofl/longcang/LongCang-Regular.ttf ofl/yomogi/Yomogi-Regular.ttf apache/homemadeapple/HomemadeApple-Regular.ttf apache/justanotherhand/JustAnotherHand-Regular.ttf \
  ofl/labelleaurore/LaBelleAurore.ttf ofl/waitingforthesunrise/WaitingfortheSunrise.ttf apache/schoolbell/Schoolbell-Regular.ttf \
  ofl/handlee/Handlee-Regular.ttf ofl/gochihand/GochiHand-Regular.ttf ofl/mansalva/Mansalva-Regular.ttf ofl/badscript/BadScript-Regular.ttf ofl/kristi/Kristi-Regular.ttf \
  ofl/kiranghaerang/KirangHaerang-Regular.ttf ofl/cedarvillecursive/Cedarville-Cursive.ttf ofl/giveyouglory/GiveYouGlory.ttf ofl/lovedbytheking/LovedbytheKing.ttf \
  ofl/mrssheppards/MrsSheppards-Regular.ttf ofl/sueellenfrancisco/SueEllenFrancisco-Regular.ttf ofl/neucha/Neucha.ttf ofl/marckscript/MarckScript-Regular.ttf; do get "$1" "$f"; done
for f in ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf ofl/notoserifsc/NotoSerifSC%5Bwght%5D.ttf ofl/zcoolxiaowei/ZCOOLXiaoWei-Regular.ttf; do get "$2" "$f"; done
ls "$1" | wc -l
