#!/bin/bash
PKG=app.scanote
mkdir -p ci-out
adb root || true; sleep 3; adb wait-for-device
adb shell getprop ro.product.cpu.abilist | tee ci-out/abi.txt
adb install -r --abi arm64-v8a app/build/outputs/apk/debug/app-debug.apk 2>&1 | tee -a ci-out/abi.txt
adb install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
R="$PKG.test/androidx.test.runner.AndroidJUnitRunner"
one() { # 이름, 인자...
  local n=$1; shift
  adb logcat -c; adb logcat -b crash -c
  timeout 3000 adb shell am instrument -w "$@" $R > ci-out/$n-instrument.txt 2>&1
  adb shell run-as $PKG cat cache/scan2svg/py_fault.txt > ci-out/$n-fault.txt 2>&1
  adb logcat -b crash -d > ci-out/$n-crash.txt 2>&1
  adb logcat -d -v time | grep -E "scan2svg|python|AndroidRuntime|FATAL|DEBUG|lowmemorykiller|has died|lowmemorykiller|has died|lowmemorykiller|has died|lowmemorykiller|has died|lowmemorykiller|has died|lowmemorykiller|has died|lowmemorykiller|has died|lowmemorykiller|has died|lowmemorykiller|has died|libc  " | tail -n 400 > ci-out/$n-log.txt
  tail -n 3 ci-out/$n-instrument.txt
}
one p_neg64 -e class $PKG.ArmTest#probe -e op neg64
[ "$1" = 06 ] && one quickall -e class $PKG.ArmTest#quick
[ "$1" = 05 ] && one fullcrew -e class $PKG.ArmTest#crew
for k in $1; do one full$k -e class $PKG.ArmTest#full -e only $k; done
adb pull /sdcard/Android/data/$PKG/files/out ci-out/out || true
adb shell ls /data/tombstones > ci-out/tombs.txt 2>&1
for t in $(adb shell ls /data/tombstones 2>/dev/null | tr -d '\r' | grep -v pb | head -4); do adb shell cat /data/tombstones/$t | head -n 400 > ci-out/$t.txt; done
true
