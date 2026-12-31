#!/bin/bash
PKG=app.scanote
mkdir -p ci-out
adb root || true; sleep 3; adb wait-for-device
adb install -r --abi arm64-v8a app/build/outputs/apk/debug/app-debug.apk 2>&1 | tee ci-out/abi.txt
adb install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
R="$PKG.test/androidx.test.runner.AndroidJUnitRunner"
one() {
  local n=$1; shift
  adb logcat -c; adb logcat -b crash -c
  timeout 900 adb shell am instrument -w "$@" $R > ci-out/$n-instrument.txt 2>&1
  adb shell run-as $PKG cat cache/scan2svg/py_fault.txt > ci-out/$n-fault.txt 2>&1
  adb logcat -d -v time | grep -E "scan2svg|AndroidRuntime|FATAL|libc  " | tail -n 200 > ci-out/$n-log.txt
  tail -n 2 ci-out/$n-instrument.txt
}
set -- $1
for i in $(seq 60); do
  one guard -e class $PKG.ArmTest#probe -e op guard$1
  grep -a "probe end\|GUARD_" ci-out/guard-log.txt | tail -1 | cut -c1-3500 > ci-out/guard-last.txt
  cp ci-out/guard-fault.txt ci-out/guard-fault-$i.txt
  grep -q GUARD_DONE ci-out/guard-last.txt && break
done
adb shell run-as $PKG cat cache/guard.json > ci-out/guard.json 2>/dev/null
for k in 1 2 3; do one full$2_$k -e class $PKG.ArmTest#full -e only $2; done
adb pull /sdcard/Android/data/$PKG/files/out ci-out/out || true
true
