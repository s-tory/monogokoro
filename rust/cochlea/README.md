# 聴覚（蝸牛）

アームの耳。I2S の MEMS マイク（ICS-43434）2 個と XIAO ESP32-C3 で、2ch の生音を USB で PC に流す。音の使い道は、デーモンの驚愕反射（大きな音で腕が一瞬止まる）だけ。空腹 LED もこのボードに付ける（下の「空腹 LED」）。反射の側の説明と数字は、デーモンの README の「[The startle reflex (brainstem)](../so101_impedance_ctrl/README.md#the-startle-reflex-brainstem)」にある。

このボードは、グリッパーの滑りを聞く触覚（パチニ小体）として 2026-12-07 に始めた。2026-12-18 に、腕が動くと滑りの音が雑音に 15〜20 dB 埋もれると測って、滑り反射は見送った。基板もファームも作り直さずに、マイクを耳の位置へ移した。そのときの記録は [`unsolved_trials/pacinian_corpuscle`](../../unsolved_trials/pacinian_corpuscle/README.md) にある。

## 耳の置き方（2026-12-21 時点）

- 手首のステレオカメラの後ろに 1 個ずつ、左右対称に立てた。間隔は 90 mm（tory の値）。手首を回すと耳も一緒に向きを変える
- 両耳の時間差は最大で約 262 µs で、16 kHz では約 4.2 サンプル（導いた値：0.09 m ÷ 343 m/s。測っていない）
- マイクと XIAO は指先にあったころと同じ部品で、ファームも変えていない

![手首のカメラ基板の後ろに立てたマイク基板。奥のカメラの後ろにもう1枚](media/ears_v0.jpg)

手前のカメラ基板の後ろに立っている小さな板が耳（ICS-43434）で、奥のカメラの後ろにもう 1 枚ある。ピン名の印字がある面（音孔の開いている面）が外を向いている。どちらが左右かは写真からは言わない。写真は 2026-12-23 に受け取った（撮った日の記録は無い）。

![耳の近く。ICS-43434 I2S Mic の印字](media/ears_mic_v0.jpg)

以下の仕様は試行錯誤的に決まった（2026-12-21）：

- **スロットと耳**：スロット 0 がアームから見て左の耳、スロット 1 が右の耳
- **音孔の向き**：両耳とも外向き。ICS-43434 の音孔は基板を貫く穴で、ピン名が印字された面に開いている
- **驚愕反射の閾値**：右耳（スロット 1）で −25 dBFS、差の条件（`--startle-margin-db`）なし。根拠の数字はデーモンの README の「[With ears (2026-12-21)](../so101_impedance_ctrl/README.md#with-ears-2026-12-21)」

## 回路図

![回路図 · XIAO ESP32-C3とI2S MEMSマイク2ch](media/circuit.svg)

点のあるところだけが接続で、点のない交差はつながっていない。GPIO2・8・9は起動時の設定ピンなので避け、D1〜D3（GPIO3〜5）を使う。

マイクは ICS-43434（Adafruit のブレークアウト、product 6049）。ピン名は基板の印字。部品は Adafruit の回路図（GitHub の [Adafruit-I2S-MEMS-Microphone-Breakout-PCB](https://github.com/adafruit/Adafruit-I2S-MEMS-Microphone-Breakout-PCB)）で確認した：パスコン 0.1µF と 1µF、SEL と DOUT にそれぞれ 47kΩ のプルダウン、DOUT に直列 68Ω。外付け部品は要らない。

- DOUT を2枚で共有すると、プルダウンは並列で約 23.5kΩ になる。データシートの推奨は 100kΩ（導いた値で、測っていない）
- SEL は基板上のプルダウンで既定が左。外れたときと区別するため、M1 も GND に結ぶ

![2026-12-10 に配線した実物](media/wired_v0.jpg)

2026-12-10 の実物。グリッパーに付ける前の空中配線で、左上が XIAO、右下が ICS-43434 基板（2枚目は右奥に縁だけ写っている）。どの線がどのピンかは写真では追えないので、叩くテストで確かめる。

## ファームウェア（XIAO ESP32-C3、Rust）

`src/bin/main.rs` は、音については生音モードだけ。16 kHz、ステレオで、両スロットを 16 bit に丸めて 128 フレーム（8 ms）ごとに 1 パケット送る。パケットの形はファームの先頭のコメントにあり、デーモンの `startle.rs` がそれを読む。パケットの印 `PCv0` はパチニ小体（Pacinian corpuscle）の頭文字のままにしてある。変えるとデーモンと噛み合わなくなるため。

```bash
cd rust/cochlea && cargo build --release
espflash flash --chip esp32c3 target/riscv32imc-unknown-none-elf/release/cochlea
conda run -n monogokoro python host/listen.py                 # スロットごとの音量を100msごとに表示
conda run -n monogokoro python host/listen.py --wav tap.wav --seconds 20
```

`cargo run` の既定ランナーは `--monitor` 付きで、ポートを掴んでバイナリを文字として流すので使わない。どちらのスロットがどのマイクかはファームでは決めず、指で叩いて決める。

### 空腹 LED

D10（GPIO10）→ 1kΩ → LED の足の長いほう → 短いほう → GND。デーモンが `--hunger-volts` で決めた段階を毎秒 1 回送る。

| 段階                   | LED                                            |
| ---------------------- | ---------------------------------------------- |
| 空腹でない             | 点灯                                           |
| 空腹                   | 1.5 秒点いて 1.5 秒消える                      |
| はらぺこ、もう動けない | 0.3 秒点いて 0.3 秒消える                      |
| 脱力                   | 吐息。1.0 秒で明るく、0.9 秒で暗く、0.6 秒休む |
| 指示が 3 秒途切れた    | 消灯                                           |

光っていれば、どの光り方でも「デーモンが生きている」ことも意味する。明るさは 20 kHz の PWM で変える（マイクに聞こえる 8 kHz より上）。PC が読むのをやめるとファームは送信で待ち続けるので、光り方と時間切れはタイマー割り込みで動かす。配線の確認は、デーモンを止めて `conda run -n monogokoro python host/led.py 1`（`4` で吐息）。

何 V でどの段階になるかと、アームの動きは [視床下部の README](../so101_impedance_ctrl/src/hypothalamus/README.md)。

16kHz はマイクの低消費電力モード（データシートで 6.25〜18.75kHz）に入る。高性能モードは 23〜51.6kHz。データシートの周波数特性は 60Hz〜20kHz。
