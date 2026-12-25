# ものごころ=MONOGOKORO, Thinks of Things, 物心

**日本語** | [English](README_EN.md) | [简体中文](README_CN.md)

<p align="center">
  <a href="https://www.youtube.com/watch?v=skqLuFOSNOQ"><img src="media/readme/sample_preview.webp" width="480"
       alt="SO-101 が待機姿勢から緑の皿のポテチを1枚つまみ、手前の皿に置いて待機姿勢に戻る（等速）。クリックで YouTube の動画へ" /></a>
</p>

> **AIに身体を与えてみる\
> 物に心が芽生えるまで**

## これは何か

[LeRobot](https://github.com/huggingface/lerobot) のフォーク。3D プリントのアーム SO-101 の上で、ACT や
SmolVLA といったポリシーを**改造せずに**使い、その**下**に層を足している。

素の SO-101 は、サーボに目標位置を書いて、サーボの中の制御器がそこへ向かって力を出し続ける。物に阻まれても
力を緩めないので、ポテチは割れる。動物はこの仕事を脳でやっていない。脊髄の反射がバネのように受け流し、
小脳が負荷を先回りして打ち消す。それを真似た層を、ノート PC 1 台の上に置いた。

|                                                                          | 生物             | ここ                                                                                                               | 周期     |
| ------------------------------------------------------------------------ | ---------------- | ------------------------------------------------------------------------------------------------------------------ | -------- |
| ループを通らずに接触に答える                                             | 筋と組織         | 指先のシリコン指サック＋天然ゴム指サック                                                                           | —        |
| 当たったら受け流す                                                       | 脊髄反射         | Rust のデーモン、リアルタイムスレッド                                                                              | 400 Hz   |
| 大きな音に一瞬止まる                                                     | 脳幹（驚愕反射） | 同じデーモン、[耳のマイク 2 個](rust/cochlea/README.md)を読むスレッド                                              | 125 Hz   |
| 負荷を先回りして打ち消す                                                 | 小脳             | iGPU の Vulkan で、自分の誤差からオンライン学習                                                                    | 200 Hz   |
| 電池が減ると LED で知らせ、減りきると待機姿勢に戻って脱力する            | 視床下部（空腹） | 同じデーモンが、サーボの読む電源電圧から決める。[お腹と LED](rust/so101_impedance_ctrl/src/hypothalamus/README.md) | 1 Hz     |
| [ステレオカメラ](README_DETAILS.md#wrist-stereo)で見て、何をするか決める | 網膜＋大脳新皮質 | ACT・SmolVLA（無改造）                                                                                             | 約 30 Hz |
| 次に何をするかを、これまでの出来から選ぶ                                 | 大脳基底核       | **実装中。** 人がアームを止める口（`so101_stop`）まで。選ぶ所はまだ無い                                            | —        |
| できごとに感情の印を付け、強く覚えるものを決める                         | 扁桃体           | **設計中。** コードはまだ無く、今は人が収録中にキーで印を付ける                                                    | —        |
| 小脳が打ち消したものを大脳新皮質に伝え、眠るあいだは感覚の入り口を閉じる | 視床             | **要件定義中。** 設計もコードもまだ無い                                                                            | —        |

ポリシーは位置に加えて、関節ごとの硬さ（K）と粘り（D）も出す。どう作ってあるか、なぜそこに置いたか、
何を測って何が外れたかは [README_DETAILS.md](README_DETAILS.md) にある。

## アームを動かすまで

ここから、組み上がった SO-101 を、遠隔操作 → 収録 → 学習 → 学習したポリシーで動かす、まで進める。

**この手順を最初から最後まで通した機体は 1 台だけ**（ThinkPad X1 Carbon Gen 13：Core Ultra 7 258V、
Arc 140V iGPU、Ubuntu 26.04、7.4 V 電源。2026-09〜12）。ほかの機体で通るかは測っていない。詰まったら、
どの段で何が出たかを [issue](https://github.com/s-tory/monogokoro/issues) に書いてほしい。

コマンドはどれも、リポジトリの一番上で、`conda activate monogokoro` した端末で打つ前提で書いてある
（環境は 1 段目で作る）。

### 0. 要るもの

- **SO-101 のリーダーとフォロワー。** 組み立ては上流の [SO-101 のページ](https://huggingface.co/docs/lerobot/so101)。
  サーボは 5 V/7.4 V 版。12 V 版はここでは試していない。
- **電源：定電圧 5 V・6 A 以上・プラグ 5.5×2.1 mm センタープラス。** 付属の 5 V 4 A アダプタでは、
  このフォークの既定設定でサーボの電源が 833 ms 落ちて腕が下がる（329 秒に 1 回、2026-09-14）。6.2 A の
  アダプタ（`LTE36ES-S1-301`）に差し替えたら、同じ条件で 233 秒間ゼロになった。差すだけで済む。
  - **既定の硬さ（K）は 7.4 V で決めた。** サーボへの指令は電圧に対する割合なので、5 V では同じ K でも
    出る力が約 2/3 になる（導いた値）。5 V での手触りは確かめていない。柔らかく感じたらそのせい。
  - 7.4 V にするなら → [7.4 V の電源を作った](README_DETAILS.md#74-v-の電源を作った)。はんだ付けが要る。
- **Linux の PC。GPU のドライバが Linux カーネルの中（in-tree）にあるもの、つまり原則 Intel か AMD。**
  7 段目でリアルタイム（PREEMPT_RT）カーネルに入れ替えると、カーネルの外から差し込むドライバ（NVIDIA の
  DKMS）は読み込めない。この機体で実際に読み込めなかった。Intel（`xe`）は通った。AMD（`amdgpu`）は
  in-tree なので通るはずだが、ここでは試していない。小脳はこの GPU の上で回る。
- **カメラ。** 何台でも、何でもよい。この機体は手首に USB カメラ 2 台（InnoMaker U20CAM-1080P、640x360）。
  2 台以上つなぐなら番号ではなく `by-path` で指す（[AGENT_GUIDE §4.5](AGENT_GUIDE.md#4-so-101-end-to-end-cheat-sheet)）。
- **柔らかい指先**（任意）。グリッパの両方の爪に、肉厚 2 mm のシリコン指サックと、その上に天然ゴムの指サック。
  既定の硬さはこれを付けた状態で決めた。シリコンだけだと 2 週間で破れた
  （[詳細](README_DETAILS.md#指先のシリコンは-2-週間で破れた)）。

### 1. Python の環境を作る

Intel の GPU なら [`SETUP_XPU.md`](SETUP_XPU.md)（英語）の手順どおり。conda の環境 `monogokoro` ができる。
ほかの GPU なら [AGENT_GUIDE §4.1](AGENT_GUIDE.md#4-so-101-end-to-end-cheat-sheet)。どちらでも
`feetech` の追加依存（サーボの SDK）が要る。

**通った印：** `SETUP_XPU.md` の手順 6 が `True` を出す。`lerobot-find-port` が起動する。

### 2. ポートを決め、モータに番号を振り、較正する

**この段はデーモンより先にやる。** デーモンはフォロワーのシリアルポートを独り占めするので、動いている
あいだは較正できない。2 回目以降の較正は、先に `sudo systemctl stop so101-impedance`。

1. 各アームのポートを探す：`lerobot-find-port`。分かったら `ls -l /dev/serial/by-id/` で同じアダプタの
   `by-id` 名を控え、以降はそちらを使う。`/dev/ttyACM0` と `1` は差した順で入れ替わる（2026-09-25 に
   この機体で入れ替わった）。
2. モータに番号を振る（アームごとに一度だけ。手順は上流と同じで、モータを 1 個ずつつなぐよう促される）：

   ```bash
   lerobot-setup-motors --robot.type=so101_follower --robot.port=<フォロワーのポート>
   lerobot-setup-motors --teleop.type=so101_leader --teleop.port=<リーダーのポート>
   ```

3. 較正する。**フォロワーも素の `so101_follower` で較正する**（このフォークのロボット型には較正がまだ無い）。
   関節を可動域の真ん中に置いて ENTER、それから全関節を端から端まで動かす。`wrist_roll` は止まるところまで
   両方向に回す（止まらなければ 1 周）。`--robot.id` は以降ずっと同じ名前を使う：

   ```bash
   lerobot-calibrate --robot.type=so101_follower --robot.port=<フォロワーのポート> --robot.id=my_follower
   lerobot-calibrate --teleop.type=so101_leader --teleop.port=<リーダーのポート> --teleop.id=my_leader
   ```

4. フォロワーの較正ファイルを、このフォークのロボット型の場所へコピーする：

   ```bash
   C=~/.cache/huggingface/lerobot/calibration/robots
   mkdir -p $C/so101_impedance_follower
   cp $C/so_follower/my_follower.json $C/so101_impedance_follower/my_follower.json
   ```

**通った印：** `$C/so101_impedance_follower/my_follower.json` がある。忘れても、6 段目で接続したときに
このコマンドをそのまま出して止まる。

### 3. デーモンをビルドする

反射と小脳は Python ではなく Rust のデーモンで、別にビルドする。要るもの：Rust（`cargo`）、シェーダの
コンパイラ `glslc`、Vulkan のドライバ。Ubuntu なら：

```bash
sudo apt install glslc mesa-vulkan-drivers
sudo usermod -aG dialout $USER        # シリアルポートを開く権限。入れ直したらログインし直す
cd rust/so101_impedance_ctrl && cargo build --release && cd -
```

**通った印：** `rust/so101_impedance_ctrl/target/release/so101_impedance_ctrl` ができる。

### 4. systemd ユニットを自分の機体に合わせて入れる

デーモンは systemd のユニットとして動かす。ユニットがリアルタイムの権限を渡すので、再ビルドしても
権限が消えない。[`so101-impedance.service`](rust/so101_impedance_ctrl/so101-impedance.service) は
**この機体の値が書いてあるので、そのままでは動かない。** コピーして書き換える：

```bash
cp rust/so101_impedance_ctrl/so101-impedance.service /tmp/so101-impedance.service
```

書き換える所：

| 何                           | どこ                                                  | 何にする                                                                  |
| ---------------------------- | ----------------------------------------------------- | ------------------------------------------------------------------------- |
| ユーザー                     | `User=`                                               | 自分のユーザー名                                                          |
| リポジトリの場所             | `/home/s-tory/git/monogokoro` と書いてある全部        | 自分が clone した場所                                                     |
| フォロワーのポート           | `--port`（`ExecStart=` と `ExecStopPost=` の 2 か所） | 2 段目で控えた `/dev/serial/by-id/...`                                    |
| アダプタが抜けたら止める設定 | `BindsTo=` と `After=`                                | `systemd-escape -p --suffix=device /dev/serial/by-id/...` の出力          |
| 小脳の重みの保存先           | `--cerebellum-weights` と `EnvironmentFile=` のパス   | 自分のホーム。ディレクトリは作っておく（`mkdir -p ~/.local/share/so101`） |

そのままでいい所と、その理由：

- `--cpu-core 3` と `--cerebellum-cpu-core 1`：CPU コアを指すだけ。7 段目でコアを隔離するまでは、ただの
  固定先。コアが 4 個未満の PC なら書き換える。
- `--joint-pwm-max ...,40`：グリッパが閉じる側の力の上限。ポテチを割らない値を探している途中の**試し値**。
- `SO101_SUPERPOSE_ARGS`：目標の急な飛びをならす設定。閾値は**この機体の 48 本の実演**から取ったので、
  ほかの機体では取り直しが要る（取り直し方はユニットのコメント）。切るなら `EnvironmentFile=` のファイルに
  `SO101_SUPERPOSE_ARGS=` と空で書く。

入れる：

```bash
sudo install -m 0644 /tmp/so101-impedance.service /etc/systemd/system/
sudo systemctl daemon-reload
```

起動時には自動で立ち上がらない。わざとそうしてある。

### 5. 起動して、手で動かして確かめる

**アームが見えているときだけ起動する。** 止めると全関節が脱力して腕が落ちるので、止める前に腕を畳むか
手で支える。

```bash
sudo systemctl start so101-impedance
journalctl -u so101-impedance -f
```

**通った印**（ログの行）：

- `control loop: pinned to CPU core 3`
- `cerebellum running on ...`：小脳が GPU で動いている。代わりに `cerebellum unavailable` が出たら、小脳なしの
  反射だけで動いている。そのままだと手首（`wrist_flex`）が押し上げられたまま戻らない
  （既定の K=1.3 は小脳ありで決めた値、2026-09-17）。直すか、`config_so101_impedance_follower.py` の
  `default_k` で wrist_flex を 2.0 に上げる。
- `control loop: failed to set SCHED_FIFO ...` の WARN は、7 段目まではこれでいい。

別の端末で、テレメトリを見る：

```bash
python examples/check_so101_impedance.py --shm-name so101_impedance
```

このモードは何も書き込まないので、アームは脱力したまま。手で関節を 1 つずつ動かして、表の位置が
ついてくること、通信エラーが増えないことを見る。止めるのは Ctrl-C。

### 6. 遠隔操作（teleop）

リーダーを手で動かすと、フォロワーが追う。リーダーはトルクを切った位置センサで、力は返ってこない。

```bash
lerobot-teleoperate \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --teleop.type=so101_leader --teleop.port=<リーダーの by-id> --teleop.id=my_leader \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <左カメラの by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <右カメラの by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --display_data=true
```

**通った印：** 起動直後、フォロワーがリーダーの姿勢へ**ゆっくり**寄っていき（毎秒 10° まで。離れていれば
数秒かかる）、追いついたらそのまま追う。押すと受け流して、離すと戻る。
カメラが 1 台なら `wrist_right` の行を消す。無いなら `--robot.cameras` ごと消してよい。by-path は `ls -l /dev/v4l/by-path/` で見る。

### 7. リアルタイムカーネル（後回しにできる）

ここまではリアルタイム無しでも動く。デーモンが優先度を取れずに警告を出すだけ。ただ、この機体の測定と
収録はすべてリアルタイムカーネルの上でやった。リアルタイム無しで手触りや収録がどう変わるかは測っていない。
だから収録の前に入れるのをすすめる。

手順は [`PREEMPT_RT.md`](rust/so101_impedance_ctrl/PREEMPT_RT.md)（英語）：リアルタイムカーネルを入れ、
起動パラメータで CPU コアを 1 つ隔離する。**`isolcpus`・`nohz_full`・`rcu_nocbs` の 3 つだけを書くと、この機体は起動の約 6 秒後に固まった**
（コア 2 で）。デバイスの割り込みも追い出す書き方があの手順にある。0 段目のとおり、GPU のドライバが in-tree でないと、
このカーネルでは GPU が使えない。

**通った印：** デーモンのログに `control loop: acquired SCHED_FIFO priority 99`。

### 8. 収録する

```bash
lerobot-record \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --teleop.type=so101_leader --teleop.port=<リーダーの by-id> --teleop.id=my_leader \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <左カメラの by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <右カメラの by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --dataset.repo_id=<名前>/my_task --dataset.single_task="<タスクを 1 文で>" \
  --dataset.num_episodes=50 --dataset.episode_time_s=120 --dataset.reset_time_s=15 \
  --dataset.push_to_hub=false --display_data=true
```

- エピソードは、どうだったかを言うキーで終える：`g`＝うまくいった、`b`＝危なかったが立て直した、
  `x`＝諦めた、`n` か →＝普通。`r` か ←＝撮り直し、`q` か Esc＝終わり。意味と理由は
  [AGENT_GUIDE §5.5](AGENT_GUIDE.md#55-end-every-episode-on-a-key-that-says-how-it-went)。
- **保存先の名前には日時が付く**：`~/.cache/huggingface/lerobot/<名前>/my_task_20260925_103910` の形。
  学習ではこの付いた名前を使う。
- 何本、どう集めるかは [AGENT_GUIDE §5](AGENT_GUIDE.md#5-data-collection-tips-beginner--reliable-policy)。
  この機体では、ポテチを 1 枚つまんで皿に置くのを 50 本、計 28.6 分撮った（2026-09-25）。

記録される列は、関節の位置のほかに、電流、サーボへの指令、小脳の取り分、電源電圧（状態 26 列）と、
関節ごとの K と D（行動 20 列）。テレオペで録った K と D は設定の既定値がそのまま入る
（[理由と限界](README_DETAILS.md#デモンストレーションは下層のラベルを与えない)）。

### 9. 学習する

iGPU で学習するときは**デーモンを止める**（`sudo systemctl stop so101-impedance`）。小脳と学習が
同じ GPU の 1 本のキューを取り合う。

```bash
lerobot-train \
  --dataset.repo_id=<名前>/my_task_<日時> \
  --policy.type=act --policy.device=xpu --policy.push_to_hub=false \
  --batch_size=8 --steps=<5 エポック分> --save_freq=<1 エポック分> \
  --output_dir=outputs/train/act_my_task
```

`xpu` は Intel の GPU のこと。AMD の GPU で学習したことは、ここでは無い。

- **ステップ数は数えて決める。** 1 エポック ＝ 総フレーム数 ÷ batch。総フレーム数はデータセットの
  `meta/info.json` の `total_frames`。この機体の 50 本は 51564 フレーム、`x` を付けた 2 本を
  `--dataset.drop_salience='["x"]'` で落として 50146、batch 8 で 1 エポック 6269 step、5 エポックで
  31345 step にした。何エポックがいいかは [AGENT_GUIDE §7](AGENT_GUIDE.md#7-how-long-should-i-train)。
- **かかる時間：** この機体の iGPU で 1 step 1.56 秒（batch 8、200 step で測定、2026-09-25）。31345 step なら
  約 13.6 時間（掛け算）。
- **iGPU のメモリ：** ACT は batch 8 で約 3 GiB（`0.29·B + 0.6 GiB`、2 カメラ 640x360、2026-09-07）。
  大きいポリシーを iGPU で回すなら、学習のメモリ不足はデスクトップごと落とす。防ぎ方は
  [`SETUP_XPU.md`](SETUP_XPU.md) の OOM の節。

**通った印：** `outputs/train/act_my_task/checkpoints/` にエポックごとのチェックポイントが増える。

### 10. 学習したポリシーで動かす

デーモンを起動し直してから：

```bash
lerobot-rollout --strategy.type=episodic \
  --robot.type=so101_impedance_follower --robot.shm_name=so101_impedance --robot.id=my_follower \
  --robot.cameras="{ wrist_left:  {type: opencv, index_or_path: <左カメラの by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG},
                    wrist_right: {type: opencv, index_or_path: <右カメラの by-path>, width: 640, height: 360, fps: 30, fourcc: MJPG}}" \
  --policy.path=outputs/train/act_my_task/checkpoints/<ステップ>/pretrained_model \
  --dataset.repo_id=<名前>/rollout_my_task --dataset.single_task="<学習と同じ 1 文>" \
  --dataset.num_episodes=5 --dataset.episode_time_s=120 --dataset.reset_time_s=20 \
  --dataset.push_to_hub=false --display_data=true
```

- カメラの名前と設定は収録のときと同じにする。ポリシーはその名前で画像を受け取る。
- データセット名は `rollout_` で始める（`eval_` は弾かれる）。
- **キーボードが使える端末で起動する。** 収録と同じキー（g/b/x/→）で 1 本ずつ判定を付け、それが成績になる。

**この機体での結果：** 同じ ACT のチェックポイント（5 エポック）が、2026-09-28 には 5 本中 3 本でポテチを
皿まで運び、2026-12-09 には 4 本とも失敗した。何が違ったのかはまだ分けられていない。2026-09-28 の主な失敗は、
ポテチを割ることだった。

### SmolVLA を使うなら

ACT の代わりに SmolVLA も、この機体の実機で動いた（2026-12-08）。ACT と違う所だけ書く。

- 学習は事前学習済みの `--policy.path=lerobot/smolvla_base` から始める（`--policy.type` は書かない。初回に
  約 900 MB を落とす）。
- smolvla_base はカメラを `camera1`、`camera2` という名前で受け取るので、学習にも実機にも名前の付け替えを付ける：
  `--rename_map='{"observation.images.wrist_left":"observation.images.camera1","observation.images.wrist_right":"observation.images.camera2"}'`。**実機でも省けない。** rollout はチェックポイントに保存された付け替えを、このフラグの値で上書きする。
- この機体では batch 64、20000 step。XPU のメモリは batch 64 で約 14.6 GiB、速さは 1 秒 8.4 サンプルで、
  20000 step は約 42 時間（掛け算、2026-12-01）。
- 推論 1 回が約 200 ms かかり（ACT は 33〜57 ms）、デーモンの見張り（75 ms）より長い。そのあいだはフォロワーの
  `hold_last_action_ms`（既定 500 ms）が直前の指令を持ち続ける。既定のままでいい。
- **結果：** 20000 step のチェックポイントで、同期推論が 5 本中 0 本、`--inference.type=rtc`（非同期＋
  リアルタイムチャンキング）が 5 本中 1 本、ポテチを皿まで運んだ。どちらも 3 本は割った（2026-12-08）。

## 既知の制限

本文は [README_DETAILS.md](README_DETAILS.md#既知の制限) にある。

- [橋核の文脈チャネルは実機で未検証](README_DETAILS.md#橋核の文脈チャネルは実機で未検証)
- [小脳の垂れ下がりは取り直した](README_DETAILS.md#小脳の垂れ下がりは取り直した)
- [フィードフォワードは減衰した](README_DETAILS.md#フィードフォワードは減衰した)
- [指先のシリコンは 2 週間で破れた](README_DETAILS.md#指先のシリコンは-2-週間で破れた)
- [学習できる内容は苔状線維で決まる](README_DETAILS.md#学習できる内容は苔状線維で決まる)
- [デモンストレーションは下層のラベルを与えない](README_DETAILS.md#デモンストレーションは下層のラベルを与えない)
- [付属の電源では既定設定でレールが落ちる](README_DETAILS.md#付属の電源では既定設定でレールが落ちる)
- [通信エラーの正体は電源だった](README_DETAILS.md#通信エラーの正体は電源だった)
- [電源を替えても崩壊は全部は消えない](README_DETAILS.md#電源を替えても崩壊は全部は消えない)
- [単発の bit0 は 5 V では残り、7.4 V で消えた](README_DETAILS.md#単発の-bit0-は-5-v-では残り74-v-で消えた)
- [対話型キャリブレーションは未実装](README_DETAILS.md#対話型キャリブレーションは未実装)
- [iGPU の学習 OOM はデスクトップを落とす](README_DETAILS.md#igpu-の学習-oom-はデスクトップを落とす)
- サーボへの指令は力ではなく PWM のデューティ。STS3215 にはホストから流せるトルクの指令が無い。

## 上流

ここに書いたもの以外は、上流の LeRobot のまま。他のロボット、ポリシー、データセット、スクリプトも動く。
上流の [ドキュメント](https://huggingface.co/docs/lerobot) がそのまま使える。LeRobot 一般の使い方
（ポリシーの選び方、学習の長さ、シミュレーションでの評価）は [`AGENT_GUIDE.md`](AGENT_GUIDE.md)（英語）。

```bibtex
@misc{cadene2024lerobot,
    author = {Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascale, Caroline and Choghari, Jade and Moss, Jess and Wolf, Thomas},
    title = {LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
    howpublished = "\url{https://github.com/huggingface/lerobot}",
    year = {2024}
}
```

上流と同じく Apache 2.0。[LICENSE](LICENSE) を参照。
