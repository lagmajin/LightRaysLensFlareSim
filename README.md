# LUMA｜レンズフレア・光芒・ボケのシミュレーション
[光学応答の事前計算と動画の速度・誤差](docs/optical-path.md) · [追跡時刻を自動配分する適応LOD](docs/temporal-lod.md)

光源が動く数秒間の映像で、絞りの光芒やレンズ内の反射がどう変わるかを調べるプロジェクトです。

**[全150フレームの反射を追跡する高速モード](docs/bundle.md)**　光線束のSIMD処理、波長ごとの瞳の分割、480係数のニューラル補正を比較。先読み枚数を制限する描画にも対応。 [AVX2と実験版AVX-512の比較](docs/avx512.md)

**新作（各5秒）**　[夏の木漏れ日](examples/Forest.mp4) · [雨上がりの路地](examples/Tokyo.mp4) · [生成背景の撮影方法とHDR高速化の実測](docs/fast.md)

[光学計算の削減と精度検証](docs/math.md) · [連続フレームの高速化と近似の限界](docs/transport.md) · [許容損失から計算範囲を決める証明](docs/loss.md) · [多重解像度合成と誤差配分](docs/pyramid.md)
[ウェーブレット・DCT・動き補償の比較](docs/ghost-modes.md) · [関数合成と反射・散乱の高速再調整](docs/fusion.md) · [応答の圧縮と動画出力の高速化](docs/compact.md) · [SIMDと小規模ニューラル近似](docs/simd.md) · [三次補間・ニューラル残差・AVX2](docs/residual.md)

[![ベネチアの運河と逆光](examples/venice.jpg)](examples/Venice.mp4)

**[ベネチアのパン映像（5秒）](examples/Venice.mp4) · [左右比較（左が元の投影、右が合成）](examples/Venice-AB.mp4)**

[Poly Haven の San Giuseppe Bridge](https://polyhaven.com/a/san_giuseppe_bridge)（CC0）を使い、仮想カメラを回転させました。太陽の方向はHDR画像の最も明るい地点から求めています。元のパノラマは静止画で、反射の強さとレンズの画角は作例向けに調整しています。

[反射防止膜の比較動画](examples/Venice-Film.mp4) では、同じ光源で左に未コート、右に100 nmの単層膜を表示します。[計算方法と波長別の反射率](docs/optics.md#単層反射防止膜の比較実験)

**[HDR面光源版](examples/Venice-Clear.mp4) · [点光源との比較](examples/Venice-Solar-AB.mp4) · [追加文献5本と露光実験](docs/solar.md)**

**[汚れと傷の4分割比較](examples/Venice-Wear.mp4)** · [ブラウザとHDR版の調整方法](docs/guide.md#レンズ表面の汚れと傷)

[指紋・油膜・水滴・結露・コーティング剥離の比較動画](examples/Venice-Surface.mp4) · [設定と組み合わせ例](docs/guide.md#指紋油膜水滴結露コーティング剥離)

## 試す

リポジトリ直下で次のコマンドを実行し、ブラウザで [LUMA](http://127.0.0.1:8000/) を開いて光源をドラッグします。

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

| 目的 | 実装 | 計算内容 |
|---|---|---|
| 光の見た目や動きを調整する | [ブラウザ版](studio.js)・[動画出力](render.py) | Canvasによる近似、時間方向の積分 |
| 運河のショットを再現する | [canal.py](canal.py) | HDR投影、回折、反射像の補間 |
| 実写に重ねる | [daylight.py](daylight.py) | 反射点の追跡、絞り回折、CPU並列合成 |
| ゴーストの形と計算コストを調べる | [lens.py](lens.py)・[事前計算](bake_ghosts.py) | 球面6面のうち2回反射する15経路を追跡 |

ブラウザ版とPythonの光学計算は別の実装です。[操作・再現ガイド](docs/guide.md)に素材の取得、設定、動画出力、ベンチマークの手順をまとめました。

## 研究ノート

![絞り羽根6枚・7枚・8枚に対する光芒の本数](examples/Apertures.png)

- [論文と光学モデル、精度・速度の検証](docs/optics.md)では、本文を確認できた論文と公開実装を分けて記載しています。
- [花の4分割比較動画](examples/Triplet-Study.mp4)では、下段の左が全コマ計算、右が4コマ間隔の線形補間です。右上は比較用にゴーストだけを400倍にしています。[基準光量版](examples/Triplet-Unit.mp4)もあります。素材は[MDNのCC0動画](https://github.com/mdn/interactive-examples/tree/main/live-examples/media/cc0-videos)です。
- 花の軌道では150コマ中39コマを計算した場合、反射像の相対RMS誤差は1.41%でした。時間差分の相対誤差は77.64%なので、試写では補間、本番では全コマ計算を推奨します。この数値は運河の映像には適用できません。

## 開発と検証

Python 3.12、Chromium、FFmpeg（libx264）を使ったLinux環境で検証しています。Chromiumは実行ファイル名を `chromium` としてPATHに通してください。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-daylight.txt playwright
python -m unittest test_daylight test_lens test_exposure test_sunlight test_wear
python benchmark_lens.py
```

光学計算はCPUで実行します。NVENCは動画圧縮のみのオプションで、この環境ではGPU実機での動作を確認できていません。実レンズとの校正、Sapphireとの同条件比較、HDR動画出力は未実施です。


## 作例の整理

[リポジトリの作業ルール](AGENTS.md)に従い、検証後は不要な画像・動画と中間キャッシュを削除します。研究結果は数値と再現手順を残します。

## 太陽の光芒だけを比較する

[入力HDRの準備](docs/guide.md)の後、次のコマンドで5秒の左右比較を作成する。左は太陽の投影、右は同じ太陽に絞り回折を加えたもの。ゴーストと散乱ハローは両側とも無効。比較なしで仕上げる場合は `--compare` を外す。

```sh
python starburst.py /tmp/bridge.hdr star.mp4 --compare --blades 8 --fstop 16 --rotation 12 --pitch 3
```

正多角形の絞りでは偶数枚なら羽根と同数、奇数枚なら倍の光芒が伸びる。rotation は度、pitch は画素ピッチ（µm）。400〜720 nm の回折強度を波長ごとに計算し、投影した太陽の面積と露光中の動きを反映する。画面内の明るさは両側とも同じ露出に固定し、F値は回折の広がりに使う。有限サイズの回折像の端が急に切れないよう、外周の半径96〜128画素を余弦で減衰させ、各色の積分値を1に戻す。点像の近似なので実レンズ固有の収差は含まない。

### 光芒と空の明るさをなじませる

```sh
python starburst.py /tmp/bridge.hdr sun.mp4 --natural
python starburst.py /tmp/bridge.hdr sun-ab.mp4 --natural --compare
```

`--natural` は7枚羽根、F16、画素ピッチ7 µmの作例。比較では左右の露出・散乱と表示曲線をそろえ、右だけに絞り回折を入れる。従来版とは階調も変わる。HDRの太陽を4点の時刻で投影し、波長別の回折を重ねる。光源の移動に合わせて7か所で鏡筒のケラレを含む回折像を作り、強度を時間方向に線形補間する。各色の積分を1に正規化するため、ケラレは光芒の形に作用する。周辺減光は含まない。

- `--curvature .16` は羽根の縁の曲がりを放物線で近似する。0で直線。
- `--tolerance .85` は羽根ごとの角度、位置、曲率の微差を制御する。乱数シードは固定で、フレームごとに形状を変えない。
- `--scatter .045` は太陽の光量の4.5%を広い散乱光へ回す。明部をなだらかに圧縮し、暗部を持ち上げる。

以上3つは0〜1の作例用パラメータ。特定の実レンズの測定値ではない。光源はHDRパノラマから抽出した太陽に限定される。

## 水辺の街灯と光芒

[夜景の背景素材](examples/Promenade.png) は横浜の水辺をイメージして生成した架空の風景。街灯の位置と見かけの発光量を手動で設定した。この背景から仮想カメラの向きを変え、5秒間、1280×720、30 fpsの動画を作る。水面や木の葉の動きは含まない。

```sh
python promenade.py .artifacts/night --blades 8 --rotation 13 --gain 1
```

- PromenadePlate.mp4 は追加の光芒なし。元絵の電球と周囲のにじみは残る。
- PromenadeNight.mp4 は光芒を追加した仕上がり。
- PromenadeCompare.mp4 は左が素材、右が仕上がり。

各光源を背景と同じ射影で追い、露光中の4時刻で曲線羽根の回折像を合成する。回折の方向はレンズに固定。電球の発光部の広がりを光源ごとにガウス分布で近似し、光量の5%を散乱に割り当てた。元絵は飽和した8 bit画像なので発光量は演出用の推定値。出力済みファイルを上書きしないため、別設定の試写では出力先を変更する。

### 手持ちの夜景動画で光芒を試す

```sh
python night_video.py input.mp4 output.mp4 --compare side.mp4 --blades 8 --gain 1
python benchmark_night.py .artifacts/night/PromenadePlate.mp4
```

[動画処理](night_video.py)は入力映像だけから小さく明るい領域を最大64個抽出し、輝度で重み付けした重心を速度予測と組み合わせて追う。細長い照明の寄与を弱め、周辺の色とコントラストから光芒の色と強さを推定する。しきい値は `--threshold 236` が既定。下げると暗い点も拾う。追跡継続時は開始時より弱い光も許し、光量と色を平滑化する。途中から現れる光は4フレームかけて立ち上げ、検出が途切れたら残像を防ぐため即座に消す。大きな画面変化では履歴をリセットする。

入力は偶数幅・偶数高さの固定フレームレートのSDR動画を想定。出力は音声なしH.264。回折像は720pを基準とした固定画素サイズ。光源の種類は識別しないので看板や反射にも反応し、激しい動きや一時的な暗転で追跡が切れる場合がある。すでに強い光芒が焼き込まれた素材では重複する。

[追跡の測定](docs/results/night.json)では、生成した遊歩道の動画で主な街灯2個の手動位置から6画素未満にある最寄りの追跡点を評価した。両方とも150枚すべてで検出し、平均距離は1.64画素と1.34画素。光量の隣接変化の最大値は平均光量比で2.4%と5.5%。光量は平滑化後の推定値。実写での精度や画面全体の誤検出率は未検証。

### 夜景の光芒とカメラ内反射

```sh
make ray_bundle.so
python night_video.py input.mp4 lens.mp4 --style six --gain 2 --ghost 1 --veil .65 --compare ab.mp4
```

`--style` は十字の `cross`、6本の `six`、9枚絞りで細い18本の `fine`、青い水平光を重ねる `scope` から選ぶ。既定の `custom` では `--blades` が有効。絞りの角度は `--rotation`（度）で変えられる。水平光はセンサーの横方向に固定した演出。

光芒は `--gain`、二重反射は `--ghost`、暗部を持ち上げる迷光は `--veil` で個別に調整する。後者2つは既定でゼロ。夜景処理で ray_bundle.so が必要なのは二重反射を使う場合だけ。[方式とパン時の測定](docs/night-optics.md)

街灯の発光面の幅を光芒に反映するには `--finite` を加える。控えめな作例は `--style six --finite --rotation 7 --gain .85 --ghost .055 --veil .07`。既定では従来の点光源モデルを使う。

### 実写HDRの夜景と位置による収差

[光学モデルと4場面の再現手順](docs/night-hdr.md)に素材入手先、比較条件、精度測定をまとめた。HDRパノラマではシャッターが開いている間の光を積算してから、画面上の位置に応じた回折と収差を適用する。比較版は左が同じ光量を同心円状に平均した像、右が絞りによる光芒。

```sh
python night_hdr.py vignaioli_night_2k.hdr plaza.mp4 --compare plaza-ab.mp4 \
  --blades 7 --rotation 2 --fstop 9 --scatter .007 --field 9 --samples 8
python night_video.py input.mp4 output.mp4 --field 5 --finite --blades 7 --rotation 2
```

どちらも `--field 3`、`--field 5`、`--field 9` で縦横の格子数を指定できる。初回に格子点ごとの回折像を計算する。通常の動画では入力の明部から光源を推定する。省略時は従来の位置によらない回折像を使う。

### 広場を横切る視差と肉眼の順応

```sh
python plaza_walk.py .artifacts/hdri/vignaioli_night_2k.hdr eye.mp4 --compare walk-ab.mp4
```

[広場専用の横移動デモ](docs/night-hdr.md#広場での横移動)は左に固定露出のカメラ、右に眼内散乱と明暗順応の近似を表示する。単独出力は右側の映像。通常の動画処理には影響しない。

同じコマンドに `--visual` を加えると、瞳孔の応答、局所的な順応、短い残像を加えた映像を出力する。比較版では左に全体の明暗順応だけを適用した従来の肉眼モデル、右に新しいモデルを表示する。

### 夜景の玉ボケとピント送り

```sh
make bokeh.so
python rack_focus.py .artifacts/hdri/zwinger_night_2k.hdr rack.mp4 --fstop 1.2 --blades 0 --clip .62
```

手前の柱から宮殿の照明へ5秒でピントを送る。[Bokeh研究ノート](docs/bokeh.md)に円形・多角形絞り、画面端の猫の目、遮蔽の扱いと分割数の比較をまとめた。

### 収差を含む前ボケと後ボケ

```sh
make native
python festoon.py .artifacts/hdri/vignaioli_night_2k.hdr lamps.mp4 --rays 4096
python rack_focus.py .artifacts/hdri/zwinger_night_2k.hdr rim.mp4 --spherical -850 --axial 90
python bokeh_chart.py chart.png
```

[収差の研究ノート](docs/bokeh.md)に球面収差、軸上色収差、玉ねぎボケのパラメータと波動光学との比較をまとめた。[電球の作例](festoon.py)は手前に半透明のガラス、奥に実写の夜景HDRを置く。チャートは Pillow と Noto Sans CJK、波動光学の検算は SciPy を追加で使う。

電球の作例で点光源の輪郭を保ちつつ試写を速くするには、次のように明暗でサンプル数を分ける。

```sh
python festoon.py .artifacts/hdri/vignaioli_night_2k.hdr preview.mp4 \
  --rays 16384 --base-rays 1024 --threshold .4 --threads 3
```

`--base-rays` を外すと全域で同じ光線数を使う。口径食で遮られた分だけ光量も落とす場合は `--vignette` を付ける。[全450枚での検証](docs/bokeh.md#明暗分割の実測)と[65,536光線での再検証](docs/bokeh.md#明部の光線数を変えた再検証)を参照。
