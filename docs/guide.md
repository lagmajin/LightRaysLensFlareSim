# LUMA 操作・再現ガイド

[概要へ戻る](../README.md) · [研究ノート](optics.md)

すべてのコマンドはリポジトリ直下から実行します。

## ブラウザ版

`python3 -m http.server 8000 --bind 127.0.0.1` で起動。ブラウザでポート8000を開き、光源の基準位置をドラッグします。4秒間のループを再生したり、スライダーで1コマずつ確認できます。再生時は端末性能に応じてコマを飛ばします。

## 動画出力

Python 3、Playwright、Chromium、FFmpeg（libx264）が必要です。「設定保存」で得たJSONを指定します。背景画像はJSONに含まれないので同じファイルを指定してください。

```sh
python3 render.py shot.mp4 --settings luma.json --background plate.jpg --frames frames
```

各オプションは省略可能。出力先には未使用のファイル名とディレクトリ名を指定します。1920×1080、30fps、120枚。PNG連番は圧縮前の合成結果です。固定シードで生成したボケと光芒を周期関数で動かし、ループ直後のフレームと先頭のPNGが一致するか検査します。背景は静止画で、ボケは奥行きを模した加算合成です。HDRや実レンズの光線追跡には対応していません。

## モーションブラー

標準は開角180°（30fpsで露光時間1/60秒）、8サンプルです。タイムラインでコマを選び「このコマをレンダー」を押すと、そのコマの前後を含む露光結果を確認してPNG保存できます。操作を再開すると簡易表示に戻ります。開角とサンプル数は設定JSONにも保存されます。

```sh
python3 render.py motion.mp4 --shutter 180 --samples 8
python3 render.py instant.mp4 --shutter 0
python3 -m unittest test_exposure
```

コマンドラインの指定が設定JSONに優先します。開角は0〜360°、サンプル数は1〜128の整数です。0°または1サンプルなら従来の瞬間描画です。時間方向の積分では各コマを中心に露光区間を等分し、各区間の中点で描画します。各時刻の8ビットsRGB合成結果をリニア光に変換して平均し、sRGBに戻します。合成段階で白飛びした光は復元できません。

## 屋外実写の合成（独立したCLI）

Python 3.12 と FFmpeg（libx264）を使います。下記は [MDN の CC0 動画](https://github.com/mdn/interactive-examples/tree/main/live-examples/media/cc0-videos) を使った5秒の作例です。

```sh
python -m pip install -r requirements-daylight.txt
curl -fL https://raw.githubusercontent.com/mdn/interactive-examples/main/live-examples/media/cc0-videos/flower.mp4 -o /tmp/flower.mp4
echo '0cd83d944a6ca7822b4a8306cecc60a36e859b041f6702c6a1ad9ead78924451  /tmp/flower.mp4' | sha256sum -c -
python daylight.py /tmp/flower.mp4 Bloom.mp4
```

入力は偶数幅・偶数高の固定フレームレートのSDR動画です。出力は同じ解像度・フレームレートの無音MP4です。左上を原点として幅と高さを1とし、仮想逆光の開始位置を `--x 0.095 --y 0.02`、強度を `--light 1`、水滴の反射を探す中心を `--glint 0.313 0.637` で指定します。反射位置は小領域内の白い画素の重心で、輝度に応じて減衰します。大きく移動する物体の追跡には対応していません。

7枚羽根の開口をフーリエ変換し、400〜720nmの33波長で回折像を作ります。逆光の移動・光量、ゴーストの位置、粒子は演出用です。輝度合成はsRGB近似のリニア空間で行います。ブラウザ版のシャッター設定はこのCLIには適用されません。

### 絞り回折の指定

```sh
python daylight.py /tmp/flower.mp4 Optics.mp4 --blades 7 --fstop 11 --pitch 4 --rotation 12
python -m unittest test_daylight
```

画素ピッチは出力画素に換算したµm、回転は度です。等面積円の直径を基準に正多角形の瞳を作り、遠方回折の強度を波長ごとに計算します。FFTの1サンプルは波長×F値×瞳直径の格子数÷FFT幅÷画素ピッチに相当する画素数です。1画素を4×4分割して積分し、257×257画素内の光量を色ごとに正規化します。露光は一定と仮定し、F値は回折の広がりだけに使います。

実写の撮影データは不明で、初期値は仮定です。瞳の収差、実測の分光感度、マクロ撮影時の実効F値の自動補正、空気中の散乱は含みません。逆光は有限サイズの近似光源、水滴は点光源です。元の撮影時の回折は除去していません。

### 並列処理と速度の確認

```sh
python daylight.py /tmp/flower.mp4 parallel.mp4 --workers 4
python benchmark.py /tmp/flower.mp4 --workers 1 2 4 --repeat 3
python daylight.py /tmp/flower.mp4 gpu.mp4 --encoder nvenc
```

実写CLIは利用可能なCPUとLinuxのcgroup v2の上限から既定の並列数を決めます（最大4）。追跡は入力順、光学合成はスレッド並列、書き込みは入力順です。処理待ちを含めて最大で並列数＋1コマを投入します。高解像度でメモリが不足する場合は並列数を減らしてください。OpenCVの内部並列は1に固定します。

ベンチマークはPython 3.11以上で実行します。起動・回折計算・動画の読み書きまで含む経過時間の中央値を表示し、同一環境でのCPU出力のSHA-256が一致しない場合は失敗します。性能変更の前後には同じ入力、同じFFmpeg、同じ並列数で測定してください。

GPUはNVIDIAのNVENC対応環境でH.264圧縮のみ選択できます。起動時に試験エンコードし、使用できないときは出力前に停止します。光学合成はCPUです。NVENCのCQ値とlibx264のCRF値は同一画質を保証しません。既定はlibx264です。

## 研究用の二重反射パス

[光学モデル、論文調査と検証結果](optics.md) も参照してください。実写CLIのオプション機能です。既存のプリセットは従来どおり使えます。

```sh
# 960×540、150コマの flower.mp4 用。まずは粗い試写。
python bake_ghosts.py /tmp/ghost-preview --count 65536 --bands 9 --stride 8 --workers 4
python daylight.py /tmp/flower.mp4 preview.mp4 --ghost-cache /tmp/ghost-preview --ghost-interpolation cubic --ghost-gain 400

# 全コマの基準像を計算し、間引き誤差を評価する。CPUでは長時間かかる。
python bake_ghosts.py /tmp/ghost-reference --workers 4
python evaluate_lens.py /tmp/ghost-reference
python daylight.py /tmp/flower.mp4 reference.mp4 --ghost-cache /tmp/ghost-reference
python -m unittest test_lens test_daylight
```

- bake_ghosts.py は逆光の軌道とレンズだけを使い、背景動画は読みません。別素材では `--width --height --frames` を合わせ、`--x --y --blades --rotation --fstop` は描画時も同じ値にします。既存キャッシュと一致しない入力は拒否します。
- キャッシュはリニアRGB、float32。960×540×150で約933 MB。空のフォルダで開始し、同じ設定で中断後の再開もできます。レンズの処方やコードを変更したら別フォルダを指定してください。複数の書き込みプロセスで同じ出力先を共有しないでください。
- `--stride` を大きくすると事前計算の対象が減ります。最後のコマは常に含みます。合成時は存在するキーを読み取ります。全コマのキャッシュから一部だけ試すには `--ghost-stride 4` のように指定します。両端を含む必要なキーが存在することを確認してください。
- `--ghost-interpolation linear` が標準です。前後の傾きも使う `cubic` は端点間の範囲にRGBを制限します。実測結果は光源の動きや絞りに依存します。激しい移動や急な遮蔽のあるショットには全コマを推奨します。
- `--ghost-gain 1` が光量比の基準です。400はSDRで比較しやすくするための演出です。キャッシュを指定すると、従来の手置きゴーストは描かれません。ほかの演出（玉ボケやベール等）は残ります。

## 運河のパン撮影サンプル

[Poly Haven / San Giuseppe Bridge](https://polyhaven.com/a/san_giuseppe_bridge)（CC0）のHDRパノラマをthree.jsのサンプルから取得し、仮想カメラでパンします。

```sh
curl -fL https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/textures/equirectangular/san_giuseppe_bridge_2k.hdr -o /tmp/bridge.hdr
echo "2275cdd6a5f6ed26056273c08d7d4b6fc392164593137e6f25deea8170ca7c2b  /tmp/bridge.hdr" | sha256sum -c -
python canal.py /tmp/bridge.hdr Canal-AB.mp4
```

左が元のHDR投影、右が合成です。最も明るい地点の方向に光源を置きます。光量は演出値で、ゴーストは試作トリプレットの画角を画面に合わせた近似です。元素材は静止画なので水面や人物は動きません。カメラは回転のみです。

### 反射防止膜を比較する

運河サンプルと同じHDRファイルで実行します。

```sh
python canal.py /tmp/bridge.hdr film.mp4 --film-nm 100
```

左が未コート、右が指定膜厚（0〜1000 nm）です。0では左右とも未コートになります。省略すると従来の元映像・合成映像の比較になります。[光学条件と反射率](optics.md#単層反射防止膜の比較実験)

## レンズ表面の汚れと傷

ブラウザの「レンズ表面」で汚れと傷を個別に0〜100%で調整します。0%で無効になり、リセットやプリセット選択で両方とも0%に戻ります。設定JSONの末尾に値を保存し、render.py でも使えます。古いJSONでは両方を0%として扱います。

HDR版の sunlight.py では同じ項目を0〜1で指定します。素材は運河のサンプルと共通です。

```sh
python sunlight.py /tmp/bridge.hdr used.mp4 --gain 10 --scatter .004 --shutter 90 --dirt .6 --scratches .25 --seed 881
bash compare_wear.sh /tmp/bridge.hdr wear-demo
```

4分割の生成にはFFmpegのdrawtextが必要です。上段が清浄・汚れ、下段が傷・両方。比較用に各効果は最大値で、全条件で同じ撮影設定です。シードを変えると付着位置が変わります。汚れと傷は別々の乱数列なので、一方を調整しても他方は移動しません。

| 仕上がりの例 | 汚れ | 傷 |
|---|---:|---:|
| 清掃直後 | 0 | 0 |
| 指紋や細かいほこりの印象 | 0.4 | 0 |
| 拭き傷の多いフィルター | 0 | 0.85 |
| 長く使い込んだレンズ | 0.65 | 0.4 |

ブラウザは光源に応じて固定模様を明るくする近似です。HDR版は [Wuらの公開実装](https://github.com/google-research/google-research/blob/master/flare_removal/matlab/RandomDirtyAperture.m) のように瞳に粒や線を配置し、透過振幅を変えて回折像を再計算します。さらに、表面のぼけた模様が逆光で見える効果を経験式で加えます。回折像の光量は正規化しており、付着物による露出低下や傷の深さを実測したものではありません。両版は同じ強度でも模様と光り方が異なります。

### 指紋・油膜・水滴・結露・コーティング剥離

[ベネチアでの6分割比較](../examples/Venice-Surface.mp4) では各効果を単独で最大にしました。上段は清浄・指紋・油膜、下段は水滴・結露・コーティング剥離。素材と撮影設定は共通です。

ブラウザでは「レンズ表面」のスライダーを使います。HDR版は次のオプションを0〜1で指定します。未指定は0。既存の汚れ・傷とも併用できます。

| 設定 | HDR版のモデル |
|---|---|
| 指紋 `--fingerprint` | 途切れのある曲線状の皮脂模様を逆光で強調 |
| 油膜 `--oil` | 場所によって変わる仮の膜厚からRGBの3波長で干渉色を近似 |
| 水滴 `--drops` | 水滴の高さマップの勾配で背景をずらし、縁にハイライトを追加 |
| 結露 `--fog` | 不均一な拡散によるコントラスト低下と逆光のにじみ |
| コーティング剥離 `--peeling` | 膜厚100 nmと未コートのゴーストを斑状に混合。未コートの追加計算が必要 |

次の例は比較用と、[雨の日のフィルターを想定した組み合わせ](../examples/Venice-Rain.mp4)です。

```sh
python sunlight.py /tmp/bridge.hdr surface.mp4 --compare-surface --gain 10 --scatter .004 --shutter 90
python sunlight.py /tmp/bridge.hdr rain.mp4 --gain 10 --scatter .004 --shutter 90 \
  --drops .82 --fog .42 --oil .18 --fingerprint .12 --peeling .15 --dirt .16 --scratches .08
```

新しい5項目は時間積分後のリニア画像に適用します。比較モードは光線追跡と露光計算を6画面で共有します。模様はショット内で固定し、水滴が流れる動きは含みません。剥離は画面上での近似で、レンズ面の欠損位置を光線ごとに追跡していません。ブラウザ版はCanvasで見た目を近似しており、特に剥離の反射像の再計算はHDR版のみです。
