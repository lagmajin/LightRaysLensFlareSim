# レンズ内の二重反射をどこまで間引けるか

[概要](../README.md) · [再現手順](guide.md) · [補間の測定値](results/interpolation.jsonl) · [軽量版の測定値](results/reduced-sampling.json)

![反射像の形状変化。表示用に増感した4コマ](../examples/Ghost-Path.png)
## 対象と仮説

昼の花のショットで、仮想逆光の移動に伴って生じるゴーストを対象にする。元映像からレンズ諸元や太陽位置を同定することはできないので、以下は実験用レンズを通した仮想光源の追加パスである。比較の問いは、ゴーストの位置や明るさを手で決めず、毎コマ全光線を追跡する費用も抑えられるか、というもの。

## 読んだ資料と採用範囲

### 論文本文を確認したもの

- Sun ら, [End-to-End Complex Lens Design with Differentiable Ray Tracing](https://doi.org/10.1145/3450626.3459674), 2021。[研究室公開PDF](https://raw.githubusercontent.com/vccimaging/vccimaging.github.io/84e5747b4be216e558d32bd73d97410d032766b3/Publications/Sun2021DiffLens/Sun2021DiffLens.pdf) の図2直後で、順次屈折、開口外・全反射時の透過経路の棄却、多数のサンプルを取得する際のノイズを確認した。ここでは入射方向が既知なので物体側から追跡する。毎コマの独立な乱数によるちらつきを避け、同じ入射点列を使う。
- Wang, Chen, Heidrich, [dO: A differentiable engine for Deep Lens design of computational imaging systems](https://raw.githubusercontent.com/vccimaging/vccimaging.github.io/84e5747b4be216e558d32bd73d97410d032766b3/Publications/Wang2022DiffOptics/Wang2022DiffOptics.pdf)。順方向と逆方向の用途、像面到達点集合による光学評価を参照。今回はスポットの重心・RMS半径を計算する。勾配を使う設計最適化は行わない。
- Yang ら, [Curriculum learning for ab initio deep learned refractive optics](https://doi.org/10.1038/s41467-024-50835-7), 2024。[研究室公開PDF](https://raw.githubusercontent.com/vccimaging/vccimaging.github.io/84e5747b4be216e558d32bd73d97410d032766b3/Publications/Yang2024DeepLens/Yang2024DeepLens.pdf) の絞りと画角を変える検討、256視野での評価を参考にした。こちらは3絞り×5視野に限定した診断で、学習は行わない。

### 関連研究と公開実装から確認したもの

- Hullin ら, [Physically-Based Real-Time Lens Flare Rendering](https://doi.org/10.1145/2010324.1965003), 2011。論文配布元には接続できず、[Realflare の参考文献](https://github.com/beatreichenbach/realflare) と[公開シェーダー](https://github.com/beatreichenbach/realflare/blob/9ce30b0f5469268969e03e46bc532f22bb1ba98f/flare/engine/tasks/shaders/raytracing.comp)で反射・屈折、コーティングの扱いを調査。論文の完全再現ではない。
- [PBRT v3 RealisticCamera](https://github.com/mmp/pbrt-v3/blob/master/src/cameras/realistic.cpp) の IntersectSphericalElement と TraceLensesFromScene で、球のどちらの根を採用するか、レンズの縁で経路を棄却する条件を確認した。
- Wu ら, ICCV 2021 [How to Train Neural Networks for Flare Removal の著者実装](https://github.com/google-research/google-research/tree/master/flare_removal/matlab)。GetPsf.m の複素瞳のフーリエ強度、波長に応じた拡大と分光応答による積分を、こちらの回折実装と照合。表面の汚れの推定は行っていない。
- Dai ら, NeurIPS 2022 [Flare7K の著者公開資料](https://github.com/ykdai/Flare7K)。散乱性と反射性のフレアを分けて扱う例。夜景用データの評価数値を昼のマクロ撮影に転用しない。

## モデル

3枚の球面レンズを空気層で隔てた試作構成。頂点、曲率、開口半径、ガラス係数は lens.py の SURFACES に記載した仮定値。公称焦点距離は近軸計算で約52.08 mm、撮像面は第一面の頂点から約68.64 mm。36 mm幅換算の画角を用いる。出力画素ピッチに合わせて幾何光学系を相似縮小した場合も入射角と正規化座標は共通になる。回折だけは実効画素ピッチが必要。

6面から異なる2面を選ぶ15経路を列挙する。奥の面で反射し、手前の面で反射して再度撮像面に向かう。途中で絞りを横切るたびに正多角形の内外を判定する。屈折率は2項のCauchy式、反射率は無偏光Fresnel平均に残留反射率の係数を掛ける。全反射で透過率は0。薄膜干渉、偏光の累積、4回以上の反射、センサー面の反射は省略した。

入射面の円盤に面積一様の螺旋状サンプルを固定する。像面で隣接4画素へ光量を配り、画角の余弦、標本面積と公称入射瞳面積の比で重み付けする。画面外へ出た光は失う。400〜720 nmの33波長を仮のRGB応答で合成する。残留反射率の係数は標準で0.65。一般にこの値が2回作用する。光学測定値ではない。

照度は公称入射瞳を通る軸上の入射束を基準とし、実写の露出は不明。主光源とゴーストの相対強度を調整できる。1以外のゲインは明示的な演出。光線の疎な領域に現れる格子を抑えるため、照度の蓄積時に標準偏差1.35画素、キャッシュ読出し時に5画素のガウス再構成を施す（横960画素基準）。後者はデノイズ用で実レンズの光学的ぼけではない。ゴーストの鋭い縁はやや失われる。

## 数値検査

- 15経路をそれぞれ独立な近軸計算と比較する。微小傾き0.0001、550 nmでの許容誤差は換算像面上で0.0000002 mm。これは数学的な整合性であり、実物との誤差ではない。
- 直達像は550 nm、各条件65,536本の入射点で評価する。F11のRMS半径は軸上で0.0051 mm、入射角の正接0.3で0.1373 mm。周辺収差がある簡易処方なので、実レンズの解像感の保証には使えない。
- 元映像やトーンマッピングが誤差を隠さないように、線形RGBの反射像だけで誤差を測る。相対RMSは全画素・全時刻の誤差二乗和を基準像の二乗和で割った平方根。時間差分にも同じ指標を用いる。静止に近い映像では時間差分の分母が小さくなり、比率が大きくなる。絶対的なちらつきの知覚量ではない。

## 経路の共通部分を再利用する

同じ時刻、波長、入射角、絞り、光線集合の中だけで、反射・透過の選択が同じ途中経路を共有する。枝分かれ位置の座標、方向、透過光量、向きを保存する。分岐後の配列は新たに確保し、共有した値は変更しない。光線数とともにメモリも増えるため、メモリが足りない場合は先にワーカー数を減らす。

`python benchmark_lens.py` で実行する。1プロセス、65,536点、445・535・625 nm、入射傾き (−0.28, −0.17)、15経路、実行順を交替して各5回。CPU時間の中央値は従来1.418秒、共有後0.529秒、約2.68倍。画素への配分、動画圧縮、ディスク入出力を含まない。軸上と軸外で15経路それぞれの到達位置・重みが一致した。さらに先頭コマの33波長・262,144点のfloat32反射画像も変更前と完全に一致した。基準の150コマの事前計算は最適化前に開始した。

## 光線数と再構成

16コマ間隔と末尾の計11コマ、各33波長で、入射点524,288個の結果を分母に262,144個の結果を比較した。両方に同じ追加ガウスフィルターを掛けた。既存の1.35画素の広がりは全条件共通。

| 追加フィルターの標準偏差 | 相対RMS | 最も差が大きいコマ |
|---|---:|---:|
| なし | 55.21% | 58.07% |
| 3画素 | 2.88% | 3.13% |
| 5画素 | 1.60% | 1.85% |
| 8画素 | 1.01% | 1.21% |

反射像がセンサー上に広がる経路では、光線の離散配置が模様として見える。追加5画素はその模様を抑えつつ絞りの形状を残す作例用の妥協点。差の縮小は数値上の収束の目安であり、フィルターで失われた高周波の正確さは評価していない。実物の正解画像と比較した誤差でもない。

## 全150コマの比較と推奨

MDNの[CC0動画 flower.mp4](https://github.com/mdn/interactive-examples/tree/main/live-examples/media/cc0-videos)に合わせた960×540、29.97 fps、約5秒の軌道。基準は各コマで262,144点、33波長、F11、7枚羽根、回転12度。時間差分はフレーム0→1から148→149まで。比較対象は合成前の反射成分、各行とも全150コマを評価した。

| 計算間隔 | 計算コマ数 | 補間方式 | 相対RMS | 時間差分の相対RMS |
|---|---:|---|---:|---:|
| 2 | 76 | 線形 | 0.93% | 64.17% |
| 2 | 76 | 3次 | 0.95% | 65.86% |
| 4 | 39 | 線形 | 1.41% | 77.64% |
| 4 | 39 | 3次 | 1.45% | 79.15% |
| 8 | 20 | 線形 | 1.85% | 82.35% |
| 8 | 20 | 3次 | 1.77% | 82.23% |
| 16 | 11 | 線形 | 3.33% | 86.43% |
| 16 | 11 | 3次 | 3.04% | 85.31% |
| 1、131,072点、9波長 | 150 | なし | 3.03% | 149.69% |

基準の隣接コマ差分RMSは反射像自体のRMSの約2.05%。4コマ線形補間の差分誤差は同じ尺度で約1.59%。時間差分を分母にすると77.64%となる。基準像にも有限標本のノイズがあるので、この数値だけで視覚的なちらつきの強さや優劣を決められない。

この軌道では試写は4コマ間隔の線形補間を推奨する。事前計算する像は39枚で74%削減できる。軽量な9波長版より反射像の誤差が小さく、3次補間の上積みもなかった。最終書き出しでは補間による変化を避けるため毎コマを計算した。事前計算の全150枚はCPUで約59分26秒（経路共有の導入前、別の検証と同時実行）。キャッシュ作成後の合成だけなら今回の実行では約8〜10秒。実写動画の光学的な正しさやSapphireとの優劣はこの比較では測れない。

### 作例の読み方

- [Triplet-Unit.mp4](../examples/Triplet-Unit.mp4) はゴースト倍率1。仮想光源の強さやベール、ボケなどは演出を含む。
- [Triplet.mp4](../examples/Triplet.mp4) はゴーストのみ倍率400。見比べやすくするための設定で、実際の反射率を表していない。
- [Triplet-Study.mp4](../examples/Triplet-Study.mp4) は左上が入力、右上が倍率400の合成。下段は左が全コマ計算、右が4コマ線形補間。下段は同じ表示カーブで反射単体を持ち上げ、主光源の明滅を掛ける前の形状を比較した。

### 追加検証の再現方法

[操作ガイド](guide.md)の基準像を作ったあとに実行する。

```sh
python bake_ghosts.py /tmp/dense --count 524288 --stride 16
python bake_ghosts.py /tmp/quick --count 131072 --bands 9
python evaluate_lens.py /tmp/ghost-reference --other /tmp/quick
python - <<'PY'
from ghost_cache import GhostCache
from evaluate_lens import compare
for sigma in (0,3,5,8):
    ref = GhostCache('/tmp/dense', {}, 16, sigma)
    test = GhostCache('/tmp/ghost-reference', {}, 16, sigma)
    print(sigma, compare(ref, test, ref.keys))
PY
```
