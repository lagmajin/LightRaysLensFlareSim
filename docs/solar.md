# HDRの太陽を面光源として扱う

[建物の陰影を残した版](../examples/Venice-Clear.mp4) · [旧版と新版の比較](../examples/Venice-Solar-AB.mp4) · [測定データ](results/solar.json) · [既存のレンズ研究](optics.md)

旧版はパノラマに写った太陽の位置に固定光量の点光源を加えた。今回は太陽の広さ、明るさ、色を素材から取得する。作例は同じ Poly Haven の San Giuseppe Bridge。比較映像の左は旧単層膜版の右半分、右は新しい180°露光。両者とも単層膜100 nm。露光と散乱、反射ゲインも変わるので個別要因の比較には下記の数値実験を使う。

## 文献から何を採用したか

今回は次の5本の本文で関係する箇所を確認した。論文の装置や学習器そのものを再現した実験ではない。

| 研究室公開PDF | 確認した論点 | 今回の判断 |
|---|---|---|
| [Alghamdi ら 2019, Reconfigurable Snapshot HDR Imaging Using Coded Masks and Inception Network](https://raw.githubusercontent.com/vccimaging/vccimaging.github.io/84e5747b4be216e558d32bd73d97410d032766b3/Publications/alghamdi2019HDR/alghamdi2019HDR.pdf) | §2.1の逆トーンマッピングと飽和領域の情報欠損 | 白く飛んだ動画から太陽光量を逆算する試みを避け、浮動小数点HDRを使う |
| [Sun ら 2020, Learning Rank-1 Diffractive Optics for Single-shot High Dynamic Range Imaging](https://raw.githubusercontent.com/vccimaging/vccimaging.github.io/84e5747b4be216e558d32bd73d97410d032766b3/Publications/Sun2020LearningRank1HDR/Sun2020LearningRank1HDR.pdf) | 強い光を周囲へ広げるPSFと光源距離の仮定 | 光源から取り出した光を表示変換前に再配分する。太陽は無限遠と仮定 |
| [Peng ら 2016, The Diffractive Achromat](https://raw.githubusercontent.com/vccimaging/vccimaging.github.io/84e5747b4be216e558d32bd73d97410d032766b3/Publications/Peng2016DiffractiveAchromat/Peng2016DiffractiveAchromat.pdf) | 同じRGBでも分光分布が違えば色ごとのPSFが変わる | 33波長で作った応答をRGBに集約。HDRから元の連続スペクトルを復元したとは扱わない |
| [Fu ら 2022, Diffractive lensless imaging with optimized Voronoi-Fresnel phase](https://raw.githubusercontent.com/vccimaging/vccimaging.github.io/84e5747b4be216e558d32bd73d97410d032766b3/Publications/Fu2022Diffractive/Fu2022Diffractive.pdf) | §2.5、式6の順方向モデル | 色別の点像応答を有限の光源像と畳み込む。レンズレス素子の設計は流用しない |
| [Yang ら 2025, Efficient Depth- and Spatially-Varying Image Simulation for Defocus Deblur](https://raw.githubusercontent.com/vccimaging/vccimaging.github.io/84e5747b4be216e558d32bd73d97410d032766b3/Publications/Yang2025DefocusDeblur/Yang2025DefocusDeblur.pdf) | 式1–2の放射量空間、位置・深度に依存するPSF | 太陽の投影形状を時刻ごとに再計算。絞りのPSFは局所的に一定。建物の深度や周辺収差は今回の対象外 |

時間サンプリングは [PBRT v3 の透視カメラ](https://github.com/mmp/pbrt-v3/blob/master/src/cameras/perspective.cpp) のシャッター時刻の扱いも参照した。露光区間を等分し各中点で背景と光を同時に計算する。過去フレームの残像は混ぜない。

## 実装と限界

1. HDR最大値と接続する最大チャネル値50超の99画素を抽出。各画素の最大値が50になるまでの分を背景に残し、超過分を取り出す。これはこの素材用の閾値であり、太陽の実測境界ではない。
2. 正距円筒画像の緯度から各画素の立体角を求める。透視投影の面積倍率と周辺減光cos⁴の積により、光軸との角度の余弦が残る。画面端では切れた光を戻さない。
3. 光源像と回折像を畳み込み、別に一部を正規化した裾の長い分布に配分する。散乱分布は経験式であり実測した大気やガラスの散乱関数ではない。センサー範囲と有限カーネルで一部の光は失われる。
4. 二重反射は6コマごとの9波長追跡を線形補間し、表示用に増感する。前回と同じくトリプレットの画角は近似。幾何光学的な反射を含む全系のエネルギー保存や実レンズとの一致は未確認。
5. 最後にのみ表示変換して8ビットMP4を出力。素材の水や人は静止している。Sapphireとの比較や実写での知覚評価は行っていない。

## 露光の比較

フレーム10〜130を10刻みで13コマ抽出。180°、30 fpsで露光は1/60秒。光源を中心に281×281のリニアRGB回折像を取り、32サンプル像との誤差二乗和を基準像の二乗和で割って平方根をとった。CPU時間欄は単一プロセスの経過時間で、背景、散乱、ゴースト、動画圧縮を含まない。

| 露光サンプル数 | 相対RMS | 回折像1コマの計算時間 |
|---:|---:|---:|
| 1 | 13.23% | 7.9 ms |
| 2 | 7.57% | 15.6 ms |
| 4 | 1.25% | 36.1 ms |
| 8 | 0.25% | 67.5 ms |

このパンでは4を標準にした。32サンプルも近似であり、表は時間積分の収束を示す。映像全体のちらつき率や物理的な正解との誤差ではない。標準の150コマは4 CPU相当で事前計算18.4秒、合成と圧縮21.9秒（単回）。

## 再現

[素材取得と環境構築](guide.md)の後、リポジトリ直下で実行する。

```sh
python sunlight.py /tmp/bridge.hdr solar.mp4
python sunlight.py /tmp/bridge.hdr clear.mp4 --gain 10 --scatter .004 --shutter 90
python benchmark_sunlight.py /tmp/bridge.hdr
python -m unittest test_sunlight
```

標準は散乱2.5%、ゴースト増感30倍、180°。陰影重視の作例は0.4%、10倍、90°。いずれも演出値で、同じ露光量を保ってブラー幅だけを変更する。
