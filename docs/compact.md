# 再調整の容量と動画出力時間を減らす

[光学応答の式](fusion.md) · [容量と時間](results/compact.json) · [出力設定](results/preset.json) · [復号後の差](results/decode.json)

既存の拡張も再ビルドする。通常のfloat32保存とmedium出力が引き続き既定。

```sh
make fused_hdr.so
python response.py small.npy initial.mp4 --compact --bake /tmp/bridge.hdr --cache /tmp/luma-cache
python response.py small.npy adjusted.mp4 --gain 25 --scatter .02 --preset veryfast
```

既存のfloat32応答から変換する場合は `python response.py original.npy converted.npy --convert`。元ファイルは残る。今回の素材では直接作成した応答と変換した応答がバイト単位で一致した。初回動画は従来通りfloat32から作るため、圧縮した応答を読み直すと同じ設定でも微差が出る。

## 3つの応答を1語に収める

各色の非負の線形光量 P₀（背景＋回折）、P₁（背景＋ハロー）、P₂（単位ゲインのゴースト）に11、11、10ビットを割り当て、uint32に格納する。各色に1語、RGBで1画素12バイト。コード0は厳密なゼロ。その他のコード k の復元式は、m を仮数部のビット数、b を最小指数として

    j = k − 1
    x = 2^(b + floor(j / 2^m)) × (1 + (j mod 2^m) / 2^m)

P₀とP₁は m=6、b=−16、P₂は m=5、b=−30。範囲内で最近傍に丸めた相対誤差はそれぞれ最大約0.78%、1.56%。範囲外は下端でゼロまたは最小値、上端で最大値（64512、64512、3.875）に飽和するためこの限りでない。暗部や強いHDR光源は別素材で要検証。再生時には全5120コードの値に散乱率・ゲインの係数を掛けて表にし、各画素では3回の参照と加算で復元する。

## 実測

960×540、30 fps、150フレーム、CPU 3スレッドの応答計算。反射ゲイン25、散乱率0.02。初回の光線追跡や応答作成は再調整時間に含めない。ファイルを繰り返し読む条件で各3回の中央値。転送はメモリマップから1枚分のバッファへコピーした独立試験で、物理ディスクの読み出し性能は未測定。計算時間には入力へのアクセスが含まれる。出力と処理は一部重なるので各列は加算できない。

| 応答 | 容量 | 転送 | 復元と表示変換 | 動画出力込み（medium） |
|---|---:|---:|---:|---:|
| float32 | 2.61 GiB | 306 ms | 530 ms | 2.19秒 |
| 32ビット圧縮 | 890 MiB | 88 ms | 550 ms | 2.09秒 |

変換のみは1.26秒。圧縮前RGBで元のfloat32再生と比べたRMSEは0.297、最大差1階調、隣接フレームの変化量の最大差2階調。全成分の8.8%に差があった。圧縮の利点は容量と転送量であり、表の参照に時間がかかり、計算自体の短縮は確認できなかった。

| 圧縮応答からの出力 | 時間 | MP4容量 | 復号RGB RMSE | 時間差RMSE |
|---|---:|---:|---:|---:|
| medium | 2.13秒 | 1.27 MB | 1.788 | 1.886 |
| veryfast | 1.22秒 | 1.23 MB | 1.833 | 2.057 |
| ultrafast | 0.78秒 | 4.13 MB | 1.851 | 1.926 |

別試験で設定の順番を交替。すべてlibx264、CRF 14、yuv420p。元のfloat32再生時の未圧縮RGBを基準に、色変換・圧縮・復号を含めた誤差を計測。時間差RMSEは隣接フレームの変化量の差。転送量を抑えるならveryfast、短時間での確認はultrafastが候補。応答の圧縮と出力設定は独立で、float32のままでもプリセットを変更できる。

## 測定の再現

```sh
python benchmark_compact.py original.npy /tmp/compact-run
python benchmark_preset.py /tmp/compact-run/compact.npy /tmp/preset-run
python benchmark_decode.py /tmp/compact-run/check-ref.mp4.rgb /tmp/preset-run
```

新しい出力ディレクトリを指定する。元の応答に加えて約1.5 GiBの空きが必要。
