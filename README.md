# bear_clip_cpp — 町の熊チェッカー（SigLIP 2 / CLIP、C++ / WebAssembly / Python）

防犯カメラの映像や写真に熊が写っているかを、CLIP で探します。
前回の YOLO の検出器 [bear_det_cpp](https://github.com/yomei-o/bear_det_cpp) が
「夜に停めてある黒い車を熊と言う」「防犯カメラの歩く熊を見逃す」で止まったので、CLIP でやり直しました。

**デモ**: https://yomei-o.github.io/bear_clip_cpp/
（写真・動画・カメラ。パブリックドメインの玄関カメラと図書館の映像入り。すべてブラウザの中で計算します）
2026-11-30 から標準のモデルは **SigLIP 2 ViT-B/32-256**。画面の「AI モデル」で CLIP に切り替えられます（下の「SigLIP 2 を標準に」）。

> **研究・お試し用です。** 熊がいても鳴らないことも、熊がいなくても鳴ることもあります。
> 人の安全にかかわる判断（避難・通報など）には使わないでください。

## しくみ

1. 画面全体と、短辺の 2/3・0.4 倍の正方形タイル（縦横 1/4 ずつ重ねる。1280×720 なら合計 27 枚）に切る
2. それぞれを CLIP ViT-B/32（OpenAI、MIT）に通し、2 つの点数を出す
   - **言葉だけ（ゼロショット）**: 「熊・車・人・犬・猫・鹿・イノシシ・アライグマ・鳥・何もない」10 個の言葉の softmax の「熊」（`model/text_src.json`）
   - **学習した層**: タイルごとの「熊／熊以外」の線形 softmax（`model/head.json` の `mean` と `W`）
3. 2 つの平均が 0.7 以上のタイルがあれば警報。枠はそのタイル

CLIP のエンジン（`cpp/clipvit.hpp`, `python/clipvit.py`）とテキスト側（`cpp/clipvit_text.hpp`, `python/clipvit_text.py`）は [oshare_cpp](https://github.com/yomei-o/oshare_cpp) と同じものです（torch と一致を確認済み）。テキスト側の重み `clip_text_int8.bin` は oshare_cpp の `model/` にあります。

## 結果

試験は前回と同じ素材・同じ数え方です（1 コマ／1 枚ごとに、どれかのタイルが鳴ったか）。
動画 2 本と日本のニュースの画像は学習に一切使っていません。検証用画像は、同じカメラが学習と評価に分かれないように分けた 5 分割の交差検証です。

| | YOLO 2 回目 | 言葉だけ th0.9 | 層だけ th0.9 | **平均 th0.7（採用）** |
|---|---|---|---|---|
| 日本のニュース映像の熊（31 枚） | — | 100% | 100% | **100%** |
| 玄関カメラ：歩く熊のコマ（402） | 3% | 23% | 60% | **60%** |
| 図書館の熊のコマ（918） | 16% | 44% | 28% | **49%** |
| 観察写真の熊（iNaturalist、684） | 85%（町なかテスト） | 87% | 97% | 94% |
| 玄関カメラ：黒い車だけのコマ（516）＝誤報 | 8% | 0% | 0% | **0%** |
| 町の画像（COCO、571）＝誤報 | 4.1%（熊なし全体） | 1.8% | 3.0% | **2.8%** |
| 首都高の夜（150）＝誤報 | 同上 | 0% | 0% | **0%** |
| 森の自動撮影カメラの熊以外の動物（1,574）＝誤報 | 同上 | 66% | 17% | 44% |

- 防犯カメラの動画で鳴ったタイルを画像で確かめ、全部熊の位置でした（車のタイルで鳴ったものはない）。
- 日本のニュースの画像（テロップ入り）は全部見つかりました。
- 残っている課題は、森の自動撮影カメラに写る熊以外の動物（ヤマアラシ・クズリ・サルなど）での誤報です。

### わかったこと（試した順）

1. **画面全体を 1 枚で見せると、防犯カメラの熊は一度も鳴らない。** CLIP は 224px に縮めて見るので、小さい熊は消える。タイルが必須。
2. **言葉だけで、黒い車での誤報は 0 になった。** YOLO が「黒い大きな塊」で覚えたのと違い、CLIP は車と熊を意味で分ける。
3. **言葉の候補を 10 → 27 種類に増やすと、森の誤報は減るが、防犯カメラの熊まで「ほかの動物かも」に流れて見逃しが増えた**（玄関 48% → 19%、th0.7）。言葉だけではここが限界。
4. **画面全体の画像だけで学習した層をタイルに当てると、すべての画像で鳴った。** 拡大したタイルは学習で見ていない種類の画像だから。前回のラベル（熊の枠）を使い、枠の 6 割以上を含むタイルを熊、枠にほぼかからないタイルを熊以外としてタイルで学習し直した。
5. **言葉と層の組み合わせは、どれも全部では勝てない**（`tools/combos.py`）。平均・しきい値 0.7 は、層だけと比べて玄関カメラが同じまま図書館が 28% → 49%、町の誤報はほぼ同じで、森の誤報が 17% → 44% に増える。住宅街向けなのでこれを採用した。
6. 動画で「直近 5 コマ中 3 コマ」にしても、ほとんど変わらなかった（1 コマだけの誤報がもともと少ない）。

### 日本のニュースの画像について

評価用に、ユーザーが集めた日本のニュース映像の画像 31 枚（住宅街・道路・川・庭の熊、防犯カメラ・ドラレコ）を使いました。
著作権は各報道機関にあるので、このリポには入れていません。学習にも使っていません。
（最初にニュース記事から機械的に画像を集めましたが、熊が写っていたのは 1 割ほどで、使いませんでした。）

## 2026-11-30 SigLIP 2 を標準に（CLIP も選べる）

[oshare_cpp](https://github.com/yomei-o/oshare_cpp) で C++ / numpy に移した SigLIP 2 ViT-B/32-256（画像側・言葉側とも torch と一致）を使い、
同じ素材・同じタイル・同じ数え方で CLIP と比べた（`tools/siglip_compare.py`, `tools/logit_combos.py`。特徴は open_clip で計算）。
しきい値は方法ごとに「町の画像（COCO）の誤報が 3%」にそろえた。検証用画像は同じカメラが分かれない 5 分割 CV。

| 方法（町の誤報 3%） | 玄関の熊 | 図書館の熊 | iNat の熊 | 森の熊 | 黒い車（誤報） | 首都高の夜（誤報） | 森の熊以外（誤報） |
|---|---|---|---|---|---|---|---|
| CLIP 言葉10＋層の平均（今まで） | 60.2% | 49.9% | 94.6% | 98.4% | 0.0% | 0.0% | 46.4% |
| SigLIP 2 層だけ | 56.7% | 43.6% | 96.9% | 85.2% | 0.0% | 0.0% | 12.7% |
| SigLIP 2 言葉10（softmax）＋層の平均 | 58.5% | 74.8% | 92.5% | 95.3% | 1.0% | 0.7% | 46.1% |
| SigLIP 2 「熊」だけのシグモイド（日本語入り） | 70.9% | 85.8% | 88.7% | 96.8% | 5.4% | 2.7% | 76.3% |
| **SigLIP 2 シグモイド（日本語入り）×0.25 ＋ 層（対数オッズ）← 採用** | **73.6%** | **62.2%** | **96.9%** | 90.3% | 0.6% | 0.7% | **23.7%** |
| 同 ×0.5 | 80.3% | 75.7% | 95.9% | 93.7% | 2.7% | 1.3% | 38.9% |

わかったこと:
1. **シグモイドの「熊か？」は、防犯カメラの熊をいちばんよく拾う**（玄関 71%、図書館 86%）。ほかの言葉と確率を取り合わないので、暗い・小さい熊でも「熊らしさ」がそのまま出る。
   ただし森の動物や黒い車にも反応する。
2. シグモイドの確率はとても小さい（しきい値 0.006 あたり）ので、層と**平均すると層に埋もれる**。対数オッズで足すと形が効く（`bear.hpp` の `combine`）。
3. 言葉の重みを 0.25 にすると、CLIP より玄関・図書館・森の誤報のどれもよくなり、黒い車の誤報は 0.6%（516 コマ中 3 コマ相当）。森の熊は 98% → 90% に下がる。
4. 「熊」の言葉に日本語（「クマの写真」「防犯カメラに映ったクマ」など）を足すと、防犯カメラの熊が少し増える。
5. 重みと言葉は 12 通りから選んだので、表の数字は少し楽観的。動画 2 本とニュースは学習に使っていない。

C++ 版（int8）で動画を全コマ判定し直した結果（`bear_cli frames`、6 コマおき、`tools/scores_sheet.py`）:

| | CLIP（しきい値 0.7） | SigLIP 2（0.633） |
|---|---|---|
| 玄関カメラ：熊のコマで鳴った | 40 / 67（59.7%） | **48 / 67（71.6%）** |
| 玄関カメラ：熊のいないコマ（黒い車など）で鳴った | 0 / 86 | 0 / 86 |
| 図書館：熊のコマで鳴った | 78 / 153（51.0%） | **95 / 153（62.1%）** |

鳴ったタイルを一覧画像で確かめ、SigLIP 2 も全部熊を含む位置だった。

| C++ と Python の一致（SigLIP 2） | 結果 |
|---|---|
| 学習（同じ 89,448 タイル、768 次元、3000 回） | 重みの差 1.2e-15、平均ベクトルは完全一致 |
| 言葉のベクトル（10 種類、日本語入り） | 差 3e-7 |
| 推論（同じ画素の 2 枚 × 27 タイル） | 特徴の cos ≥ 0.99999992、点数の差 ≤ 5.2e-6 |

ブラウザでは 1 タイルあたり CLIP の 1.3 倍ほどかかる（27 タイルで CLIP 8 秒、SigLIP 2 11 秒、worker 3 個）。

```sh
# SigLIP 2 の重みは oshare_cpp と同じ（docs/model/s0.bin + s1.bin を連結）。言葉側の重みと tokenizer.json は oshare_cpp の tools/export_siglip_text.py で作る
build/Release/bear_cli detect models/siglip2_b32_int8.bin model/head_siglip.json photo.jpg
python python/bear.py detect models/siglip2_b32_int8.bin model/head_siglip.json photo.jpg
# 作り直し
BEAR_SCALES=0.667,0.4 python tools/clip_bear.py s2_val_ms.json ViT-B-32-SigLIP2-256 webli <dataset2/val/images>
python tools/export_train.py s2_val_ms.json <dataset2/val/labels> s2_train.feats
bear_cli text siglip2_text_f32.bin siglip2_tokenizer.json model/html5_entities.txt model/text_src_siglip.json model/text_siglip.json
bear_cli train s2_train.feats model/text_siglip.json model/head_siglip.json
```

## 速さ

1 タイルの CLIP は、ネイティブ x64（MSVC /arch:AVX2、1 スレッド）で約 0.3 秒、1280×720 の 27 タイルで約 8 秒です。
ブラウザ（WASM SIMD）では 1 タイル約 1 秒なので、Web Worker を 2〜4 個立てて手分けします。
動画とカメラは 0.5〜1 秒おきに、前のコマから動いた部分にかかるタイルだけを見ます。
サンプル動画の枠は、C++ 版（`bear_cli frames`）で 5 コマ/秒・全タイルを前もって計算したものです。

## C++ と Python が同じであること

| 何を | 結果 | 道具 |
|---|---|---|
| 学習（同じ学習データ 89,448 タイル、3000 回） | 重みの差 1.3e-15、平均ベクトルは完全一致 | `bear_cli train` / `python/bear.py train` |
| 言葉のベクトル（10 種類） | C++・Python・torch 製で cos 1.00000000（テキスト側の重みは f32） | `bear_cli text` / `python/bear.py text` |
| 推論（同じ画素の 2 枚 × 27 タイル） | 特徴の cos ≥ 0.99999994、点数の差 ≤ 5.3e-6 | `tools/parity.py` |

## 使い方

```sh
# C++（Windows は VS2022）
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
build/Release/bear_cli detect models/vitb32_int8.bin model/head.json photo.jpg [--views]
build/Release/bear_cli train  train.feats model/text.json head.json
build/Release/bear_cli frames models/vitb32_int8.bin model/head.json frames_dir 6 out.json

# Python（numpy + Pillow。サブコマンドは C++ と同じ）
python python/bear.py detect models/vitb32_int8.bin model/head.json photo.jpg
python python/bear.py train  train.feats model/text.json head.json

# WASM（docs/bear.js）
./build_wasm.sh
```

重み `models/vitb32_int8.bin` は `docs/model/w0.bin` と `w1.bin` を連結したもの。

### 学習データを作り直す

学習データは bear_det_cpp の検証用データ（LILA BC・iNaturalist・COCO・首都高の夜、4,146 枚）です。再配布できないので、このリポには入れていません。

```sh
BEAR_SCALES=0.667,0.4 python tools/clip_bear.py val.json ViT-B-32-quickgelu openai <dataset2/val/images>   # タイルごとの特徴（open_clip、GPU）
python tools/export_train.py val.json <dataset2/val/labels> train.feats                                    # 熊の枠からタイルの正解を作る
python tools/make_text.py model/text_src.json model/text.json                                              # 言葉のベクトル（torch）
bear_cli text clip_text_int8.bin model/clip_merges.txt model/html5_entities.txt model/text_src.json model/text.json   # 同じものを C++ で
python python/bear.py text clip_text_int8.bin model/clip_merges.txt model/text_src.json model/text.json             # numpy で
```

## ライセンス

- コード: MIT
- CLIP の重み: OpenAI CLIP（MIT）
- SigLIP 2 の重み: Google（Apache 2.0、big_vision。open_clip / timm 経由）。トークナイザの tokenizer.json はリポに入れていない
- tokenizers_cpp（`cpp/third_party/tokenizers.hpp` ほか）: MIT。nlohmann/json: MIT
- 学習した層（`model/head.json`）: 学習データの画像は入っていません（512 次元の平均と 513×2 の重みだけ）
- サンプル映像: Wikimedia Commons のパブリックドメイン
  - 玄関カメラ: [Surveillance camera captures bear in Franklin County…](https://commons.wikimedia.org/wiki/File:Surveillance_camera_captures_bear_in_Franklin_County_for_first_time_in_nearly_20_years.webm)（PD-CCTV）
  - 図書館: [Bear inside Mammoth Lakes Library](https://commons.wikimedia.org/wiki/File:Bear_inside_Mammoth_Lakes_Library.webm)（Mono County Office of Education）
- stb_image: MIT / パブリックドメイン
