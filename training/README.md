# 学習用コード

Google Colab で実行したノートブックのセルをもとに、セルごとに `.py` として整理したものです（1行目のコメントがセルの名前）。
学習は LoRA（PEFT）で行い、各段階のあとに LoRA を重みに足し込んで Hugging Face に置き、次の段階はその重みから新しい LoRA で続けました。

ノートブックは4つです。

| ノートブック | 役割 |
|---|---|
| rag_sft_data | 配布チャンクと許可データから、規則で学習の問題を作り、検索に通して資料を付ける |
| rag_dev | 検証用（JEMHopQA train のうち根拠が配布チャンクにある190問。`data/rag_dev/c23_dev_set`〔[step2.3 dev-set]、2026-11-23 時点の版〕で作り、`TARGET_QUESTIONS` をこの190問に置き換えてから、ほかのセルを実行する）。JEMHopQA の型の学習データと記事名の役の学習データもここで作った |
| rag_sft_train | 学習（データの読み込み・モデル・学習のループ・足し込みとアップロード） |
| rag_baseline_modify | 提出用（`../inference/`）。最後の2つの学習データ（v10_prod・v11_prod2）は、このノートブックの検索のセル（[step1.1]〜[step6.4]）の関数を使って作った（`data/final_retrieval/`） |

## 最終の2モデルの系譜

回答のモデル（chuckb10/qwen3.5-0.8b-rag-sft @ 8730b654）

| 段階（revision） | 起点 | 学習データ（学習に使った件数） | データを作ったセル | 学習の設定のセル |
|---|---|---|---|---|
| sft02（cbe45e6d） | Qwen3.5-0.8B | v1（3,565件） | rag_sft_data: `s11_sft_config.v1` → `s23_sft_questions.v0` → `s24_qa_items` → `s25_bridge` → 検索 → `s73_sft_export` | `answer_model/t11_train.sft02` |
| sft04（661b0951） | sft02 | v3_jem（1,470件） | rag_dev: `w00_hop2w_common` → `w02_hop2w_eval` → `w06_hop2w_select` → `w14_jem_sft_data` | `t11_train.sft04` |
| sft06（5d114299） | sft04 | v5_template（1,519件） | rag_dev: `w00_hop2w_common` → `w19_jem_template_data` | `t11_train.sft06` |
| sft07（97d48e00） | sft06 | v6_comp（1,224件） | rag_sft_train: `t09_sft07_data` | `t11_train.sft07` |
| sft08（4fca5b17） | sft06 | v8_big（3,345件） | rag_sft_data: `s11_sft_config.sft08`・`s25_bridge.sft03` ほか → rag_sft_train: `t10_sft08_merge` | `t11_train.sft08` |
| soup（61825dd4） | sft06・07・08 | 重みの平均（1/3ずつ） | — | `common/t52_soup`（sft08 の足し込みの直後に実行） |
| sft09rep（9a9d1a71） | soup | v8_big の一部（800件） | — | `t11_train.sft09rep` |
| sft11prod（48b062ce） | sft09rep | v10_prod（714件） | rag_baseline_modify: `data/final_retrieval/x06_prod_sft_data.v10_prod` | `t11_train.sft11prod.all` |
| sft12prod2（8730b654） | sft11prod | v11_prod2（730件） | rag_baseline_modify: `data/final_retrieval/x06_prod_sft_data.v11_prod2`（元の問題は v2） | `t11_train.sft12prod2` |

記事名の役（chuckb10/qwen3.5-0.8b-rag-hop2 @ 4a5a3dcb）

| 段階（revision） | 起点 | 学習データ | データを作ったセル | 学習の設定のセル |
|---|---|---|---|---|
| hop2w01（22e58242） | Qwen3.5-0.8B | 版3（学習1,042・確認111件） | rag_dev: `w00_hop2w_common` → `w01_hop2w_data`（版2）→ `w03_hop2w_synth`（版3） | `writer_model/t11_train.hop2w` |
| hop2w02（4a5a3dcb） | hop2w01 | 版4（最大1,800件） | rag_sft_train: `x04_writer_data_v4`（版3に、v8_big・v2・v1 から規則で拾った2段の問いと「なし」の例を足す） | `writer_model/t11_train.hop2w02`（確かめは `x05_writer_eval`） |

- v2（2,778件）は、提出には使わなかった sft03 の学習データです。rag_sft_data の `s11_sft_config.sft03`・`s25_bridge.sft03` で作り（検索には記事名の役 hop2w01 も使った）、v11_prod2 と記事名の役の版4の元にしました。
- sft01（v0、元のモデルから学習）は試したモデルで、最終の2モデルの系譜には入っていません。
- 各段階のモデルは、それぞれ Hugging Face の同じリポジトリ（chuckb10/qwen3.5-0.8b-rag-sft・chuckb10/qwen3.5-0.8b-rag-hop2）の履歴に、上の revision で残っています（sft01 は 1f6bd05a、sft03 は 93383109）。
- 学習データの書き出し（`s73_sft_export`・`w14`・`w19`・x06）は、[step7.1] の固定のプロンプトの1回分（`PROMPT_STYLE = "fixed"`）で行います。プロンプト全体を2回並べたのは sft09rep 以降の学習で、`common/t21_data.rep2` の `SFT_PROMPT_REPEAT = 2` で並べました（記事名の役の学習は1回の形）。

## 学習のセルの実行の順

1. `common/t01_install.live` を実行し、セッションを再起動する
2. その段階の `t11_train.*`（学習の設定）を実行する（sft07・sft08 は、このあとに `data/rag_sft_train/t09_sft07_data`・`t10_sft08_merge` で学習データを作る）
3. `common/t21_data.rep2`（学習データの読み込み。`SFT_PROMPT_REPEAT` を設定すると、プロンプト全体を2回並べる。回答のモデルは sft09rep から2回、記事名の役は1回）
4. `common/t31_model.live`（モデルと LoRA の準備）
5. `common/t41_loop`（学習のループ）
6. `common/t51_merge_upload.sft08`（回答のモデル）または `common/t51_merge_upload.hop2w02`（記事名の役）で、LoRA を重みに足し込んで Hugging Face に置く

共通の設定: LoRA r=16・α=32・dropout 0.05／AdamW（weight decay 0）／warmup は更新回数の1割（最大10回）のあと直線で0へ／勾配のノルムの上限 1.0／実効バッチ 16（記事名の役は 8）／最大 7,000 トークン／seed 42／T4 では float16（損失のスケーリングつき）と gradient checkpointing。

## 補足

- 学習データ作りのノートブックでも、配布コードの検索のセル（[step0.1]〜[step6.1]）と、それを変えたセルを使いました。このリポジトリには、最終の版（`../inference/`）を入れています。
- rag_dev は検証用の設定で動かしました（`DEV_MODE = True` のとき [step2.1]（`data/rag_dev/c21_data.dev`、2026-11-23 時点の版）は質問ファイルを読まず、`c23_dev_set` が `TARGET_QUESTIONS` を検証の問題に置き換える。設定は `DEV_SPLIT = "train"`・`DEV_SAMPLE = 2000`・`DEV_MATCH = "loose"`・`DEV_SEED = 0`。2026-11-23 時点）。
- セルのコメントに出てくる `c11_config.*`・`c52_hop2_writer.*`・`c71_generation_config.*` などのファイル名は、提出用ノートブックの [step1.1]・[step5.2]・[step7.1] の当時の版の名前です（このリポジトリには最終の版だけを入れています）。
- 学習データの本体は、このリポジトリには入れていません。
- Hugging Face のトークンは Colab のシークレット（`HF_READ_TOKEN`・`HF_WRITE_TOKEN`）から読みます。
