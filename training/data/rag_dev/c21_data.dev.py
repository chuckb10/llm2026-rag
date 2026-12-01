# [step2.1 data]
import numpy as np

if DEV_MODE:
    # 検証モード: 本番の質問ファイルは読み込まない（[step2.3 dev-set] で許可データの質問に差し替える）
    questions = []
    print("[data] DEV_MODE: 本番の質問は読み込まない")
else:
    _questions_missing = not os.path.isfile(QUESTIONS_PATH)
    _questions_source = QUESTIONS_PATH
    if _questions_missing:
        _questions_source = hf_hub_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
            filename="data/questions.json", token=HF_READ_TOKEN)
    with open(_questions_source, encoding="utf-8") as f:
        questions = json.load(f)
    if _questions_missing:
        write_json(QUESTIONS_PATH, questions)
        print("[data] Hugging Face から質問を取得して保存した:", QUESTIONS_PATH)
    else:
        print("[data] 保存済みの質問ファイルを使う:", QUESTIONS_PATH)

TARGET_QUESTIONS = questions[:QUESTION_LIMIT]  # 実行対象の質問（QUESTION_LIMIT で先頭だけに絞れる）

CHUNK_FILES = sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl"))

OFFSETS_PATH = os.path.join(INDEX_ROOT, "chunk_offsets.npy")
CHUNK_OFFSETS = np.load(OFFSETS_PATH)
N_CHUNKS = len(CHUNK_OFFSETS)
_handles = {}

def get_chunks(chunk_ids):
    out = []
    for cid in chunk_ids:
        file_no, offset, length = CHUNK_OFFSETS[int(cid)]
        name = CHUNK_FILES[int(file_no)]
        if name not in _handles:
            _handles[name] = open(os.path.join(CHUNKS_DIR, name), "rb")
        fh = _handles[name]
        fh.seek(int(offset))
        out.append(json.loads(fh.read(int(length))))
    return out

print("[data] 質問 %d（実行対象 %d）/ チャンク %d（%d ファイル）"
      % (len(questions), len(TARGET_QUESTIONS), N_CHUNKS, len(CHUNK_FILES)))
