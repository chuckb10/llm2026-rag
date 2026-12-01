# [sft2.4 qa-items]（学習データ作成用ノートブックだけのセル。[sft2.3 sft-questions] の後に実行）
# 許可データから、配布コーパスで答えの根拠を確かめられる問題を機械的に取り出す。人手の選別・修正はしない。
#   1ホップ: cl-nagoya/auto-wiki-qa（CC BY-SA 4.0）と JSQuAD（JGLUE v1.3 train, CC BY-SA 4.0）のうち、記事名が配布チャンクの
#            記事にちょうど1つ一致し、答えの文字列がその記事の本文のチャンクに書かれている問題。正解の根拠は、答えを含むチャンクのうち
#            元の文章（auto-wiki-qa の text・JSQuAD の context）と文字の4-gram が最も多く重なるもの。JSQuAD は質問文に記事名があるものだけ
#   2ホップ: auto-wiki-qa の2問を規則で連結する（運営Q&A「規則的にデータを連結すること→認められます」）。
#            1問目「（記事Aの名前を含む名詞句）は誰／何／どこですか」の答えが配布コーパスの記事名 B に一致し、2問目が B の記事の問題で
#            質問文が「B の名前＋助詞」で始まるとき、その名前を1問目の名詞句に置き換える（「Aの作者の出身地は？」の形）。
#            根拠は「A の記事で B の名前を含むチャンク」と「B の記事で2問目の答えを含むチャンク」。答えは2問目の答え。
# 検証に使う JEMHopQA（train・dev の全問）の導出に出てくる記事からは作らない（[sft2.3] の合成問題からも除く。検証との重なりを防ぐ）。
# 最後に TARGET_QUESTIONS を学習用の全問に差し替える（[step4.1] の埋め込み検索が質問のベクトルを先に作るため、このセルは [step3.1] より前に実行する）。
import urllib.request
import pyarrow.parquet as pq
from collections import defaultdict, Counter
from huggingface_hub import hf_hub_download

_rq = random.Random(SFT_QA_SEED)
t0 = time.time()

def _uniq_aid(name):
    aids = TITLE_LOOKUP.get(norm_text(name or "").strip(), [])
    return aids[0] if len(aids) == 1 else None

# ---- 検証に使う記事（JEMHopQA の導出の主体と値）を除く ----
EXCLUDE_AIDS = set()
for _split in ("train", "dev"):
    _p = os.path.join(LOCAL_DATA, "jemhopqa_%s_ver1.2.json" % _split)
    if not os.path.exists(_p):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/%s_ver1.2.json" % _split, _p)
    with open(_p, encoding="utf-8") as f:
        _j = json.load(f)
    if isinstance(_j, dict):
        _j = next(v for v in _j.values() if isinstance(v, list))
    for _ex in _j:
        for _d in _ex.get("derivations") or []:
            for _name in [_d[0]] + (_d[2] if isinstance(_d[2], list) else [_d[2]]):
                if isinstance(_name, str):
                    EXCLUDE_AIDS.update(TITLE_LOOKUP.get(norm_text(_name).strip(), []))
print("[qa-items] 除外する記事（JEMHopQA の導出に出てくるもの）: %d" % len(EXCLUDE_AIDS))

_CHUNKS_OF = {}
def _grams(t, n=4):
    t = norm_text(t or "")
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}

def _best_chunk_with(aid, s, source=None):
    # aid の記事の本文で文字列 s を含むチャンクのうち、元の文章 source と文字の4-gram が最も多く重なるもの（source がなければ最初のもの）
    s = norm_text(s or "").strip()
    if not s:
        return None
    if aid not in _CHUNKS_OF:
        _CHUNKS_OF[aid] = get_chunks(TI["cids"][aid].tolist())
    hits = [c for c in _CHUNKS_OF[aid] if s in norm_text(c["text"])]
    if not hits:
        return None
    if source and len(hits) > 1:
        g = _grams(source)
        hits.sort(key=lambda c: -len(g & _grams(c["text"])))
    return int(hits[0]["chunk_id"])

SFT_ITEMS = [r for r in SFT_ITEMS if not set(r["src"]) & EXCLUDE_AIDS]
print("[qa-items] [sft2.3] の合成問題から、除外する記事を含むものを除いた: 残り %d" % len(SFT_ITEMS))

def _ok_qa(q, a):
    return bool(q) and bool(a) and 1 <= len(a) <= 20 and 4 <= len(q) <= 100 and norm_text(a) not in norm_text(q)

def _item(qtype, question, answer, evid, ans_cid, src):
    return {"question": question, "answer": answer, "qtype": qtype,
            "evidence": [int(c) for c in evid], "answer_chunk": int(ans_cid), "src": [int(a) for a in src]}

# ---- auto-wiki-qa を読む（記事名がコーパスにちょうど1つ一致し、除外記事でない行だけ残す） ----
AWQA = []
_aid_cache = {}
for _i in range(4):
    _f = hf_hub_download("cl-nagoya/auto-wiki-qa", "data/train-%05d-of-00004.parquet" % _i, repo_type="dataset", token=HF_READ_TOKEN)
    _t = pq.read_table(_f, columns=["query", "answer", "title", "text"])
    for q, a, ti, tx in zip(_t.column("query").to_pylist(), _t.column("answer").to_pylist(),
                            _t.column("title").to_pylist(), _t.column("text").to_pylist()):
        if ti not in _aid_cache:
            _aid_cache[ti] = _uniq_aid(ti)
        aid = _aid_cache[ti]
        if aid is None or aid in EXCLUDE_AIDS:
            continue
        q, a = (q or "").strip(), (a or "").strip()
        if _ok_qa(q, a):
            AWQA.append((aid, q, a, tx))
    del _t
    print("[qa-items] auto-wiki-qa %d/4: 残った行 %d（%.0f s）" % (_i + 1, len(AWQA), time.time() - t0))

# ---- JSQuAD を読む ----
_js_path = os.path.join(LOCAL_DATA, "jsquad_train-v1.3.json")
if not os.path.exists(_js_path):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json", _js_path)
with open(_js_path, encoding="utf-8") as f:
    _js = json.load(f)
JSQ = []
for _art in _js["data"]:
    aid = _uniq_aid(_art.get("title"))
    if aid is None or aid in EXCLUDE_AIDS:
        continue
    _nm = norm_text(display_name(aid))
    for _para in _art["paragraphs"]:
        for _qa in _para["qas"]:
            if _qa.get("is_impossible") or not _qa.get("answers"):
                continue
            q, a = _qa["question"].strip(), _qa["answers"][0]["text"].strip()
            if _ok_qa(q, a) and _nm in norm_text(q):   # 段落を前提にした質問（記事名がない）は検索で解けないので除く
                JSQ.append((aid, q, a, _para["context"]))
print("[qa-items] JSQuAD: 残った行 %d" % len(JSQ))

# ---- 1ホップ（1記事1問まで） ----
def _one_hop(rows, n, tag):
    rows = rows[:]
    _rq.shuffle(rows)
    out, used = [], set()
    for aid, q, a, src in rows:
        if len(out) >= n:
            break
        if aid in used:
            continue
        c = _best_chunk_with(aid, a, src)
        if c is None:
            continue
        used.add(aid)
        out.append(_item(tag, q, a, [c], c, [aid]))
    return out

ONEHOP = _one_hop(AWQA, SFT_N_ONEHOP_AWQA, "onehop_awqa") + _one_hop(JSQ, SFT_N_ONEHOP_JSQUAD, "onehop_jsquad")
print("[qa-items] 1ホップ: %d（%.0f s）" % (len(ONEHOP), time.time() - t0))

# ---- 2ホップ（auto-wiki-qa の2問を連結） ----
# sft02 で条件をゆるめた（v0 は 282問しか作れなかった）:
#   1問目: 「〜は誰／何／どこですか」に加えて「〜は何という…ですか」「〜は誰でしょうか」も使う。
#          「Aを監督したのは誰ですか」は「Aを監督した人物」という名詞句にする。
#   答えと記事名の照合: 答えの『』「」と末尾の括弧を外してから照合する。
#   2問目: B の名前が文頭でなくても、ちょうど1回だけ、記事名として区切られて出てくれば置き換える（括弧の中は置き換えない）。
#   同じ (A, B) から2問目を3つまで使う（まず1つずつ全組に配り、足りなければ2つ目・3つ目を足す）。
_NP_QS = [
    re.compile(r"^(?P<np>.{2,40}?)(?:は|とは)(?:誰|だれ|何|なに|どこ|どれ)(?:です|でした|でしょう)?か?[？?]?$"),
    re.compile(r"^(?P<np>.{2,40}?)(?:は|とは)(?:何という|なんという|どこの)[^？?。、]{1,8}?(?:です|でした|でしょう)?か?[？?]?$"),
]
_WHO_NO = re.compile(r"^(?P<np>.{2,40}?)のは(?:誰|だれ)(?:です|でした|でしょう)?か?[？?]?$")
_PARTICLES = ("の", "は", "が", "に", "で", "と", "を", "へ", "から", "や", "まで", "も")
_by_aid = defaultdict(list)
for aid, q, a, tx in AWQA:
    _by_aid[aid].append((q, a, tx))

def _strip_ans(a):
    a = re.sub(r"[『』「」]", "", a or "").strip()
    return re.sub(r"\s*[（(][^（）()]*[）)]$", "", a).strip()

_q1 = []
for aid, q, a, tx in AWQA:
    b = _uniq_aid(a)
    if b is None:
        b = _uniq_aid(_strip_ans(a))
    if b is None or b == aid or b in EXCLUDE_AIDS or b not in _by_aid:
        continue
    na = norm_text(display_name(aid))
    m = _WHO_NO.match(q)
    if m:
        np_ = m.group("np").strip() + "人物"     # 「Aを監督したのは誰ですか」→「Aを監督した人物」
        if na not in norm_text(np_):
            continue
    else:
        m = next((mm for mm in (rx.match(q) for rx in _NP_QS) if mm), None)
        if not m:
            continue
        np_ = m.group("np").strip()
        if np_.endswith(("の", "を", "が", "に", "で", "と", "は")) or "の" not in np_ or na not in norm_text(np_):
            continue
    _q1.append((aid, np_, b, a, tx))
_rq.shuffle(_q1)

def _replace_once(q2, name_b, np_):
    # 2問目の B の名前を1問目の名詞句に置き換える。ちょうど1回・前後が区切り・括弧の外のときだけ
    i = q2.find(name_b)
    if i < 0 or q2.find(name_b, i + 1) >= 0:
        return None
    before, after = q2[:i], q2[i + len(name_b):]
    # 直前が漢字・カタカナ・英数字なら、別の語の一部（「新東京」の「東京」など）なので置き換えない。ひらがな（助詞）の後は置き換える
    if before and (re.match(r"[一-龥々ァ-ヶーA-Za-z0-9０-９Ａ-Ｚａ-ｚ]", before[-1]) or before[-1] in "「『【（(〈《\""):
        return None
    if not after.startswith(_PARTICLES):
        return None
    return before + np_ + after

TWOHOP, _pair_n, _used_q2 = [], Counter(), set()
for _pass in range(3):
    for aid, np_, b, a1, tx1 in _q1:
        if len(TWOHOP) >= SFT_N_TWOHOP:
            break
        if _pair_n[(aid, b)] != _pass:
            continue
        name_b = display_name(b)
        q2s = []
        for q, a, tx in _by_aid[b]:
            if (b, q) in _used_q2 or norm_text(a) in (norm_text(name_b), norm_text(a1)):
                continue
            question = _replace_once(q, name_b, np_)
            if question is None or norm_text(name_b) in norm_text(question) or norm_text(a) in norm_text(question) or len(question) > 120:
                continue
            q2s.append((question, q, a, tx))
        if not q2s:
            continue
        question, q2, a2, tx2 = _rq.choice(q2s)
        c1, c2 = _best_chunk_with(aid, a1, tx1), _best_chunk_with(b, a2, tx2)
        if c1 is None or c2 is None:
            continue
        _pair_n[(aid, b)] += 1
        _used_q2.add((b, q2))
        TWOHOP.append(_item("twohop_awqa", question, a2, [c1, c2], c2, [aid, b]))
print("[qa-items] 2ホップ: 1問目の候補 %d → 連結 %d（組 %d・%.0f s）" % (len(_q1), len(TWOHOP), len(_pair_n), time.time() - t0))

QA_ITEMS = ONEHOP + TWOHOP
# 学習用の全問を検索の対象にする（[step3.1]〜[step5.1] はこの後に実行する）
TARGET_QUESTIONS = [{"q_id": "sft_%05d" % i, "question": r["question"]} for i, r in enumerate(SFT_ITEMS + QA_ITEMS)]
print("[qa-items] 合計 %d: %s" % (len(QA_ITEMS), dict(Counter(r["qtype"] for r in QA_ITEMS))))
for r in ONEHOP[:4] + TWOHOP[:8]:
    print("  例:", r["qtype"], "|", r["question"], "→", r["answer"])