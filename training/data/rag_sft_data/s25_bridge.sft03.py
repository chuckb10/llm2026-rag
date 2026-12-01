# [sft2.5 bridge-questions]（学習データ作成用ノートブックだけのセル。[sft2.4 qa-items] の後・[step3.1] の前に実行）
# sft03（2026-11-25）: 生年月日・没年月日を日付まで、出身地を市区町村まで（資料の表記のまま）答える問いを足した
# 配布チャンクの記事の先頭チャンクから「記事A →（作者・監督・親会社・出身校など）→ 記事B」の関係を正規表現で機械的に取り出し、
# [sft2.3] で取り出した記事Bの事実（生年・没年・設立などの年・都道府県）と組み合わせて、
#   2段（橋渡しの合成型）: 「Aの作者が生まれたのは何年ですか？」→「1928年」
#   1段（関係そのもの）  : 「Aの作者は誰ですか？」→「手塚治虫」
# の問題を決まった文型で作る。答えは取り出した値から機械的に決める（[sft2.3] と同じ書き方: 「1928年」「東京都」）。
# 根拠は「A の先頭チャンク（B の名前を含む）」と「B の先頭チャンク（答えの値を含む）」。人手で作った問題・解答は使わない。
# 検証に使う JEMHopQA の記事（[sft2.4] の EXCLUDE_AIDS）は A にも B にも使わない。
from collections import defaultdict, Counter

_rb = random.Random(SFT_SEED + 25)
t0 = time.time()
FACT_OF = {f["aid"]: f for f in FACTS}   # [sft2.3] で事実を取り出した記事（名前が一意のものだけ）

def _clean_seg(s):
    return re.sub(r"[『』「」〈〉《》\"]", "", s).strip(" 　・、")

def _b_from_end(seg):
    # seg の末尾に書かれた記事名（長い一致を優先、3文字以上）。事実を取り出した記事に限る
    s = norm_text(_clean_seg(seg))
    for L in range(min(25, len(s)), 2, -1):
        aids = TITLE_LOOKUP.get(s[-L:])
        if aids and len(aids) == 1 and aids[0] in FACT_OF:
            return aids[0]
    return None

def _b_from_start(seg):
    # seg の先頭に書かれた記事名（長い一致を優先、3文字以上）
    s = norm_text(_clean_seg(seg))
    for L in range(min(25, len(s)), 2, -1):
        aids = TITLE_LOOKUP.get(s[:L])
        if aids and len(aids) == 1 and aids[0] in FACT_OF:
            return aids[0]
    return None

# 関係: (名前, 正規表現, B の位置 "end"=seg の末尾 / "start"=seg の先頭, B の種類 "person"=生年あり / "org"=生年なし, 質問での言い方,
#        A の種類 "person"=人物の記事 / "work"=人物でない記事（作品・会社など）)。A の種類が合わないもの（「人物Aの監督」など）は使わない
_SEG = r"(?P<seg>[^。、（）]{2,40}?)"
REL = [
    ("作者", re.compile(r"(?:は、|、)" + _SEG + r"(?:による|原作の|作の|が描く|が書いた)(?:日本の|アメリカの|イギリスの|フランスの)?"
                       r"(?:少年漫画|少女漫画|青年漫画|4コマ漫画|漫画|推理小説|長編小説|短編小説|小説|ライトノベル|絵本|童話|戯曲|詩集|随筆)"),
     "end", "person", "{A}の作者", "work"),
    ("監督", re.compile(r"監督(?:は|：|:)(?P<seg>[^。、（）]{2,25})"), "start", "person", "{A}の監督", "work"),
    ("監督", re.compile(r"(?:は、|、|。)" + _SEG + r"監督(?:による|の|作品)"), "end", "person", "{A}の監督", "work"),
    ("作曲", re.compile(r"作曲(?:は|：|:)(?P<seg>[^。、（）]{2,25})"), "start", "person", "{A}の作曲者", "work"),
    ("父", re.compile(r"(?:^|。|、)父は(?P<seg>[^。、（）]{2,25})"), "start", "person", "{A}の父", "person"),
    ("母", re.compile(r"(?:^|。|、)母は(?P<seg>[^。、（）]{2,25})"), "start", "person", "{A}の母", "person"),
    ("創業者", re.compile(r"(?:^|。|、)" + _SEG + r"(?:が|によって|により)(?:創業|創設)"), "end", "person", "{A}の創業者", "work"),
    ("設立者", re.compile(r"(?:^|。|、)" + _SEG + r"(?:が|によって|により)設立"), "end", "person", "{A}の設立者", "work"),
    ("歌手", re.compile(r"(?:は、|、)" + _SEG + r"の(?:\d+(?:枚|作)目の)?(?:シングル|楽曲|曲)"), "end", "person", "{A}を歌っている歌手", "work"),
    ("グループ", re.compile(r"(?:は、|、)" + _SEG + r"の(?:\d+(?:枚|作)目の)?(?:シングル|アルバム|楽曲|曲)"), "end", "org", "{A}を発表したグループ", "work"),
    ("親会社", re.compile(r"(?:は、|、|。)" + _SEG + r"の(?:完全)?子会社"), "end", "org", "{A}の親会社", "work"),
    ("開発元", re.compile(r"(?:は、|、|。)" + _SEG + r"(?:が|によって|により)開発"), "end", "org", "{A}を開発した会社", "work"),
    ("発売元", re.compile(r"(?:は、|、|。)" + _SEG + r"(?:から|より)発売"), "end", "org", "{A}の発売元", "work"),
    ("発行元", re.compile(r"(?:は、|、|。)" + _SEG + r"(?:が|から|より)(?:発行|発刊|刊行)"), "end", "org", "{A}の発行元", "work"),
    ("出身校", re.compile(r"(?:。|、|）)(?P<seg>[^。、（）]{2,30}?(?:大学|高等学校|高校|学院|学園))[^。、]{0,6}?(?:を)?(?:卒業|中退|出身)"),
     "end", "org", "{A}の出身校", "person"),
]
# sft03: 出身地は「都道府県」（group 2）と、市区町村まで書かれた形（group 1。資料の表記のまま）の両方を取る
_BIRTHPLACE = re.compile(r"((" + "|".join(PREFS) + r")(?:[^\s。、（）「」でにのがはを]{1,8}?(?:市|区|町|村|郡))*)(?:で|に)?(?:出身|生まれ)")

# B の事実 → 質問の文型（{X} は「Aの作者」などの言い方）。答えは事実から機械的に決める
ATTR_T = {
    "birth": ["{X}が生まれたのは何年ですか？", "{X}は何年生まれですか？", "{X}の生年は何年ですか？"],
    "death": ["{X}が亡くなったのは何年ですか？", "{X}は何年に亡くなりましたか？"],
    "event": ["{X}が{V}たのは何年ですか？", "{X}は何年に{V}ましたか？"],
    "pref": ["{X}はどの都道府県にありますか？", "{X}の所在地はどの都道府県ですか？"],
    "birthplace": ["{X}の出身地はどの都道府県ですか？", "{X}はどの都道府県の出身ですか？"],
    # sft03: 答えを資料の表記のまま全部書く問い（検証で「生年月日は？」に年だけ、「出身地は？」に県だけを答える誤りが多かった）
    "birth_date": ["{X}の生年月日はいつですか？", "{X}が生まれたのはいつですか？", "{X}はいつ生まれましたか？"],
    "death_date": ["{X}が亡くなったのはいつですか？", "{X}の没年月日はいつですか？"],
    "birthplace_full": ["{X}の出身地はどこですか？", "{X}はどこの出身ですか？"],
}
WHO_T = {"person": ["{X}は誰ですか？", "{X}は誰でしょうか？"], "org": ["{X}はどこですか？", "{X}は何という名前ですか？"]}

def _a_ok(aid):
    nm = display_name(aid)
    return (aid not in EXCLUDE_AIDS and 2 <= len(nm) <= 30 and not _junk_name(norm_text(nm))
            and len(TITLE_LOOKUP.get(norm_text(nm), [])) == 1 and not re.search(r"[と、？?「」（）]", nm)
            and not re.search(r"(一覧|参加チーム|賞|大会|選手権|シーズン|オリンピック|ワールドカップ|年の)", nm))   # 一覧・賞・大会の記事は「Aの監督」などにならない

# ---- 記事Aの先頭チャンクから関係を取り出す ----
RELS = []   # (A, 関係名, B, 言い方, A の先頭チャンク, B の種類)
_rel_seen = set()
for _s in range(0, len(_lead_cids), 2000):
    for _aid, _lead in zip(range(_s, _s + 2000), get_chunks(_lead_cids[_s:_s + 2000])):
        _head = _lead["text"][:500]
        _a_good, _a_person = None, None
        for name, rx, side, kind, phrase, a_kind in REL:
            for m in rx.finditer(_head):
                b = (_b_from_end if side == "end" else _b_from_start)(m.group("seg"))
                if b is None or b == _aid or b in EXCLUDE_AIDS:
                    continue
                fb = FACT_OF[b]
                if (kind == "person") != ("birth" in fb):
                    continue
                if _a_good is None:
                    _a_good = _a_ok(_aid)
                if not _a_good:
                    break
                if _a_person is None:   # A が人物か: 先頭の「（1950年1月2日 - ）は、」の形（[sft2.3] の _LIFE）か、生年を取り出した記事
                    _a_person = bool(_LIFE.match(_head)) or "birth" in FACT_OF.get(_aid, {})
                if (a_kind == "person") != _a_person:
                    continue
                nb, na = norm_text(fb["name"]), norm_text(display_name(_aid))
                if nb in na or na in nb or nb not in norm_text(_lead["text"]):
                    continue
                key = (_aid, name, b)
                if key in _rel_seen:
                    continue
                _rel_seen.add(key)
                RELS.append((_aid, name, b, phrase, int(_lead["chunk_id"]), kind))
            if _a_good is False:
                break
print("[bridge] 関係 %d（%.0f s）: %s" % (len(RELS), time.time() - t0, dict(Counter(r[1] for r in RELS))))

# B の出身地（都道府県）: 人物の先頭チャンクの「◯◯県◯◯市出身」「◯◯県に生まれる」
_need_bp = sorted({r[2] for r in RELS if r[5] == "person"})
BIRTHPLACE = {}
for _s in range(0, len(_need_bp), 2000):
    _ids = _need_bp[_s:_s + 2000]
    for _b, _c in zip(_ids, get_chunks([FACT_OF[b]["cid"] for b in _ids])):
        m = _BIRTHPLACE.search(_c["text"][:300])
        if m:
            BIRTHPLACE[_b] = (m.group(2), m.group(1))   # （都道府県, 市区町村まで書かれた形）

def _attr_question(k, X, fb, b):
    t = _rb.choice(ATTR_T[k])
    if k == "event":
        return t.format(X=X, V=EV_VERB[fb["event"][0]]), "%d年" % fb["event"][1]
    if k in ("birth", "death"):
        return t.format(X=X), "%d年" % fb[k][0]
    if k in ("birth_date", "death_date"):
        y, mo, d = fb[k.split("_")[0]]
        return t.format(X=X), "%d年%d月%d日" % (y, mo, d)
    if k == "pref":
        return t.format(X=X), fb["pref"]
    if k == "birthplace_full":
        return t.format(X=X), BIRTHPLACE[b][1]
    return t.format(X=X), BIRTHPLACE[b][0]

def _full_date_ok(fb, k):
    v = fb.get(k)
    return bool(v) and len(v) == 3 and all(int(x) > 0 for x in v)

# ---- 問題を作る（B ごとに3問まで・A ごとに2問まで。関係の種類が偏らないように順に回す） ----
def _bridge_items(n_bridge, n_rel1):
    by_rel = defaultdict(list)
    for r in RELS:
        by_rel[r[1]].append(r)
    for v in by_rel.values():
        _rb.shuffle(v)
    per_b, per_a, idx = Counter(), Counter(), Counter()
    turn = 0
    bridge, rel1, seen_q = [], [], set()
    rels = sorted(by_rel)
    while len(bridge) < n_bridge or len(rel1) < n_rel1:
        progressed = False
        for name in rels:
            lst = by_rel[name]
            if idx[name] >= len(lst):
                continue
            progressed = True
            a, _, b, phrase, c1, kind = lst[idx[name]]
            idx[name] += 1
            if per_b[b] >= 3 or per_a[a] >= 2:
                continue
            fb = FACT_OF[b]
            X = phrase.format(A=display_name(a))
            made = False
            # 4組に1組は1段の問題を先に作る（1段の問題が足りているときは2段だけ）
            order = ("rel1", "bridge") if (len(rel1) < n_rel1 and turn % 4 == 3) else ("bridge", "rel1")
            turn += 1
            for what in order:
                if made:
                    break
                if what == "bridge" and len(bridge) < n_bridge:
                    attrs = [k for k in ("birth", "death", "event", "pref") if k in fb] + (["birthplace"] if b in BIRTHPLACE else [])
                    # sft03: 日付・出身地は、資料の表記のまま全部答える問いを同じ重みで足す
                    attrs += [k + "_date" for k in ("birth", "death") if _full_date_ok(fb, k)]
                    if b in BIRTHPLACE and BIRTHPLACE[b][1] != BIRTHPLACE[b][0]:
                        attrs.append("birthplace_full")
                    if attrs:
                        k = _rb.choice(attrs)
                        q, ans = _attr_question(k, X, fb, b)
                        if q not in seen_q and norm_text(fb["name"]) not in norm_text(q):
                            seen_q.add(q)
                            bridge.append(_item("bridge_" + k, q, ans, [c1, fb["cid"]], fb["cid"], [a, b]))
                            made = True
                if what == "rel1" and len(rel1) < n_rel1:
                    q = _rb.choice(WHO_T[kind]).format(X=X)
                    if q not in seen_q:
                        seen_q.add(q)
                        rel1.append(_item("rel1_" + name, q, fb["name"], [c1], c1, [a, b]))
                        made = True
            if made:
                per_b[b] += 1
                per_a[a] += 1
        if not progressed:
            break
    return bridge, rel1

BRIDGE, REL1 = _bridge_items(SFT_N_BRIDGE, SFT_N_REL1)
print("[bridge] 2段 %d / 1段 %d（%.0f s）" % (len(BRIDGE), len(REL1), time.time() - t0))
print("  2段の内訳:", dict(Counter(r["qtype"] for r in BRIDGE)))
print("  1段の内訳:", dict(Counter(r["qtype"] for r in REL1)))
_rel_name = {(x[0], x[2]): x[1] for x in RELS}
print("  2段の関係の内訳:", dict(Counter(_rel_name[(r["src"][0], r["src"][1])] for r in BRIDGE)))
for r in BRIDGE[:12] + REL1[:4]:
    print("  例:", r["qtype"], "|", r["question"], "→", r["answer"])

QA_ITEMS = QA_ITEMS + BRIDGE + REL1
# 学習用の全問を検索の対象にする（[sft2.4] と同じ作り方。[step3.1]〜[step5.1] はこの後に実行する）
TARGET_QUESTIONS = [{"q_id": "sft_%05d" % i, "question": r["question"]} for i, r in enumerate(SFT_ITEMS + QA_ITEMS)]
print("[bridge] 学習用の問題の合計 %d（合成 %d・許可データと橋渡し %d）" % (len(TARGET_QUESTIONS), len(SFT_ITEMS), len(QA_ITEMS)))
