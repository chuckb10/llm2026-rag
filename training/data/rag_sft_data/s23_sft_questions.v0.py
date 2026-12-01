# [sft2.3 sft-questions]（学習データ作成用ノートブックだけのセル）
# 配布チャンクの「記事の先頭チャンク」から、生没年月日・設立などの年・都道府県・職業を正規表現で機械的に取り出し、
# 2つの記事を比べる質問（どちら / はい・いいえ）と、1つの記事についての短答の質問を、決まった文型で機械的に作る。
# 正解も取り出した値から機械的に決める。人手で作った問題・解答は使わない。
import random
from collections import defaultdict, Counter

_rng = random.Random(SFT_SEED)

def _junk_name(key):
    # [step5.1] の is_junk_title と同じ規則（このセルは [step5.1] より前に実行するので、ここにも置く）
    return (len(key) < 2 or re.fullmatch(r"[0-9]+(年|月|日|年代|世紀|月[0-9]+日)?", key) is not None
            or re.fullmatch(r"[ぁ-ゖー]{1,4}", key) is not None)

def display_name(aid):
    # 質問文に書く名前: 記事名の末尾の「 (映画)」のような曖昧さ回避の括弧を外す
    return re.sub(r"\s*\([^()]+\)$", "", TI["title"][aid]).strip()

PREFS = ("北海道 青森県 岩手県 宮城県 秋田県 山形県 福島県 茨城県 栃木県 群馬県 埼玉県 千葉県 東京都 神奈川県 新潟県 富山県 "
         "石川県 福井県 山梨県 長野県 岐阜県 静岡県 愛知県 三重県 滋賀県 京都府 大阪府 兵庫県 奈良県 和歌山県 鳥取県 島根県 "
         "岡山県 広島県 山口県 徳島県 香川県 愛媛県 高知県 福岡県 佐賀県 長崎県 熊本県 大分県 宮崎県 鹿児島県 沖縄県").split()
_DATE = r"(\d{3,4})年(\d{1,2})月(\d{1,2})日"
# 人物の先頭の括弧: 「山田太郎（やまだ たろう、1950年1月2日 - 2010年3月4日）は、」
_PAREN = r"(?:（[^（）]*）)?"   # 「1898年1月10日（グレゴリオ暦1月23日）」のような日付の後の括弧
_LIFE = re.compile(r"^[^（。]{1,60}（(?:[^（）]|（[^（）]*）){0,120}?" + _DATE + _PAREN + r"\s*[-‐–—－]\s*(?:" + _DATE + _PAREN + r")?\s*）\s*は、")
# 「）は、日本の俳優、歌手。」の説明部分
_DESC = re.compile(r"）は、([^。]{2,80})(?:である)?。")
# 設立・開業など: 「1950年4月1日に設立」「1950年に開業した」
_EVENT_VERBS = "設立|創立|創設|創業|開業|開館|開校|開園|創刊|発足|竣工|開通|開設|開局|放送開始|公開|発売|結成"
_EVENT = re.compile(r"(\d{4})年(?:(\d{1,2})月)?(?:(\d{1,2})日)?(?:に|、)?(" + _EVENT_VERBS + r")")
# 出来事は動詞ごとに別の種類として扱う（「創業」と「設立」のように意味が違う語をまとめると、答えが曖昧になる）
_EVENT_CLASS = {v: v for v in _EVENT_VERBS.split("|")}
_PREF_AT = re.compile(r"(" + "|".join(PREFS) + r")[^。、]{0,20}?(にある|に位置する|に所在する|に本社|に本店|を本拠地|をホームタウン)")

def extract_facts(aid, lead):
    text = lead["text"]
    head = text[:400]
    f = {"aid": aid, "name": display_name(aid), "cid": int(lead["chunk_id"])}
    m = _LIFE.match(head)
    if m:
        g = m.groups()
        f["birth"] = (int(g[0]), int(g[1]), int(g[2]))
        if g[3]:
            f["death"] = (int(g[3]), int(g[4]), int(g[5]))
    d = _DESC.search(head)
    if d and m:
        desc = d.group(1)
        n = re.match(r"([^、。の（）「」]{2,10})の", desc)   # 「日本の俳優」の「日本」（国かどうかは後で数で決める）
        if n:
            f["nation"] = n.group(1)
            desc = desc[n.end():]
        jobs = [j.strip() for j in re.split(r"[、・]", desc) if 1 < len(j.strip()) <= 8]
        if jobs:
            f["jobs"] = jobs
    if not m:
        e = _EVENT.search(head)
        if e:
            f["event"] = (_EVENT_CLASS[e.group(4)], int(e.group(1)), int(e.group(2) or 0), int(e.group(3) or 0))
        p = _PREF_AT.search(head)
        if p:
            f["pref"] = p.group(1)
    return f

t0 = time.time()
_lead_cids = [int(TI["cids"][aid][0]) for aid in range(len(TI["title"]))]
FACTS = []
for _s in range(0, len(_lead_cids), 2000):
    for _aid, _lead in zip(range(_s, _s + 2000), get_chunks(_lead_cids[_s:_s + 2000])):
        _f = extract_facts(_aid, _lead)
        _nm = _f["name"]
        # 質問文の中で名前の切れ目が分からなくなるもの（「と」「、」を含む名前など）は使わない
        if len(_f) > 3 and 2 <= len(_nm) <= 20 and not _junk_name(norm_text(_nm)) and not re.search(r"[と、？?「」『』（）]", _nm):
            FACTS.append(_f)
# 同じ表記の名前が複数の記事にあるものは、質問文から記事を決められないので除く
_name_count = Counter(norm_text(f["name"]) for f in FACTS)
FACTS = [f for f in FACTS if _name_count[norm_text(f["name"])] == 1 and len(TITLE_LOOKUP.get(norm_text(f["name"]), [])) == 1]
# 国: 説明の先頭の「◯◯の」が20記事以上に出るものだけを国（地域）とみなす。職業からは国の名前と成人向けの語を除く
for f in FACTS:
    if "nation" in f:
        f["nation"] = re.sub(r"出身$", "", f["nation"])
        if re.search(r"(軍|[都道府県市区町村])$", f["nation"]):
            del f["nation"]
_nat_count = Counter(f["nation"] for f in FACTS if "nation" in f)
NATIONS = {k for k, v in _nat_count.items() if v >= 20}
for f in FACTS:
    if "nation" in f and f["nation"] not in NATIONS:
        del f["nation"]
    if "jobs" in f:
        f["jobs"] = [j for j in f["jobs"] if j not in _nat_count and "AV" not in j and not re.search(r"[0-9０-９出身生まれ]", j)]
        if not f["jobs"]:
            del f["jobs"]
print("[sft-questions] 事実を取り出した記事 %d（%.0f s）: birth %d / death %d / jobs %d / event %d / pref %d" % (
    len(FACTS), time.time() - t0, sum("birth" in f for f in FACTS), sum("death" in f for f in FACTS),
    sum("jobs" in f for f in FACTS), sum("event" in f for f in FACTS), sum("pref" in f for f in FACTS)))
print("  国とみなした語: %d（上位 %s）" % (len(NATIONS), [k for k, _ in _nat_count.most_common(8)]))

# ---- 質問の文型 ----
# {A}{B} は質問文での2つの名前（どちらが先に来るかは半々）。{X} は A か B のどちらか。答えは取り出した値から機械的に決める。
SFT_YES_NO = ("YES", "NO")       # [step7.1] の YES_NO と同じ表記（[step7.3 sft-export] で確かめる）
# 出来事の書き方: 名詞（「設立が先なのは」）と動詞（「設立された」）
EV_NOUN = {v: v for v in _EVENT_VERBS.split("|")}
EV_VERB = {"設立": "設立され", "創立": "創立され", "創設": "創設され", "創業": "創業し", "開業": "開業し", "開館": "開館し",
           "開校": "開校し", "開園": "開園し", "創刊": "創刊され", "発足": "発足し", "竣工": "竣工し", "開通": "開通し",
           "開設": "開設され", "開局": "開局し", "放送開始": "放送を開始し", "公開": "公開され", "発売": "発売され", "結成": "結成され"}
assert set(EV_VERB) == set(EV_NOUN)

T = {
    # どちら型（答えは名前）。"early" は日付が早い方、"late" は遅い方
    "birth_which": [("{A}と{B}では、どちらが先に生まれましたか？", "early"), ("{A}と{B}のうち、年上なのはどちらですか？", "early"),
                    ("{A}と{B}はどちらが年下ですか？", "late"), ("{A}と{B}では、どちらが後に生まれましたか？", "late"),
                    ("{A}と{B}、先に生まれたのは？", "early"), ("{A}と{B}で、生年月日が遅いのは誰ですか？", "late")],
    "death_which": [("{A}と{B}では、どちらが先に亡くなりましたか？", "early"), ("{A}と{B}のうち、後に亡くなったのはどちらですか？", "late")],
    "life_which": [("{A}と{B}では、どちらが長生きしましたか？", "long"), ("{A}と{B}のうち、亡くなったときの年齢が若いのはどちらですか？", "short")],
    "event_which": [("{A}と{B}では、どちらが先に{V}ましたか？", "early"), ("{A}と{B}のうち、後に{V}たのはどちらですか？", "late"),
                    ("{A}と{B}、{N}が早いのは？", "early"), ("{A}と{B}で、{N}が新しいのはどちらですか？", "late")],
    # はい/いいえ型
    "birth_yn": [("{A}は{B}より先に生まれましたか？", "a_early"), ("{A}は{B}より年上ですか？", "a_early"),
                 ("{A}は{B}より年下ですか？", "a_late"), ("{A}と{B}は同じ年に生まれましたか？", "same_year"),
                 ("{A}と{B}は{X}のほうが生まれが早いですか？", "x_early"), ("{A}と{B}、先に生まれたのは{X}ですか？", "x_early")],
    "event_yn": [("{A}は{B}より先に{V}ましたか？", "a_early"), ("{A}と{B}、{N}が先なのは{X}ですか？", "x_early"),
                 ("{A}と{B}は同じ年に{V}ましたか？", "same_year")],
    # job_yn（「どちらも◯◯ですか」）は作らない: 説明文に職業が書かれていないことは「その職業ではない」根拠にならない
    # nation_yn（「同じ国の出身ですか」）は作らない: 説明文の「◯◯の」には時代名（江戸時代）や別名（アメリカ／アメリカ合衆国）が混ざり、いいえの正解が誤る
    "pref_yn": [("{A}と{B}は同じ都道府県にありますか？", "same"), ("{A}と{B}はどちらも{P}にありますか？", "both"),
                ("{A}と{B}、それぞれの所在地の都道府県は同じですか？", "same")],
    "pref_which": [("{A}と{B}のうち、{P}にあるのはどちらですか？", "in"), ("{A}と{B}、{P}にあるのは？", "in")],
    # その他（短答）
    "gap_other": [("{L}が生まれたのは、{E}が生まれた何年後ですか？", "birth"), ("{L}が{V}たのは、{E}が{V}た何年後ですか？", "event")],
    "single": [("{A}が生まれたのは何年ですか？", "birth"), ("{A}が亡くなったのは何年ですか？", "death"),
               ("{A}はどの都道府県にありますか？", "pref"), ("{A}が{V}たのは何年ですか？", "event")],
}

def _days(d):
    y, m, dd = d
    return y * 372 + m * 31 + dd   # 前後の比較だけに使う（暦の正確さは要らない）

def _age_days(f):
    return _days(f["death"]) - _days(f["birth"])

def _shuffle2(a, b):
    return (a, b) if _rng.random() < 0.5 else (b, a)

_POS = Counter()

def _order(win, a, b, key):
    # 名前で答える質問は、答えが質問文の前の名前になるか後の名前になるかを、型ごとに交互にして半々にする
    other = b if win is a else a
    _POS[key] += 1
    return (win, other) if _POS[key] % 2 else (other, win)

def _q(qtype, question, answer, evid, ans_cid, src):
    return {"question": question, "answer": answer, "qtype": qtype,
            "evidence": [int(c) for c in evid], "answer_chunk": int(ans_cid), "src": src}

def make_questions(n_total):
    born = [f for f in FACTS if "birth" in f]
    dead = [f for f in FACTS if "death" in f]
    ev = defaultdict(list)
    for f in FACTS:
        if "event" in f:
            ev[f["event"][0]].append(f)
    ev = {k: v for k, v in ev.items() if len(v) >= 30}
    ev_all = [f for v in ev.values() for f in v]
    pref = [f for f in FACTS if "pref" in f]
    by_pref = defaultdict(list)
    for f in pref:
        by_pref[f["pref"]].append(f)
    by_job = defaultdict(list)
    for f in FACTS:
        for j in f.get("jobs", []):
            by_job[j].append(f)
    common_jobs = [j for j, v in by_job.items() if len(v) >= 30]
    by_nat = defaultdict(list)
    for f in FACTS:
        if "nation" in f:
            by_nat[f["nation"]].append(f)
    nats = [k for k, v in by_nat.items() if len(v) >= 20]
    by_year = defaultdict(list)
    for f in born:
        by_year[f["birth"][0]].append(f)
    same_years = [y for y, v in by_year.items() if len(v) >= 2]

    def person_pair(pool, cond, need):
        # 6割は同じ職業どうしで組む（同じ職業の人どうしを比べる質問も作る）
        for _ in range(100):
            if _rng.random() < 0.6 and common_jobs:
                cand = [f for f in by_job[_rng.choice(common_jobs)] if all(k in f for k in need)]
            else:
                cand = pool
            if len(cand) < 2:
                continue
            a, b = _rng.sample(cand, 2)
            if a["aid"] != b["aid"] and cond(a, b):
                return _shuffle2(a, b)
        return None

    def gen(key):
        t, mode = _rng.choice(T[key])
        if key in ("birth_which", "death_which", "life_which"):
            field = {"birth_which": "birth", "death_which": "death", "life_which": "death"}[key]
            need = ("birth", "death") if field == "death" else ("birth",)
            pool = dead if field == "death" else born
            val = (lambda f: _age_days(f)) if key == "life_which" else (lambda f: f[field])
            p = person_pair(pool, (lambda a, b: _days(a[field]) != _days(b[field])) if key != "life_which"
                            else (lambda a, b: abs(_age_days(a) - _age_days(b)) >= 372), need)
            if p is None:
                return None
            a, b = p
            pick_min = mode in ("early", "short")
            win = min(p, key=val) if pick_min else max(p, key=val)
            a, b = _order(win, a, b, key)
            return _q(key, t.format(A=a["name"], B=b["name"]), win["name"], [a["cid"], b["cid"]], win["cid"], [a["aid"], b["aid"]])
        if key == "birth_yn":
            need = ("birth",)
            if mode == "same_year" and _rng.random() < 0.5:
                y = _rng.choice(same_years)
                p = person_pair(by_year[y], lambda a, b: a["birth"][0] == y and b["birth"][0] == y and a["birth"] != b["birth"], need)
            else:
                p = person_pair(born, lambda a, b: a["birth"][0] != b["birth"][0], need)
            if p is None:
                return None
            a, b = p
            x = _rng.choice(p)
            other = b if x is a else a
            yes = {"a_early": a["birth"] < b["birth"], "a_late": a["birth"] > b["birth"],
                   "same_year": a["birth"][0] == b["birth"][0], "x_early": x["birth"] < other["birth"]}[mode]
            bad = {"a_early": b, "a_late": b, "same_year": b, "x_early": other}[mode] if not yes else x if mode == "x_early" else a
            return _q(key, t.format(A=a["name"], B=b["name"], X=x["name"]), SFT_YES_NO[0] if yes else SFT_YES_NO[1],
                      [a["cid"], b["cid"]], bad["cid"], [a["aid"], b["aid"]])
        if key in ("event_which", "event_yn", "gap_other") and (key != "gap_other" or mode == "event"):
            if not ev:
                return None
            cls = _rng.choice(list(ev))
            pool = ev[cls]
            if key == "event_yn" and mode == "same_year" and _rng.random() < 0.5:
                y = _rng.choice(pool)["event"][1]
                pool = [f for f in pool if f["event"][1] == y]
                cond = lambda a, b: True
            else:
                cond = lambda a, b: a["event"][1] != b["event"][1]
            if len(pool) < 2:
                return None
            for _ in range(50):
                a, b = _rng.sample(pool, 2)
                if cond(a, b):
                    break
            else:
                return None
            a, b = _shuffle2(a, b)
            V, N = EV_VERB[cls], EV_NOUN[cls]
            if key == "event_which":
                win = min((a, b), key=lambda f: f["event"][1:]) if mode == "early" else max((a, b), key=lambda f: f["event"][1:])
                a, b = _order(win, a, b, key)
                return _q(key, t.format(A=a["name"], B=b["name"], V=V, N=N), win["name"], [a["cid"], b["cid"]], win["cid"], [a["aid"], b["aid"]])
            if key == "gap_other":
                e, l = sorted((a, b), key=lambda f: f["event"][1])
                return _q(key, t.format(L=l["name"], E=e["name"], V=V), "%d年後" % (l["event"][1] - e["event"][1]),
                          [a["cid"], b["cid"]], l["cid"], [a["aid"], b["aid"]])
            x = _rng.choice((a, b))
            other = b if x is a else a
            yes = {"a_early": a["event"][1:] < b["event"][1:], "x_early": x["event"][1:] < other["event"][1:],
                   "same_year": a["event"][1] == b["event"][1]}[mode]
            bad = (x if mode == "x_early" else a) if yes else (other if mode == "x_early" else b)
            return _q(key, t.format(A=a["name"], B=b["name"], X=x["name"], V=V, N=N), SFT_YES_NO[0] if yes else SFT_YES_NO[1],
                      [a["cid"], b["cid"]], bad["cid"], [a["aid"], b["aid"]])
        if key == "gap_other":   # mode == "birth"
            need = ("birth",)
            p = person_pair(born, lambda a, b: a["birth"][0] != b["birth"][0], need)
            if p is None:
                return None
            e, l = sorted(p, key=lambda f: f["birth"])
            return _q(key, t.format(L=l["name"], E=e["name"]), "%d年後" % (l["birth"][0] - e["birth"][0]),
                      [e["cid"], l["cid"]], l["cid"], [e["aid"], l["aid"]])
        if key == "job_yn":
            if not common_jobs:
                return None
            j = _rng.choice(common_jobs)
            a = _rng.choice(by_job[j])
            b = _rng.choice(by_job[j]) if _rng.random() < 0.5 else _rng.choice([f for f in _rng.sample(FACTS, 50) if "jobs" in f] or [a])
            if a is b:
                return None
            a, b = _shuffle2(a, b)
            lack = [f for f in (a, b) if j not in f.get("jobs", [])]
            return _q(key, t.format(A=a["name"], B=b["name"], J=j), SFT_YES_NO[1] if lack else SFT_YES_NO[0],
                      [a["cid"], b["cid"]], (lack[0] if lack else a)["cid"], [a["aid"], b["aid"]])
        if key == "nation_yn":
            if len(nats) < 2:
                return None
            C = _rng.choice(nats)
            a = _rng.choice(by_nat[C])
            b = _rng.choice(by_nat[C]) if _rng.random() < 0.5 else _rng.choice(by_nat[_rng.choice(nats)])
            if a is b:
                return None
            a, b = _shuffle2(a, b)
            yes = a["nation"] == b["nation"] if mode == "same" else (a["nation"] == C and b["nation"] == C)
            lack = [f for f in (a, b) if f["nation"] != C] if mode == "both" else ([] if yes else [b])
            return _q(key, t.format(A=a["name"], B=b["name"], C=C), SFT_YES_NO[0] if yes else SFT_YES_NO[1],
                      [a["cid"], b["cid"]], (lack[0] if lack else a)["cid"], [a["aid"], b["aid"]])
        if key in ("pref_yn", "pref_which"):
            prefs = [k for k, v in by_pref.items() if len(v) >= 5]
            if len(prefs) < 2:
                return None
            P = _rng.choice(prefs)
            a = _rng.choice(by_pref[P])
            if key == "pref_which" or _rng.random() >= 0.5:
                b = _rng.choice(by_pref[_rng.choice([k for k in prefs if k != P])])
            else:
                b = _rng.choice(by_pref[P])
            if a is b:
                return None
            a, b = _shuffle2(a, b)
            if key == "pref_which":
                win = a if a["pref"] == P else b
                a, b = _order(win, a, b, key)
                return _q(key, t.format(A=a["name"], B=b["name"], P=P), win["name"], [a["cid"], b["cid"]], win["cid"], [a["aid"], b["aid"]])
            if mode == "both":
                P2 = _rng.choice((a["pref"], b["pref"]))
                lack = [f for f in (a, b) if f["pref"] != P2]
                return _q(key, t.format(A=a["name"], B=b["name"], P=P2), SFT_YES_NO[1] if lack else SFT_YES_NO[0],
                          [a["cid"], b["cid"]], (lack[0] if lack else a)["cid"], [a["aid"], b["aid"]])
            yes = a["pref"] == b["pref"]
            return _q(key, t.format(A=a["name"], B=b["name"]), SFT_YES_NO[0] if yes else SFT_YES_NO[1],
                      [a["cid"], b["cid"]], (a if yes else b)["cid"], [a["aid"], b["aid"]])
        if key == "single":
            pool = {"birth": born, "death": dead, "pref": pref, "event": ev_all}[mode]
            if not pool:
                return None
            a = _rng.choice(pool)
            if mode == "event":
                q, ans = t.format(A=a["name"], V=EV_VERB[a["event"][0]]), "%d年" % a["event"][1]
            else:
                q = t.format(A=a["name"])
                ans = {"birth": lambda: "%d年" % a["birth"][0], "death": lambda: "%d年" % a["death"][0], "pref": lambda: a["pref"]}[mode]()
            return _q(key, q, ans, [a["cid"]], a["cid"], [a["aid"]])
        return None

    out, seen = [], set()
    for key, ratio in SFT_MIX.items():
        n = int(round(n_total * ratio))
        made = tries = 0
        while made < n and tries < n * 50:   # 作れない型で止まらないように試行回数に上限を置く
            tries += 1
            r = gen(key)
            if r is None or r["question"] in seen:
                continue
            seen.add(r["question"])
            out.append(r)
            made += 1
        if made < n:
            print("  [注意] %s は %d / %d 問しか作れなかった" % (key, made, n))
    _rng.shuffle(out)
    for i, r in enumerate(out):
        r["q_id"] = "sft_%05d" % i
    return out

SFT_ITEMS = make_questions(SFT_N_QUESTIONS)
TARGET_QUESTIONS = [{"q_id": r["q_id"], "question": r["question"]} for r in SFT_ITEMS]
print("[sft-questions] 質問 %d: %s" % (len(SFT_ITEMS), dict(Counter(r["qtype"] for r in SFT_ITEMS))))
print("  はい/いいえの内訳:", dict(Counter(r["answer"] for r in SFT_ITEMS if r["answer"] in SFT_YES_NO)))
_names_first = [r for r in SFT_ITEMS if r["answer"] not in SFT_YES_NO and len(r["src"]) == 2 and r["qtype"] != "gap_other"]
print("  名前で答える質問の答えが、質問文で先に出る名前か: 先 %d / 後 %d" % (
    sum(r["question"].startswith(r["answer"]) for r in _names_first), sum(not r["question"].startswith(r["answer"]) for r in _names_first)))
for r in SFT_ITEMS[:16]:
    print("  例:", r["question"], "→", r["answer"])