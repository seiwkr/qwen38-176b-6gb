"""Build data/selfgen/tasks_*.jsonl: prompts for the local worker (research TODO A2/C/D2).  Deterministic (seeded).
  distill : 300 mixed prompts (Japanese writing, logic, arithmetic, code, explanation) -> the quantized model's own outputs
  memory  : 100 synthetic facts (fictional people/places/dates) + paraphrase / multi-hop questions, for the memory-embedding study (C)
  think   : 100 reasoning problems asked with thinking on, to measure reasoning length (D2)"""
import json, random, pathlib
random.seed(7)
OUT = pathlib.Path(r".\data\selfgen"); OUT.mkdir(parents=True, exist_ok=True)

topics = ["リモートワーク", "再生可能エネルギー", "データベースの正規化", "睡眠と記憶", "都市の公共交通", "量子コンピュータ", "発酵食品",
          "オープンソースの運営", "気候変動の適応策", "プログラミング教育", "港湾の物流", "古代ローマの水道", "機械学習の評価指標",
          "小規模農業", "図書館の電子化", "地震への備え", "サイバーセキュリティの基本", "ロボット掃除機の仕組み", "日本の祭り", "宇宙望遠鏡"]
styles = ["300字で要約するつもりで説明してください。", "メリットとデメリットを箇条書きで挙げてください。", "中学生にも分かるように説明してください。",
          "専門家向けに、論点を3つに絞って述べてください。", "具体例を2つ挙げて説明してください。", "よくある誤解を3つ訂正してください。"]
distill = []
for i in range(120):
    distill.append(("write", f"{random.choice(topics)}について、{random.choice(styles)}"))
for i in range(60):
    a, b, c = random.randint(12, 98), random.randint(3, 40), random.randint(2, 9)
    distill.append(("math", f"次を計算して、途中式も示してください。({a} + {b}) × {c} − {a}÷2 は？ ただし割り切れない場合は小数で。"))
for i in range(60):
    n = random.choice([3, 4, 5])
    names = random.sample(["アキラ", "ミナ", "ケンジ", "サクラ", "ハルト", "ユイ", "ソウタ"], n)
    distill.append(("logic", f"{'、'.join(names)}の{n}人が一列に並んでいます。{names[0]}は{names[1]}より前、{names[-1]}は最後尾ではありません。可能な並びを一つ挙げ、理由も説明してください。"))
fn = ["文字列を逆順にする", "リストの重複を取り除く", "二分探索を行う", "フィボナッチ数を求める", "素数判定を行う", "CSVを辞書のリストに読み込む",
      "単語の出現頻度を数える", "二つの配列の共通部分を返す", "括弧の対応を判定する", "日付の差の日数を求める"]
for i in range(60):
    distill.append(("code", f"Pythonで{random.choice(fn)}関数を書き、使用例とテストを1つ付けてください。"))
random.shuffle(distill)

surn = ["青木", "石田", "上野", "小川", "加藤", "北村", "久保", "近藤", "斎藤", "園田", "高橋", "田村", "中島", "野口", "橋本"]
givn = ["晴", "蓮", "葵", "結衣", "陽菜", "颯", "湊", "凛", "大和", "美咲"]
place = ["霧ヶ原町", "白浜市", "三日月村", "北鶴区", "緑ヶ丘", "深川浦", "朝霞台", "桜坂", "風間島", "青嵐谷"]
jobs = ["陶芸家", "気象予報士", "測量技師", "養蜂家", "翻訳者", "天文学者", "寿司職人", "造園家", "楽器職人", "司書"]
memory = []
for i in range(100):
    nm = random.choice(surn) + random.choice(givn); pl = random.choice(place); jb = random.choice(jobs)
    yr = random.randint(1962, 2001); pet = random.choice(["柴犬", "三毛猫", "オウム", "ウサギ", "亀"])
    fact = f"{nm}さんは{pl}に住む{jb}で、{yr}年生まれ。{pet}を飼っている。"
    qs = [f"{nm}さんの職業は何ですか。", f"{pl}に住んでいる{jb}の名前を教えてください。", f"{nm}さんは何年生まれですか。", f"{nm}さんが飼っている動物は何ですか。"]
    memory.append({"id": f"mem{i:03d}", "fact": fact, "questions": qs, "answers": [jb, nm, str(yr), pet]})
(OUT / "memory_facts.json").write_text(json.dumps(memory, ensure_ascii=False, indent=1), encoding="utf-8")

think = []
for i in range(50):
    a, b, c = random.randint(5, 30), random.randint(5, 30), random.randint(2, 6)
    think.append(("think_math", f"りんごが{a}個、みかんが{b}個あります。毎日りんごを{c}個ずつ食べ、みかんは2日ごとに1個増えます。みかんがりんごより多くなるのは何日後ですか。考えてから答えてください。"))
for i in range(50):
    n = random.choice([4, 5, 6])
    think.append(("think_logic", f"{n}つの箱があり、1つだけに宝が入っています。各箱のメモは「宝はこの箱にある」「宝は隣の箱にない」等と書かれ、ちょうど1つだけが真です。箱の並びを自分で決めて、一意に宝の箱が決まる問題を作り、解いてください。"))

def dump(name, rows):
    with open(OUT / f"tasks_{name}.jsonl", "w", encoding="utf-8") as f:
        for i, (tag, p) in enumerate(rows):
            f.write(json.dumps({"id": f"{name}{i:04d}", "tag": tag, "prompt": p}, ensure_ascii=False) + "\n")
    print(name, len(rows))
dump("distill", distill); dump("think", think)
mem_rows = []
for m in memory:
    mem_rows.append(("mem_para", f"次の事実を踏まえて、質問に一言で答えてください。事実: {m['fact']} 質問: {m['questions'][0]}"))
dump("memctl", mem_rows)   # control with the fact in the context (the ceiling a memory method must approach)
