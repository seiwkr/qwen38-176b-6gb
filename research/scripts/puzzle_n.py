import re, sys, bench_jp_logic_suite as b
tag, n = sys.argv[1], int(sys.argv[2])
msgs=[{"role":"system","content":b.PUZZLE_SYSTEM["v1"]},{"role":"user","content":(
"佐藤・鈴木・高橋・田中の4人がテストを受け、同点なしで1位から4位までの順位がつきました。\n次の4つの条件から全員の順位を特定してください。\n条件1：佐藤は高橋より順位が高い。\n条件2：田中は1位でも4位でもない。\n条件3：鈴木は田中よりちょうど1つ下の順位である。\n条件4：高橋は鈴木より順位が高い。")}]
ok=lambda c: bool(re.search(r"1位[:：]?\s*佐藤.*2位[:：]?\s*高橋.*3位[:：]?\s*田中.*4位[:：]?\s*鈴木", c, re.S))
res=[]
for i in range(n):
    r=b.chat_call(8080, msgs, max_tokens=512, timeout_s=120)
    res.append(ok(r["content"])); print(tag, i, res[-1], r.get("completion_tokens"), flush=True)
print(tag, "pass", sum(res), "of", n, flush=True)
