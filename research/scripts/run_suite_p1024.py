import sys, json, bench_jp_logic_suite as b
tag = sys.argv[1]; n = int(sys.argv[2])
for i in range(n):
    r = b.run_suite(port=8080, puzzle_max_tokens=1024, puzzle_prompt="v2", ctx_max_tokens=320)
    row = {t: (v['passed'], v.get('decode_tok_s')) for t, v in r['tasks'].items()}
    print(json.dumps({"tag": tag, "run": i, "passed": r['passed_count'], "avg": r['avg_fresh_decode_tok_s'], "code": r['code_decode_tok_s'], "tasks": row}, ensure_ascii=False), flush=True)
print("done", flush=True)
