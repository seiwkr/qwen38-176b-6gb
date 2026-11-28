"""Drive a broad Japanese / English / code workload at the server so --expert-profile-save learns which
experts this user's work routes to (research note 9-6). Usage: python profile_workload.py [port] [rounds]"""
import json, sys, urllib.request, time
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 1
JP = ["日本の梅雨の仕組みを、中学生にもわかるように説明してください。",
 "新入社員向けに、メールの書き方の基本を5つ挙げて、例文も付けてください。",
 "江戸時代の参勤交代が経済に与えた影響を論じてください。",
 "来週の会議の議事録を依頼する丁寧な依頼文を書いてください。",
 "『走れメロス』のあらすじと主題を300字程度でまとめてください。",
 "冷蔵庫の残り物（卵、キャベツ、ベーコン）で作れる夕食を3案、手順つきで教えて。",
 "敬語の「ご確認ください」と「ご確認いただけますでしょうか」の違いを説明して。",
 "確定申告の医療費控除について、対象になるもの・ならないものを整理してください。",
 "太郎、次郎、花子の3人が徒競走をした。太郎は花子より速く、次郎は太郎より遅い。花子は最下位ではない。順位は？",
 "1から100までの素数の個数を、理由を添えて答えてください。",
 "ある商品を2割引で買い、さらに500円引きクーポンを使ったら3100円でした。元の価格は？",
 "量子コンピュータと古典コンピュータの違いを、比喩を使って説明してください。"]
EN = ["Explain the difference between a mutex and a semaphore with a short example.",
 "Write a haiku about debugging at 3 a.m., then explain its structure.",
 "Summarize the CAP theorem and give one real system for each trade-off.",
 "What are the pros and cons of microservices versus a modular monolith?"]
CODE = ["Pythonで、CSVを読み込んで列ごとの平均を出す関数を、型ヒントとテスト付きで書いて。",
 "JavaScriptでデバウンス関数を実装し、使い方の例を示してください。",
 "C++17で、スレッドセーフな固定長キューのクラスを書いてください。",
 "SQLで、部署ごとの給与上位3名を取得するクエリを書き、窓関数の意味も説明して。",
 "次のPythonのバグを直してください:\ndef avg(xs):\n    s=0\n    for i in range(1,len(xs)):\n        s+=xs[i]\n    return s/len(xs)",
 "bashで、ログファイルからエラー行を抽出して件数を日別に集計するワンライナーを教えて。",
 "RustでResultを使ったファイル読み込みのエラー処理の例を書いて。",
 "TypeScriptで、APIレスポンスをzodで検証するコード例を書いてください。",
 "GitでコミットをまとめるためのRebaseの手順を、注意点つきで説明して。",
 "次の関数をリファクタリングして読みやすくしてください:\ndef f(a,b,c):\n    if a:\n        if b:\n            if c:\n                return 1\n            else:\n                return 2\n        else:\n            return 3\n    else:\n        return 4",
 "Dockerfileを書いて。FastAPIアプリを非rootで動かし、マルチステージビルドにして。",
 "正規表現で日本の郵便番号と電話番号を検出するパターンを作って、テスト例も出して。"]
prompts = JP + EN + CODE
def ask(text, think):
    p = {"messages": [{"role": "user", "content": text}], "temperature": 0.0, "max_tokens": 260,
         "chat_template_kwargs": {"enable_thinking": think}}
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(p).encode(),
                                {"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            r = json.load(urllib.request.urlopen(rq, timeout=900))
            return r["usage"]["completion_tokens"]
        except Exception as e:      # a restarted engine's first window can stall: retry
            print("retry", attempt, e, flush=True); time.sleep(5)
    return 0
t0 = time.time(); n = 0
for rd in range(rounds):
    for i, q in enumerate(prompts):
        n += ask(q, think=False)
        print(f"round {rd} {i + 1}/{len(prompts)} tokens={n} elapsed={time.time() - t0:.0f}s", flush=True)
print("done", n, "tokens", round(time.time() - t0), "s")
