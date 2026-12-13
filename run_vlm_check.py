"""말풍선 이미지마다 로컬 VLM(Ollama)에게 글자가 넘쳤는지 묻고, 픽셀로 계산한 정답과 비교한다.

실행: python3 run_vlm_check.py            (설치된 비전 모델을 찾아 최대 2개 실행)
      python3 run_vlm_check.py gemma4:12b  (모델 지정)
표준 라이브러리만 쓴다. 결과는 results/<모델>.jsonl 에 한 줄씩 쌓이고, 끊겨도 이어서 돈다.
"""

import base64
import csv
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
OLLAMA = "http://127.0.0.1:11434/api"
PROMPT = (
    "This image shows a comic speech bubble with English lettering.\n"
    "Does any letter touch or cross the bubble's black outline, or extend outside the bubble?\n"
    'Answer {"overflow": true} if any letter touches, crosses, or goes outside the outline. '
    'Answer {"overflow": false} if every letter is fully inside with white space between it and the outline.'
)
SCHEMA = {
    "type": "object",
    "properties": {"overflow": {"type": "boolean"}},
    "required": ["overflow"],
}
OPTIONS = {"temperature": 0, "seed": 0, "num_predict": 2048}  # think: false를 따르지 않는 모델(Qwen3-VL)도 생각을 마치고 답하도록 넉넉히 둔다
PREFERRED = ("gemma4", "qwen2.5vl", "qwen3-vl", "gemma3", "llava", "minicpm-v")


def ollama(endpoint: str, payload=None, timeout: int = 600):
    request = Request(
        f"{OLLAMA}/{endpoint}",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def vision_models() -> list[str]:
    names = [m["name"] for m in ollama("tags")["models"]]
    found = []
    for name in names:
        capabilities = ollama("show", {"model": name}).get("capabilities")
        if capabilities is not None:
            if "vision" in capabilities:
                found.append(name)
        elif any(key in name for key in PREFERRED):
            found.append(name)
    rank = lambda n: next((i for i, key in enumerate(PREFERRED) if key in n), len(PREFERRED))
    return sorted(found, key=rank)[:2]


def judge(model: str, image_path: Path, think_off: bool) -> tuple[bool, str, float]:
    started = time.time()
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": PROMPT,
            "images": [base64.b64encode(image_path.read_bytes()).decode()],
        }],
        "format": SCHEMA,
        "stream": False,
        "options": OPTIONS,
    }
    if think_off:
        # 생각 모드가 있는 모델은 생각에 토큰을 다 쓰고 답을 비워 둘 수 있어서 끈다.
        payload["think"] = False
    output = ollama("chat", payload)
    raw = output["message"]["content"]
    try:
        return bool(json.loads(raw)["overflow"]), raw, round(time.time() - started, 1)
    except (ValueError, KeyError) as error:
        raise ValueError(f"응답을 읽지 못함: {raw[:120]!r} (done_reason={output.get('done_reason')})") from error


def run(model: str, rows: list[dict]) -> None:
    out = HERE / "results" / f"{model.replace(':', '_').replace('/', '_')}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
        done = {r["id"] for r in records if r.get("pred") is not None}  # 실패한 것은 다시 돈다
    think_off = "thinking" in (ollama("show", {"model": model}).get("capabilities") or [])
    print(f"\n== {model}: {len(rows) - len(done)}장 판정 (이미 {len(done)}장 완료)")
    with out.open("a", encoding="utf-8") as f:
        for row in rows:
            if row["id"] in done:
                continue
            try:
                answer, raw, seconds = judge(model, HERE / "images" / f"{row['id']}.png", think_off)
                record = {"id": row["id"], "pred": int(answer), "raw": raw, "seconds": seconds}
            except Exception as error:  # 응답이 JSON이 아니거나 모델 오류
                record = {"id": row["id"], "pred": None, "error": str(error)[:200]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {row['id']} 정답={row['overflow']} 판정={record['pred']}")
    summarize(model, rows, out)


def summarize(model: str, rows: list[dict], path: Path) -> None:
    preds = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        preds[record["id"]] = record["pred"]
    print(f"\n[{model}] 구간별 정답 수")
    for bucket in ("fit_clear", "fit_tight", "over_subtle", "over_clear"):
        items = [r for r in rows if r["bucket"] == bucket]
        correct = sum(preds.get(r["id"]) == int(r["overflow"]) for r in items)
        print(f"  {bucket:<12} {correct}/{len(items)}")
    total = sum(preds.get(r["id"]) == int(r["overflow"]) for r in rows)
    said_overflow = sum(preds.get(r["id"]) == 1 for r in rows)
    print(f"  전체 {total}/{len(rows)}, '넘침'이라고 답한 수 {said_overflow}/{len(rows)}")


def main() -> None:
    rows = list(csv.DictReader(open(HERE / "labels.csv", encoding="utf-8")))
    try:
        models = sys.argv[1:] or vision_models()
    except OSError:
        sys.exit("Ollama에 연결하지 못했습니다. Ollama 앱을 켠 뒤 다시 실행해 주세요.")
    if not models:
        sys.exit("이미지를 읽을 수 있는 모델이 없습니다. `ollama pull qwen2.5vl:3b` 후 다시 실행해 주세요.")
    print("실행할 모델:", ", ".join(models))
    for model in models:
        run(model, rows)


if __name__ == "__main__":
    main()
