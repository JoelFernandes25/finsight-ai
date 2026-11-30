import json
import time
from src.notebook.generator import generate

with open("golden/golden_tools.json", "r", encoding="utf-8") as f:
    cases = json.load(f)


def get_nums(tool_calls):
    nums = []
    for tc in tool_calls:
        for v in tc.get("args", {}).values():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                nums.append(float(v))
            elif isinstance(v, list):
                nums.extend(float(x) for x in v if isinstance(x, (int, float)))
    return nums


passed = 0
for i, c in enumerate(cases):
    if i > 0:
        time.sleep(3)

    answer, tool_calls = generate(c["question"], c["context"], return_trace=True)
    called = [tc["name"] for tc in tool_calls]
    nums = get_nums(tool_calls)

    tool_ok = set(called) == set(c["expected_tools"])
    args_ok = all(any(abs(a - e) < 0.02 for a in nums) for e in c["expected_numbers"])
    ans_ok = not c["expected_answer_contains"] or any(x in answer for x in c["expected_answer_contains"])

    ok = tool_ok and args_ok and ans_ok
    passed += int(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {c['id']} | expected={c['expected_tools']} | called={called}")

print(f"\nTool Eval Score: {passed}/{len(cases)} ({passed / len(cases) * 100:.0f}%)")