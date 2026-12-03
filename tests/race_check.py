#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推进与读取交错的 HTTP 实测脚本（仅用标准库）。

用法
====
    # 先启动服务（Docker Compose 或等价的 gunicorn 命令）：
    #   docker compose up --build
    #   或：.venv/bin/gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 app:app
    python tests/race_check.py                 # 默认 http://127.0.0.1:8000
    BASE_URL=http://127.0.0.1:8000 python tests/race_check.py

核对内容
========
1. 多线程并发 POST /api/advance（模拟多个标签页/连点）与并发
   GET /api/sessions、GET /api/sessions/<sid> 交错；每份响应都校验
   “取自同一个已提交状态”的不变量：
   - 列表：tokens 长度 == prompt + generated；rounds == generated；
     done == (generated >= max_length)；提示前缀不变。
   - 详情：summary.generated/done 与 positions 逐条记录完全相符；
     position 连续、token 与摘要 tokens 一致；生成位置的 u 可按 CDF 复算 chosen。
2. 长会话（length=512）的大详情（数百位置 × 16 概率）被反复读取/编码的同时，
   其它线程持续推进，验证长详情编码不阻塞推进，且交错期间详情始终自洽。

发现任何不一致或 HTTP 错误即以非零退出码结束。
列表响应乱序到达时的前端丢弃逻辑由 tests/frontend_order_check.mjs 核对。
"""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from collections import deque

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 60

violations: deque[str] = deque(maxlen=50)
violations_lock = threading.Lock()
stats = {"list_gets": 0, "detail_gets": 0, "advances": 0, "errors": 0}
stats_lock = threading.Lock()


def record_violation(message: str) -> None:
    with violations_lock:
        violations.append(message)
    with stats_lock:
        stats["errors"] += 1


def call(method: str, path: str, payload: dict | None = None, timeout: float = TIMEOUT):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code} {method} {path}: {body}") from exc


def check_list(payload: dict) -> None:
    for s in payload.get("sessions", []):
        sid = s.get("sid", "?")
        prompt_n = len(s.get("prompt", []))
        generated = s.get("generated")
        max_length = s.get("max_length")
        tokens = s.get("tokens", [])
        if len(tokens) != prompt_n + generated:
            raise AssertionError(
                f"[list {sid}] tokens={len(tokens)} != prompt={prompt_n}+generated={generated}"
            )
        if tokens[:prompt_n] != s.get("prompt"):
            raise AssertionError(f"[list {sid}] 提示前缀与 prompt 字段不一致")
        if s.get("rounds") != generated:
            raise AssertionError(f"[list {sid}] rounds={s.get('rounds')} != generated={generated}")
        if generated > max_length:
            raise AssertionError(f"[list {sid}] generated={generated} > max_length={max_length}")
        if s.get("done") != (generated >= max_length):
            raise AssertionError(
                f"[list {sid}] done={s.get('done')} 与 generated={generated}/{max_length} 不符"
            )


def check_detail(body: dict) -> None:
    sid = body.get("sid", "?")
    positions = body.get("positions", [])
    prompt_n = len(body.get("prompt", []))
    gen_recs = [p for p in positions if p.get("kind") == "generated"]
    prompt_recs = [p for p in positions if p.get("kind") == "prompt"]

    if body.get("generated") != len(gen_recs):
        raise AssertionError(
            f"[detail {sid}] summary.generated={body.get('generated')} "
            f"但 positions 中 generated={len(gen_recs)}（总位置 {len(positions)}）"
        )
    if body.get("done") != (body.get("generated") >= body.get("max_length")):
        raise AssertionError(f"[detail {sid}] done 标记与计数不符: {body.get('done')}")
    if len(positions) != prompt_n + body.get("generated"):
        raise AssertionError(f"[detail {sid}] positions 条数与计数不符")
    if len(prompt_recs) != prompt_n:
        raise AssertionError(f"[detail {sid}] 提示位置条数 != prompt 长度")
    tokens = body.get("tokens", [])
    if len(tokens) != len(positions):
        raise AssertionError(f"[detail {sid}] tokens 与 positions 条数不符")

    for i, p in enumerate(positions):
        if p.get("position") != i:
            raise AssertionError(f"[detail {sid}] 位置编号断裂: 下标 {i} -> {p.get('position')}")
        if p.get("token") != tokens[i]:
            raise AssertionError(f"[detail {sid}] 位置 {i} token 与摘要 tokens 不符")
        probs = p.get("probs", [])
        if abs(sum(probs) - 1.0) > 1e-9:
            raise AssertionError(f"[detail {sid}] 位置 {i} 概率和={sum(probs)}")
        if i < prompt_n:
            if p.get("kind") != "prompt" or p.get("sample") is not None:
                raise AssertionError(f"[detail {sid}] 提示位置 {i} 字段异常")
        else:
            if p.get("kind") != "generated" or p.get("chosen") != p.get("token"):
                raise AssertionError(f"[detail {sid}] 生成位置 {i} chosen/token 异常")
            u = p.get("sample")
            if u is None or not (0.0 <= u < 1.0):
                raise AssertionError(f"[detail {sid}] 位置 {i} 抽样值 u 异常: {u!r}")
            # 用留档概率手工复算命中 token（与服务端同一规则）。
            cdf = 0.0
            chosen = 0
            for idx, pr in enumerate(probs):
                cdf += pr
                if u < cdf:
                    chosen = idx
                    break
            else:
                chosen = len(probs) - 1
            if chosen != p.get("chosen"):
                raise AssertionError(
                    f"[detail {sid}] 位置 {i} u={u:.10f} 复算命中 {chosen}，留档 {p.get('chosen')}"
                )


def list_reader(stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            payload = call("GET", "/api/sessions")
            check_list(payload)
            with stats_lock:
                stats["list_gets"] += 1
        except Exception as exc:  # noqa: BLE001
            record_violation(f"list reader: {exc}")


def detail_reader(sid: str, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            body = call("GET", f"/api/sessions/{sid}")
            check_detail(body)
            with stats_lock:
                stats["detail_gets"] += 1
        except Exception as exc:  # noqa: BLE001
            record_violation(f"detail reader {sid}: {exc}")


def advance_worker(rounds: int) -> None:
    for _ in range(rounds):
        try:
            result = call("POST", "/api/advance", {})
            if not isinstance(result.get("batch_size"), int):
                raise AssertionError(f"advance 返回缺少 batch_size: {result}")
            with stats_lock:
                stats["advances"] += 1
        except Exception as exc:  # noqa: BLE001
            record_violation(f"advance worker: {exc}")


def run_phase(name: str, sids: list[str], writer_threads: int, rounds_each: int,
              list_readers: int, detail_readers: int, duration_guard: float = 30.0) -> None:
    print(f"== 阶段 {name}: {writer_threads} 个推进线程 x {rounds_each} 轮, "
          f"{list_readers} 个列表读线程, {detail_readers} 个详情读线程 ==")
    stop = threading.Event()
    readers: list[threading.Thread] = [
        threading.Thread(target=list_reader, args=(stop,), daemon=True)
        for _ in range(list_readers)
    ]
    for i in range(detail_readers):
        sid = sids[i % len(sids)]
        readers.append(threading.Thread(target=detail_reader, args=(sid, stop), daemon=True))
    writers = [
        threading.Thread(target=advance_worker, args=(rounds_each,), daemon=True)
        for _ in range(writer_threads)
    ]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join(timeout=duration_guard)
        if t.is_alive():
            record_violation("推进线程超时未结束（可能被锁/编码阻塞）")
    stop.set()
    for t in readers:
        t.join(timeout=10)


def main() -> int:
    print(f"BASE = {BASE}")
    health = call("GET", "/healthz")
    assert health.get("status") == "ok", health
    print("healthz ok")

    # 阶段 1：3 条同批会话，推进与列表/详情读取高强度交错。
    sids = []
    for i in range(3):
        created = call("POST", "/api/sessions",
                       {"prompt": [3, 7, 11], "seed": 42 + i * 1000, "length": 160})
        check_list({"sessions": [created]})
        sids.append(created["sid"])
    print("created sessions:", sids)
    run_phase("1 交错压测", sids, writer_threads=4, rounds_each=40,
              list_readers=2, detail_readers=3)

    # 阶段 2：512 长会话；先推进 200 轮让详情变大，再让大详情读取/编码与
    # 后续推进真正重叠（对应“长会话详情响应还在编码时，另一页也能推进”）。
    long_sid = call("POST", "/api/sessions",
                    {"prompt": [3, 7, 11], "seed": 999, "length": 512})["sid"]
    for _ in range(200):
        call("POST", "/api/advance", {})
    long_body = call("GET", f"/api/sessions/{long_sid}")
    check_detail(long_body)
    assert long_body["generated"] == 200, long_body["generated"]
    print(f"long session {long_sid}: 已生成 200，详情位置数 {len(long_body['positions'])}")

    run_phase("2 长详情编码 x 推进重叠", [long_sid], writer_threads=6, rounds_each=15,
              list_readers=1, detail_readers=2)

    final_long = call("GET", f"/api/sessions/{long_sid}")
    check_detail(final_long)
    # 阶段 2 的 6x15=90 轮推进每轮都包含这条未完成的长会话。
    assert final_long["generated"] == 290, f"long generated={final_long['generated']}，期望 290"

    final_list = call("GET", "/api/sessions")
    check_list(final_list)
    batches = call("GET", "/api/batches")["batches"]
    assert all(b["batch_size"] >= 1 for b in batches)
    print(f"batches 审计记录 {len(batches)} 轮；最近 5 轮: "
          f"{[b['batch_size'] for b in batches[-5:]]}")

    print(f"统计: 列表 GET {stats['list_gets']} 次, 详情 GET {stats['detail_gets']} 次, "
          f"推进 POST {stats['advances']} 次, 违规/错误 {stats['errors']} 个")
    if violations:
        print("\n发现不一致：")
        for v in violations:
            print(" ✗", v)
        return 1
    print("\n推进与读取交错核对全部通过：每份列表/详情均为同一已提交状态的一致快照。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
