# -*- coding: utf-8 -*-
"""
自测脚本（标准库 unittest，无需额外依赖）。

覆盖需求：
  1. 固定权重确定性：同一进程/不同进程构造的模型权重一致。
  2. 合批前向与批量大小为 1 时逐位一致（单跑/混跑数值一致的根保证）。
  3. 同提示 + 同种子：单跑与混跑，每个位置的概率分布、抽样值 u、选中 token 完全一致。
  4. 续写途中加入第二条会话：先跑者的历史轨迹不被改变，新会话与它自己单跑一致；
     每轮只发生一次合批前向（批量大小随会话数变化）。
  5. 回查：已输出位置可查全量候选概率/抽样值/选中 token，未输出位置为 pending。
  6. Flask HTTP API 端到端冒烟。
"""

from __future__ import annotations

import json
import threading
import unittest

import numpy as np

from app.model import MODEL, VOCAB_SIZE, TinyRNNLM
from app.store import MAX_LENGTH, SessionStore, sample_token


def _gen_records(store: SessionStore, sid: str) -> list[dict]:
    session = store.get(sid)
    return [r.to_json() for r in session.records if r.kind == "generated"]


def _all_records(store: SessionStore, sid: str) -> list[dict]:
    return [r.to_json() for r in store.get(sid).records]


def assert_list_snapshot_consistent(tc: unittest.TestCase, payload: dict) -> None:
    """列表快照不变量：generated / done / rounds / tokens / prompt 必须相符。"""
    tc.assertIn("sessions", payload)
    for s in payload["sessions"]:
        tc.assertEqual(
            len(s["tokens"]), len(s["prompt"]) + s["generated"],
            f"{s['sid']}: tokens 长度 {len(s['tokens'])} != "
            f"prompt {len(s['prompt'])} + generated {s['generated']}",
        )
        tc.assertEqual(s["tokens"][: len(s["prompt"])], s["prompt"], f"{s['sid']}: 提示前缀被改动")
        tc.assertEqual(s["rounds"], s["generated"], f"{s['sid']}: rounds != generated")
        tc.assertLessEqual(s["generated"], s["max_length"], f"{s['sid']}: 超出续写长度")
        tc.assertEqual(
            s["done"], s["generated"] >= s["max_length"],
            f"{s['sid']}: done={s['done']} 与 generated={s['generated']}/{s['max_length']} 不符",
        )


def assert_detail_snapshot_consistent(tc: unittest.TestCase, body: dict) -> None:
    """详情快照不变量：摘要计数、done 标记与 positions 逐条记录必须来自同一状态。"""
    positions = body["positions"]
    prompt_n = len(body["prompt"])
    prompt_recs = [p for p in positions if p["kind"] == "prompt"]
    gen_recs = [p for p in positions if p["kind"] == "generated"]

    tc.assertEqual(body["generated"], len(gen_recs), "摘要 generated 与生成位置条数不符")
    tc.assertEqual(
        body["done"], body["generated"] >= body["max_length"],
        "摘要 done 与 generated/max_length 不符",
    )
    tc.assertEqual(len(positions), prompt_n + body["generated"], "positions 总数与计数不符")
    tc.assertEqual(len(prompt_recs), prompt_n, "提示位置条数与 prompt 长度不符")
    tc.assertEqual(len(body["tokens"]), len(positions), "tokens 与 positions 条数不符")

    for i, p in enumerate(positions):
        tc.assertEqual(p["position"], i, f"位置编号不连续: index {i} -> position {p['position']}")
        tc.assertEqual(p["token"], body["tokens"][i], f"位置 {i} 的 token 与摘要 tokens 不符")
        tc.assertEqual(len(p["probs"]), VOCAB_SIZE)
        tc.assertAlmostEqual(float(sum(p["probs"])), 1.0, places=12, msg=f"位置 {i} 概率和不为 1")
        if i < prompt_n:
            tc.assertEqual(p["kind"], "prompt")
            tc.assertEqual(p["token"], body["prompt"][i])
            tc.assertIsNone(p["sample"])
            tc.assertIsNone(p["chosen"])
        else:
            tc.assertEqual(p["kind"], "generated")
            tc.assertEqual(p["chosen"], p["token"], f"位置 {i} chosen 与 token 不符")
            tc.assertIsNotNone(p["sample"])
            tc.assertTrue(0.0 <= p["sample"] < 1.0)
            cdf = np.cumsum(np.asarray(p["probs"], dtype=np.float64))
            expected = int(np.searchsorted(cdf, p["sample"], side="left"))
            expected = min(expected, VOCAB_SIZE - 1)
            tc.assertEqual(expected, p["chosen"], f"位置 {i} 的 u 不能复算命中 token")


class ModelDeterminismTests(unittest.TestCase):
    def test_weights_are_fixed_and_frozen(self):
        other = TinyRNNLM()
        for name in ("embed", "w_x", "w_h", "b_h", "v", "b_v"):
            np.testing.assert_array_equal(
                getattr(MODEL, name), getattr(other, name), err_msg=f"weight {name} not deterministic"
            )
            self.assertFalse(getattr(MODEL, name).flags.writeable, f"{name} must be frozen")

    def test_softmax_rows_are_distributions(self):
        rng = np.random.RandomState(0)
        tokens = rng.randint(0, VOCAB_SIZE, size=4)
        hidden = rng.normal(size=(4, MODEL.w_h.shape[0]))
        _, probs, _ = MODEL.forward_batch(tokens, hidden)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(4), atol=1e-12)
        self.assertTrue((probs >= 0).all())

    def test_batch_size_independent_numerics(self):
        """同样的 (token, hidden)，放在 B=1 与 B=4 里结果必须逐位相同。"""
        rng = np.random.RandomState(7)
        tokens = rng.randint(0, VOCAB_SIZE, size=4)
        hidden = rng.normal(size=(4, MODEL.w_h.shape[0]))

        logits_b, probs_b, newh_b = MODEL.forward_batch(tokens, hidden)
        for i in range(4):
            logits_1, probs_1, newh_1 = MODEL.forward_batch(tokens[i:i + 1], hidden[i:i + 1])
            np.testing.assert_array_equal(logits_b[i], logits_1[0], "logits differ by batch size")
            np.testing.assert_array_equal(probs_b[i], probs_1[0], "probs differ by batch size")
            np.testing.assert_array_equal(newh_b[i], newh_1[0], "hidden differ by batch size")


class SamplingConsistencyTests(unittest.TestCase):
    def setUp(self):
        # 每个用例独立存储，互不污染。
        self.store = SessionStore()
        self.prompt = [3, 7, 11]
        self.seed = 42
        self.length = 8

    def test_same_seed_single_and_mixed_match_every_position(self):
        # A：单跑，一口气推进 length 轮。
        store_a = SessionStore()
        sid_a = store_a.create_session(self.prompt, self.seed, self.length)["sid"] if False else \
            store_a.create_session(self.prompt, self.seed, self.length).sid
        for _ in range(self.length):
            store_a.advance()

        # B：与另一条不同种子的会话混跑，同样 length 轮。
        store_b = SessionStore()
        sid_b1 = store_b.create_session(self.prompt, self.seed, self.length).sid
        sid_b2 = store_b.create_session([1, 2, 3], self.seed + 999, self.length).sid
        for _ in range(self.length):
            result = store_b.advance()
            self.assertEqual(result["batch_size"], 2)

        rec_a = _all_records(store_a, sid_a)
        rec_b = _all_records(store_b, sid_b1)
        self.assertEqual(len(rec_a), len(rec_b))
        for pos, (ra, rb) in enumerate(zip(rec_a, rec_b)):
            self.assertEqual(ra["kind"], rb["kind"])
            self.assertEqual(ra["token"], rb["token"], f"token mismatch at {pos}")
            np.testing.assert_array_equal(
                np.asarray(ra["probs"]), np.asarray(rb["probs"]),
                err_msg=f"probs mismatch at {pos}",
            )
            self.assertEqual(ra["sample"], rb["sample"], f"sample u mismatch at {pos}")
            self.assertEqual(ra["chosen"], rb["chosen"], f"chosen mismatch at {pos}")

        # 混跑中的另一条会话也要与它自己单独跑一致。
        store_c = SessionStore()
        sid_c = store_c.create_session([1, 2, 3], self.seed + 999, self.length).sid
        for _ in range(self.length):
            store_c.advance()
        for rc1, rc2 in zip(_all_records(store_b, sid_b2), _all_records(store_c, sid_c)):
            self.assertEqual(rc1["token"], rc2["token"])
            self.assertEqual(rc1["sample"], rc2["sample"])
            np.testing.assert_array_equal(np.asarray(rc1["probs"]), np.asarray(rc2["probs"]))

    def test_midway_join_keeps_history_and_one_forward_per_round(self):
        store = SessionStore()
        first = store.create_session(self.prompt, self.seed, self.length).sid

        call_log = []
        original_forward = type(MODEL).forward_batch

        def counting_forward(self_model, tokens, hidden):
            call_log.append(int(tokens.shape[0]))
            return original_forward(self_model, tokens, hidden)

        type(MODEL).forward_batch = counting_forward
        try:
            # 前 3 轮只有第一条会话：批量大小必须恒为 1。
            for _ in range(3):
                store.advance()
            self.assertEqual(call_log[-3:], [1, 1, 1])

            # 途中加入第二条会话。
            second = store.create_session([9, 0], self.seed + 7, self.length).sid
            joined_at_calls = len(call_log)

            # 再推进 5 轮：每轮批量大小必须为 2，且每轮只有一次前向。
            for _ in range(5):
                store.advance()
            self.assertEqual(call_log[joined_at_calls:], [2, 2, 2, 2, 2])
        finally:
            type(MODEL).forward_batch = original_forward

        # 第一条会话前 3 个生成位置必须与“全程单跑”的前 3 个完全一致。
        ref = SessionStore()
        ref_sid = ref.create_session(self.prompt, self.seed, self.length).sid
        for _ in range(3):
            ref.advance()
        ref_gen = _gen_records(ref, ref_sid)
        first_gen = _gen_records(store, first)
        self.assertEqual(len(first_gen), 8)
        for ra, rb in zip(ref_gen, first_gen[:3]):
            self.assertEqual(ra["token"], rb["token"])
            self.assertEqual(ra["sample"], rb["sample"])
            np.testing.assert_array_equal(np.asarray(ra["probs"]), np.asarray(rb["probs"]))

        # 第二条会话的 5 个位置必须与它自己单跑的前 5 个完全一致。
        ref2 = SessionStore()
        ref2_sid = ref2.create_session([9, 0], self.seed + 7, self.length).sid
        for _ in range(5):
            ref2.advance()
        for ra, rb in zip(_gen_records(ref2, ref2_sid), _gen_records(store, second)[:5]):
            self.assertEqual(ra["token"], rb["token"])
            self.assertEqual(ra["sample"], rb["sample"])
            np.testing.assert_array_equal(np.asarray(ra["probs"]), np.asarray(rb["probs"]))

    def test_inspect_ready_and_pending_positions(self):
        store = SessionStore()
        sid = store.create_session(self.prompt, self.seed, self.length).sid
        # 还没生成时：提示位置可查，续写位置全部 pending。
        ready = store.inspect_position(sid, 0)
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["kind"], "prompt")
        self.assertEqual(len(ready["probs"]), VOCAB_SIZE)
        self.assertIsNone(ready["sample"])

        pending = store.inspect_position(sid, len(self.prompt))
        self.assertEqual(pending["status"], "pending")

        store.advance()
        gen_pos = len(self.prompt)
        info = store.inspect_position(sid, gen_pos)
        self.assertEqual(info["status"], "ready")
        self.assertEqual(info["kind"], "generated")
        self.assertIsNotNone(info["sample"])
        self.assertTrue(0.0 <= info["sample"] < 1.0)
        self.assertEqual(info["chosen"], info["token"])
        # 概率质量守恒。
        self.assertAlmostEqual(sum(info["probs"]), 1.0, places=12)

        # 抽样值确实按 CDF 命中：手工复算 chosen。
        cdf = np.cumsum(np.asarray(info["probs"]))
        expected = int(np.searchsorted(cdf, info["sample"], side="left"))
        expected = min(expected, VOCAB_SIZE - 1)
        self.assertEqual(expected, info["chosen"])

        with self.assertRaises(KeyError):
            store.inspect_position("deadbeef", 0)
        with self.assertRaises(ValueError):
            store.inspect_position(sid, -1)

    def test_sample_token_distribution_matches_probs(self):
        probs = np.full(VOCAB_SIZE, 1.0 / VOCAB_SIZE)
        rng = np.random.RandomState(123)
        counts = np.zeros(VOCAB_SIZE, dtype=int)
        n = 12000
        for _ in range(n):
            _, chosen = sample_token(probs, rng)
            counts[chosen] += 1
        # 均匀分布下频率应接近 1/V（宽松界，防 flake）。
        np.testing.assert_allclose(counts / n, probs, atol=0.03)


class ApiSmokeTests(unittest.TestCase):
    def setUp(self):
        # 路由使用进程级单例 STORE；每个 HTTP 用例前清空，保证 batch_size 等
        # 断言不受其它用例遗留会话影响。
        from app import STORE

        with STORE._lock:
            STORE._sessions.clear()
            STORE._order.clear()
            STORE.batch_log.clear()
        from app import app
        self.client = app.test_client()

    def test_http_flow(self):
        resp = self.client.get("/healthz")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

        created = self.client.post(
            "/api/sessions",
            json={"prompt": [3, 7, 11], "seed": 42, "length": 3},
        )
        self.assertEqual(created.status_code, 201)
        sid = created.get_json()["sid"]

        # 参数校验。
        bad = self.client.post("/api/sessions", json={"prompt": [], "seed": 1, "length": 3})
        self.assertEqual(bad.status_code, 400)
        bad2 = self.client.post("/api/sessions", json={"prompt": [999], "seed": 1, "length": 3})
        self.assertEqual(bad2.status_code, 400)

        for step in range(3):
            adv = self.client.post("/api/advance", json={})
            self.assertEqual(adv.status_code, 200)
            self.assertEqual(adv.get_json()["batch_size"], 1)

        detail = self.client.get(f"/api/sessions/{sid}")
        self.assertEqual(detail.status_code, 200)
        body = detail.get_json()
        # 3 个提示 + 3 个生成。
        self.assertEqual(len(body["positions"]), 6)
        self.assertTrue(all(p["kind"] == "prompt" for p in body["positions"][:3]))
        self.assertTrue(all(p["kind"] == "generated" for p in body["positions"][3:]))

        pending = self.client.get(f"/api/sessions/{sid}/positions/6")
        self.assertEqual(pending.get_json()["status"], "pending")
        missing = self.client.get("/api/sessions/nope/positions/0")
        self.assertEqual(missing.status_code, 404)

        batches = self.client.get("/api/batches")
        self.assertEqual(len(batches.get_json()["batches"]), 3)
        self.assertTrue(all(b["batch_size"] == 1 for b in batches.get_json()["batches"]))

    def test_detail_endpoint_is_consistent_snapshot(self):
        sid = self.client.post(
            "/api/sessions", json={"prompt": [3, 7, 11], "seed": 7, "length": 4}
        ).get_json()["sid"]
        for _ in range(2):
            self.client.post("/api/advance", json={})
        detail = self.client.get(f"/api/sessions/{sid}").get_json()
        assert_detail_snapshot_consistent(self, detail)
        listing = self.client.get("/api/sessions").get_json()
        assert_list_snapshot_consistent(self, listing)
        created = self.client.post(
            "/api/sessions", json={"prompt": [1], "seed": 1, "length": 2}
        )
        self.assertEqual(created.status_code, 201)
        assert_list_snapshot_consistent(self, {"sessions": [created.get_json()]})


class SnapshotReadbackRaceTests(unittest.TestCase):
    """推进与读取多线程交错时，每份快照都必须是同一个已提交状态。"""

    def test_concurrent_snapshot_reads_never_mix_rounds(self):
        store = SessionStore()
        sids = [
            store.create_session([3, 7, 11], 42 + i * 1000, 256).sid
            for i in range(3)
        ]
        errors: list[str] = []
        errors_lock = threading.Lock()
        stop = threading.Event()
        read_count = 0
        count_lock = threading.Lock()

        def fail(exc: Exception) -> None:
            with errors_lock:
                errors.append(f"{type(exc).__name__}: {exc}")

        def list_loop() -> None:
            nonlocal read_count
            while not stop.is_set():
                try:
                    assert_list_snapshot_consistent(self, store.snapshot_list())
                    with count_lock:
                        read_count += 1
                except Exception as exc:  # noqa: BLE001 - 收集后统一断言
                    fail(exc)

        def detail_loop(sid: str) -> None:
            nonlocal read_count
            while not stop.is_set():
                try:
                    assert_detail_snapshot_consistent(self, store.snapshot_detail(sid))
                    with count_lock:
                        read_count += 1
                except Exception as exc:  # noqa: BLE001
                    fail(exc)

        threads = [threading.Thread(target=list_loop, daemon=True) for _ in range(2)]
        threads += [threading.Thread(target=detail_loop, args=(sid,), daemon=True) for sid in sids]
        for thread in threads:
            thread.start()

        # 主线程连续推进 120 轮（每轮 3 条会话一次合批前向），与读取并发。
        for _ in range(120):
            store.advance()

        stop.set()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive(), "reader thread did not stop")

        self.assertGreater(read_count, 100, f"读取线程实际执行次数过少: {read_count}")
        self.assertEqual(errors, [], "快照一致性违规:\n" + "\n".join(errors[:10]))

        # 推进结束后最终状态依然自洽。
        assert_list_snapshot_consistent(self, store.snapshot_list())
        for sid in sids:
            assert_detail_snapshot_consistent(self, store.snapshot_detail(sid))

    def test_snapshot_payload_is_detached_plain_data(self):
        """快照返回后修改内部状态不得影响已取出的快照（锁外编码安全）。"""
        store = SessionStore()
        sid = store.create_session([3, 7, 11], 42, 16).sid
        for _ in range(5):
            store.advance()
        snapshot = store.snapshot_detail(sid)
        encoded_before = json.dumps(snapshot)
        for _ in range(5):
            store.advance()
        encoded_after = json.dumps(snapshot)
        self.assertEqual(encoded_before, encoded_after, "快照被内部状态共享/篡改")
        self.assertEqual(snapshot["generated"], 5)
        self.assertEqual(store.get(sid).generated_count, 10)


class DetailEncodingOverlapTests(unittest.TestCase):
    def setUp(self):
        from app import STORE

        with STORE._lock:
            STORE._sessions.clear()
            STORE._order.clear()
            STORE.batch_log.clear()

    def test_encoding_long_detail_does_not_block_advance(self):
        from app import STORE, app

        client = app.test_client()
        sid = client.post(
            "/api/sessions", json={"prompt": [3, 7, 11], "seed": 20261203, "length": MAX_LENGTH}
        ).get_json()["sid"]
        for _ in range(120):
            STORE.advance()
        self.assertEqual(STORE.get(sid).generated_count, 120)

        original_dumps = app.json.dumps
        had_instance_dumps = "dumps" in app.json.__dict__
        encoding_started = threading.Event()
        release_encoding = threading.Event()

        def slow_dumps(obj, **kwargs):
            # 只拦截长详情的编码；进入时快照已构造完毕、store 锁已释放。
            if isinstance(obj, dict) and len(obj.get("positions", [])) > 100:
                encoding_started.set()
                if not release_encoding.wait(timeout=10):
                    raise RuntimeError("slow_dumps gate timed out")
            return original_dumps(obj, **kwargs)

        app.json.dumps = slow_dumps  # type: ignore[method-assign]
        result: dict = {}

        def fetch_detail() -> None:
            try:
                resp = client.get(f"/api/sessions/{sid}")
                result["status"] = resp.status_code
                result["body"] = resp.get_json()
            except Exception as exc:  # noqa: BLE001
                result["error"] = repr(exc)

        worker = threading.Thread(target=fetch_detail, daemon=True)
        worker.start()
        try:
            self.assertTrue(encoding_started.wait(timeout=10), "长详情编码没有开始")
            # 编码线程正卡在 json.dumps 中：此时推进必须立即完成，而不是死锁/排队。
            advance_result = STORE.advance()
            self.assertGreaterEqual(advance_result["batch_size"], 1)
            self.assertEqual(STORE.get(sid).generated_count, 121)
        finally:
            release_encoding.set()
            worker.join(timeout=10)
            if had_instance_dumps:
                app.json.dumps = original_dumps  # type: ignore[method-assign]
            else:
                del app.json.dumps

        self.assertFalse(worker.is_alive(), "详情请求线程未结束")
        self.assertNotIn("error", result, result.get("error"))
        self.assertEqual(result["status"], 200)
        # 响应内容是编码开始前那一轮（120）的一致快照，且自身不变量成立。
        body = result["body"]
        self.assertEqual(body["generated"], 120)
        assert_detail_snapshot_consistent(self, body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
