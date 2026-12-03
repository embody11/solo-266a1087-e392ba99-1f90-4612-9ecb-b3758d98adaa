// -*- coding: utf-8 -*-
/**
 * 前端“迟到旧响应不得覆盖新进度”的乱序核对（零依赖，Node 直接运行）：
 *
 *   node tests/frontend_order_check.mjs
 *
 * 做法：用最小 DOM 桩 + 可控 fetch 桩，在 node:vm 中加载真实的
 * app/static/app.js，然后：
 *   1. 初始列表返回 generated=0；
 *   2. 在“推进一轮”按钮上同步连点两次（产生两次推进与两次列表刷新）；
 *   3. 让第二次刷新对应的新列表（generated=2）先返回并渲染；
 *   4. 再让第一次刷新对应的旧列表（generated=1）迟到返回；
 *   断言旧响应被单调代号守卫丢弃，页面仍显示 generated=2；
 *   5. 同样乱序回查两个位置，断言迟到的旧位置详情不覆盖卡片。
 */
import vm from "node:vm";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const here = path.dirname(fileURLToPath(import.meta.url));
const APP_JS = process.env.APP_JS
  ? path.resolve(process.env.APP_JS)
  : path.join(here, "..", "app", "static", "app.js");
const code = fs.readFileSync(APP_JS, "utf8");

const tick = () => new Promise((resolve) => setImmediate(resolve));
async function flush(times = 3) {
  for (let i = 0; i < times; i++) await tick();
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

class FakeElement {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.children = [];
    this._text = "";
    this._html = "";
    this._attrs = {};
    this.className = "";
    this.style = {};
    this.hidden = false;
    this.value = "";
    this.listeners = {};
    this.parentNode = null;
  }
  set textContent(value) {
    this._text = value === null || value === undefined ? "" : String(value);
    this.children = [];
  }
  get textContent() {
    if (this.children.length > 0) return this.children.map((c) => c.textContent).join("");
    return this._text;
  }
  set innerHTML(value) {
    this._html = String(value ?? "");
    this._text = "";
    this.children = [];
  }
  get innerHTML() {
    return this._html;
  }
  setAttribute(name, value) {
    this._attrs[name] = String(value);
    if (name === "class") this.className = String(value);
    if (name === "id") this._attrs.id = String(value);
  }
  getAttribute(name) {
    return Object.prototype.hasOwnProperty.call(this._attrs, name) ? this._attrs[name] : null;
  }
  appendChild(child) {
    this.children.push(child);
    child.parentNode = this;
    return child;
  }
  addEventListener(type, fn) {
    (this.listeners[type] ??= []).push(fn);
  }
  emit(type, event = {}) {
    for (const fn of [...(this.listeners[type] ?? [])]) fn(event);
  }
  *walk() {
    for (const child of this.children) {
      yield child;
      yield* child.walk();
    }
  }
}

const byId = new Map();
const documentStub = {
  getElementById(id) {
    if (!byId.has(id)) byId.set(id, new FakeElement("div"));
    return byId.get(id);
  },
  createElement(tag) {
    return new FakeElement(tag);
  },
};

const listGates = [];
const positionGates = [];

function sessionView(generated) {
  const prompt = [3, 7, 11];
  const genTokens = [5, 9, 12, 2, 15, 7];
  return {
    sid: "s1",
    seed: 42,
    prompt,
    max_length: 6,
    generated,
    done: generated >= 6,
    rounds: generated,
    tokens: [...prompt, ...genTokens.slice(0, generated)],
    created_at: "2026-12-03T00:00:00+00:00",
  };
}

function positionView(position, token, chosen, sample) {
  return {
    sid: "s1",
    position,
    status: "ready",
    kind: "generated",
    token,
    probs: new Array(16).fill(1 / 16),
    sample,
    chosen,
    total_positions: 3 + 2,
  };
}

const fetchStub = async function fetchStub(url) {
  if (url === "/api/advance" || url.startsWith("/api/advance")) {
    return {
      ok: true,
      status: 200,
      json: async () => ({ advanced: 1, batch_size: 1, sessions: ["s1"] }),
    };
  }
  if (url === "/api/sessions") {
    const gate = deferred();
    listGates.push(gate);
    const body = await gate.promise;
    return { ok: true, status: 200, json: async () => body };
  }
  const posMatch = url.match(/^\/api\/sessions\/[^/]+\/positions\/(\d+)$/);
  if (posMatch) {
    const gate = deferred();
    positionGates.push({ gate, position: Number(posMatch[1]) });
    const body = await gate.promise;
    return { ok: true, status: 200, json: async () => body };
  }
  throw new Error(`unexpected fetch url: ${url}`);
};

const sandbox = {
  document: documentStub,
  fetch: fetchStub,
  console,
  alert: (msg) => {
    throw new Error(`unexpected alert() in page: ${msg}`);
  },
};
vm.createContext(sandbox);
vm.runInContext(code, sandbox, { filename: "app.js" });

const sessionsEl = documentStub.getElementById("sessions");
const advanceBtn = documentStub.getElementById("advance-btn");
const inspectorTitle = documentStub.getElementById("inspector-title");
const inspectorEl = documentStub.getElementById("inspector");

const checks = [];
function check(condition, message) {
  if (!condition) throw new assert.AssertionError({ message });
  checks.push(message);
  console.log(`  ✓ ${message}`);
}

async function waitForGateCount(gates, n, label) {
  for (let i = 0; i < 100 && gates.length < n; i++) await tick();
  assert.ok(gates.length >= n, `${label}: 等待请求门 ${n} 个，实际 ${gates.length}`);
}

async function main() {
  // 0) 首屏初始列表（bootstrap refresh）。
  await waitForGateCount(listGates, 1, "bootstrap list");
  listGates[0].resolve({ sessions: [sessionView(0)] });
  await flush();
  check(sessionsEl.textContent.includes("已生成 0/6"), "首屏渲染初始进度 已生成 0/6");

  // 1) 同一页连点两次“推进一轮”。
  advanceBtn.emit("click", { preventDefault() {} });
  advanceBtn.emit("click", { preventDefault() {} });
  await waitForGateCount(listGates, 3, "两次点击后的列表刷新");
  check(listGates.length === 3, "两次点击各触发一次列表刷新（共 3 个列表请求，含首屏）");

  // 2) 第二次刷新的新列表（generated=2）先到并渲染。
  listGates[2].resolve({ sessions: [sessionView(2)] });
  await flush();
  check(sessionsEl.textContent.includes("已生成 2/6"), "较新的列表先到达并显示 已生成 2/6");
  const posButtons = [...sessionsEl.walk()].filter((n) => n.tagName === "BUTTON");
  check(posButtons.length === 9, "位置网格按 prompt(3)+length(6) 渲染 9 个按钮");

  // 3) 第一次刷新的旧列表（generated=1）迟到：必须被守卫丢弃。
  listGates[1].resolve({ sessions: [sessionView(1)] });
  await flush(5);
  check(sessionsEl.textContent.includes("已生成 2/6"), "迟到的旧列表返回后，页面仍显示新进度 已生成 2/6");
  check(!sessionsEl.textContent.includes("已生成 1/6"), "旧列表的 已生成 1/6 没有覆盖页面");
  const buttonsAfterStale = [...sessionsEl.walk()].filter((n) => n.tagName === "BUTTON");
  check(buttonsAfterStale.length === 9, "旧响应没有触发重渲染破坏网格");

  // 4) 位置回查乱序：先点位置 3（旧请求），再点位置 4（新请求）。
  const pos3Button = buttonsAfterStale[3];
  const pos4Button = buttonsAfterStale[4];
  assert.ok(pos3Button && pos4Button, "应能找到位置 3/4 的按钮");
  pos3Button.emit("click");
  pos4Button.emit("click");
  await waitForGateCount(positionGates, 2, "两次位置回查");
  check(positionGates[0].position === 3 && positionGates[1].position === 4, "两个位置请求按点击顺序发出");

  // 位置 4 的详情先返回。
  positionGates[1].gate.resolve(positionView(4, 9, 9, 0.42));
  await flush();
  check(inspectorTitle.textContent.includes("位置 4"), "卡片标题切换到 位置 4");
  check(inspectorEl.textContent.includes("命中 token 9"), "较新的位置 4 详情渲染（命中 token 9）");

  // 位置 3 的旧详情迟到。
  positionGates[0].gate.resolve(positionView(3, 5, 5, 0.12345678));
  await flush(5);
  check(inspectorTitle.textContent.includes("位置 4"), "迟到的旧位置详情未改变卡片标题");
  check(inspectorEl.textContent.includes("命中 token 9"), "卡片仍显示新位置 4 的 token 9");
  check(!inspectorEl.textContent.includes("命中 token 5"), "旧位置 3 的 token 5 未覆盖卡片");

  console.log(`\n前端乱序守卫核对全部通过（${checks.length} 项断言）。`);
}

main().catch((err) => {
  console.error("\n前端乱序核对失败：", err);
  process.exit(1);
});
