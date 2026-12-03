# 随机续写 · 抽样回查（Flask + NumPy 小模型）

一个可回查抽样过程的自回归续写演示：输入提示 token、随机种子和续写长度，
逐轮推进生成；网页上可点击任一已输出位置，查看当时的候选概率分布、
均匀抽样值 u 和命中的 token。未输出的位置显示“尚未生成”。
支持续写途中加入第二条会话，每轮只做一次合批前向；同样的提示与种子，
单跑和混跑时每个位置的输出与抽样值完全一致。

## 模型

- 内置固定权重的词元级 Elman RNN 语言模型（`app/model.py`）：
  嵌入 → `tanh(xW_x + hW_h + b)` → 线性输出 → softmax。
- 词表 16、嵌入维度 12、隐层 24；权重由固定种子 `20261203` 经
  `np.random.RandomState` 确定性生成，进程启动即冻结，不参与训练。
- 所有前向收敛到同一个单序列原语 `_forward_one`，合批前向只是逐行调用并
  堆叠结果。因此一条序列无论处在批量大小 1 还是 N 中，参与的浮点运算完全
  相同，不依赖 BLAS 对不同矩阵形状选择不同内核 —— 这是单跑/混跑逐位一致
  的数值基础。

## 一致性保证（为什么单跑和混跑必然一致）

1. 每个会话持有独立的 `np.random.RandomState(seed)`，抽样随机流只属于该会话，
   与同批有多少其他会话无关。
2. 模型前向对批量大小不敏感（见上，逐行同一原语）。
3. 抽样规则固定：`u = rng.random_sample()`，在概率累积分布上
   `searchsorted` 命中 token；u 与全量概率分布一并留档。
4. 所以同提示 + 同种子下，第 k 个生成位置的概率分布、u、选中 token
   在单跑与混跑中逐位相同（自测已断言，含 `array_equal` 级别的浮点比对）。

## 并发读取与回查一致性

状态在单进程内存中、由 `store._lock` 保护；gunicorn 固定 1 worker + 4 线程，
推进与查询请求真实并发。回查读取遵循两条规则：

1. **每份列表/详情只取自一个已提交状态的快照。**
   `GET /api/sessions` 走 `SessionStore.snapshot_list()`，
   `GET /api/sessions/<sid>` 走 `SessionStore.snapshot_detail()`：在同一次持锁
   临界区内把摘要字段与全部位置留档展开成纯 Python 数据（dict/list/int/float），
   锁释放后再由 `jsonify` 做 JSON 编码。因为一整轮合批对所有会话的追加都在
   同一把锁内提交，快照必然落在轮次边界上——不会把同批会话的新旧两轮拼进同一份
   列表（“另一个标签页只更新同批中的一条”），详情里的 `generated`、`done`、
   `rounds` 与 `positions` 逐条记录也必然相符（不会少算已生成 token）。
2. **编码不持锁。** 长会话（上限 512 个生成位置 × 16 概率）的详情 JSON 编码在
   锁外进行；一份大详情还在编码时，其它标签页的 `POST /api/advance` 仍可拿到
   锁完成一整轮。

前端 `app/static/app.js` 对列表刷新与位置回查各维护一个单调请求代号
（`listRefreshSeq` / `inspectSeq`）：响应乱序到达时，只有最新一次请求会写入
`state` 并渲染，迟到的旧列表/旧详情直接丢弃。因此同一页连点两次推进后，即使
第一次刷新的列表更晚返回，也不会覆盖页面已经显示的新进度。接口字段与路径保持
不变；每次 `POST /api/advance` 在有会话可推进时仍只做一次 `forward_batch`。

## 每轮一次合批前向

`POST /api/advance` 收集所有未完成会话，组装成一个 batch 调用
`MODEL.forward_batch` **一次**，再各自用本会话 RNG 抽样。
`GET /api/batches` 可审计每轮的实际批量大小。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET  | `/` | 单页前端 |
| GET  | `/healthz` | 健康检查 |
| POST | `/api/sessions` | 建会话，body：`{"prompt":[3,7],"seed":42,"length":6}` |
| GET  | `/api/sessions` | 会话列表 |
| GET  | `/api/sessions/<sid>` | 会话详情（含每个位置的留档） |
| GET  | `/api/sessions/<sid>/positions/<pos>` | 回查某位置；未生成返回 `status:"pending"` |
| POST | `/api/advance` | 推进一轮（一次合批前向） |
| GET  | `/api/batches` | 历轮合批记录 |

## 运行

### Docker Compose（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

gunicorn 固定单 worker + 多线程：会话状态在进程内存中，store 内有锁保护。

### 本地直接运行

```bash
pip install -r requirements.txt
python -m gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 app:app
# 或开发模式：python -m flask --app app run --port 8000
```

## 自测

```bash
python -m unittest tests.test_app -v
# 服务启动后可跑端到端 HTTP 检查：
python tests/e2e_check.py
# 推进与读取交错的 HTTP 压测（不变量 + 长详情编码/推进重叠）：
BASE_URL=http://127.0.0.1:8000 python tests/race_check.py
# 前端乱序守卫核对（零依赖 Node，加载真实 app.js + DOM/fetch 桩）：
node tests/frontend_order_check.mjs
```

覆盖：权重固定且只读、批量大小不影响数值、单跑/混跑逐位一致、
中途加入会话（历史不变 + 每轮一次前向）、回查 ready/pending、HTTP 冒烟，
以及并发交错下列表/详情快照恒一致、长详情编码不阻塞推进、
前端迟到旧列表/旧详情不覆盖新进度。

## 目录

```
app/
  __init__.py        Flask 路由与参数校验
  model.py           固定权重 RNN 小模型与合批前向
  store.py           会话存储、独立 RNG、逐轮合批推进、位置留档
  templates/index.html
  static/app.js, style.css
tests/
  test_app.py                 unittest 自测（含并发快照/编码重叠回归）
  e2e_check.py                HTTP 端到端验证脚本
  race_check.py               推进/读取交错 HTTP 压测与快照不变量核对
  frontend_order_check.mjs    前端响应乱序守卫核对（Node + vm DOM 桩）
Dockerfile, docker-compose.yml, requirements.txt
```

## 已知边界

- 状态保存在单进程内存中，重启即清空；水平扩多 worker 会破坏共享状态，
  因此 Compose 固定 1 个 worker。
- 续写长度上限 512（`app/store.py:MAX_LENGTH`）。
