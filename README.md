# E-IO v0.3

> 自选 · 自拼 · 自评 · 篡改 · 抓取 · 演化

E-IO 是一个小型训练项目：AI 不是背答案，而是**从词组池里自己挑词组、自己拼出输出**，由"评审"判断：

| 打分 | 意思 | 默认权重 |
|---|---|---|
| **意思（meaning）** | 评审模型认为输出和正确答案像不像 —— **不要求一模一样** | 1.0 |
| **可读（readable）** | 人能不能看懂：拼接处是否自然、有没有重复、长度是否合适 | 0.5 |
| **风格（style）** | 像自己以前的成功、不像别人的成功 → 形成自己的风格 | 0.3 |

意思相似度 ≥ 0.55 且可读性 ≥ 0.6 就算**成功**。

## v0.2 新增

### 1. 不设限：随机信息 + 篡改（`--free`）
* 拼的时候会混入**任意类型的随机词组**（不只是本类型的）；
* 每个词组都可能被**篡改**：改字、删字、叠字、换位、插入随机、嫁接、倒序；
* 每次篡改都记录"篡改前 → 篡改后、得分变化"，存在 `mutations.jsonl`；
* 篡改率是**自己进化的**：篡改后变好就多篡改，变差就少篡改（`--free` 时上限 90%）；
* `--keep-mutations`：篡改出来、而且更好的句子**写回知识库**，下一代当成真信息来学 —— 看看被篡改的信息会把它带到哪里。
* `eio mutations` 看实验结果：哪种篡改最常有用、哪些例子变好、哪些变糟。

示例数据上的结果：篡改大约 16% 变好、64% 变差；"换位"和"删字"最常有用，"倒序"和"改字"最伤。智能体会自己把篡改率从 15% 降到 1% 左右。

### 2. 硬盘 + CPU
* 抓来的信息存在硬盘知识库 `eio_data/store.db`（SQLite 单文件）；
* 每个智能体在**自己的 CPU 进程**里工作：从硬盘读知识库和自己的权重 → 训练一代 → 写回硬盘；
* `--cpu 0.5` = 只用一半的 CPU 核心给 AI；`--workers 4` 直接指定进程数；
* 权重用稀疏格式存盘（`runs/eio/agents/*.npz`），接着练用 `--resume`，词表变大时自动扩容、旧记忆保留。

### 3. 爬虫配件 + 自我演化
* `eio crawl` 通过你自己的网络抓网页文字，切成句子存进知识库；默认遵守 robots.txt、每页间隔 1 秒、只在起始网站内抓，有断点续抓队列；
* 抓来的句子会自动切成短分句、变成"自测题"（题目 = 句子里随机抽几个词组，答案 = 原句）；
* 词组太多时，会先按题目从资料里检索相关的几份，再从中挑词组；
* `eio evolve`：**抓 → 存 → 训练 → 再抓**，循环 N 轮；
* 每 3 代做一次**自然选择**：落后最强者 25% 以上的智能体被淘汰，由最强者的变异后代接替（家谱记在报告里）。

## 快速开始（终端）

```bash
pip install -r requirements.txt
python -m eio init                                  # 示例数据：36 道题，问候 / 天气 / 学习
python -m eio train                                 # 20 代 × 10 轮，多进程用 CPU
python -m eio report
python -m eio gen -c 天气 -p 外面下雨了

python -m eio train --free --keep-mutations --out runs/free   # 不设限 + 篡改实验
python -m eio mutations --run runs/free

python -m eio crawl -t 天气 -u https://zh.wikipedia.org/wiki/天气 --pages 20 --include "/wiki/[^:]+$"
python -m eio store --show 5                        # 看知识库
python -m eio evolve -t 天气 --cycles 3 --pages 10 --free --keep-mutations --include "/wiki/[^:]+$"
```

## v0.3：知识不够时自己去找（硬盘优先，再上网）

知识库就在训练者自己的硬盘上（`eio_data/store.db`）。E-IO 有两个爬虫：

- **本地爬虫**：在你硬盘上爬。支持 txt / md / csv / json / html / docx 等；只读，不改不删不上传。
- **网络爬虫**：通过你的网络爬网页（默认中文维基，可加 `--source baike`），遵守 robots.txt。

当它碰到“知识不够”的题目（知识库里相关句子少于 `--min-hits`，默认 20），按这个顺序自动补：

1. 查硬盘知识库 → 够了就直接用
2. 本地爬虫按题目关键词翻你指定的硬盘目录，把相关句子**临时调过来**（放在临时调用区，24 小时后过期；`eio store --promote` 可永久留下）
3. 还不够 → 上网爬，存进硬盘
4. 用新知识快速续训（默认 6 代 × 10 轮），再回答

```bash
eio local --roots D:\资料                          # 把硬盘资料编进知识库；以后再跑只更新改过 / 新增 / 删除的文件
eio learn -t 台风 -p 台风天能出门吗 --roots D:\资料   # 只补知识，不训练
eio ask -c 台风 -p 台风天能出门吗 --roots D:\资料     # 不够就补 → 续训 → 回答（类型可以是新的）
eio train --fill --roots D:\资料                   # 训练前每个类型都检查一遍，不够自动补
eio evolve -t 台风 --roots D:\资料 --cycles 3        # 每轮先翻硬盘再上网
eio serve --roots D:\资料                          # API 多一个 POST /ask：不会就先去学
eio store --promote / --purge                     # 临时知识转永久 / 清掉过期的
```

`--no-web` 只用硬盘不上网；`--source wiki --source baike` 选网上来源；`--pages-fill` 每个关键词抓几页。
EXE 菜单：`b` 本地爬虫，`c` 问它（不会就先学）。

## API（自带一个已训练好的模型 models/demo）

```bash
python -m eio serve                 # 打开 http://127.0.0.1:8000/ 就能在网页里试
python -m eio serve --run runs/eio  # 用你自己训练的模型
python -m eio serve --host 0.0.0.0 --port 8000   # 让局域网 / 服务器访问
```

| 接口 | 说明 |
|---|---|
| `GET /` | 试用网页 |
| `GET /info` | 模型信息：类型、词组数、每个智能体的成功率 |
| `GET /gen?category=天气&prompt=外面下雨了&n=5` | 生成 |
| `POST /ask` JSON `{"category":"台风","prompt":"台风天能出门吗"}` | 不会就先学（硬盘 → 网络 → 续训）再回答，可问新类型 |
| `POST /gen` JSON `{"category":"天气","prompt":"外面下雨了","n":5,"ref":"可选参考答案","mutate":0.2}` | 生成（`ref` 给出时返回和参考答案的相似度，`mutate` 让它篡改着输出） |

自带模型：40 代 / 400 轮，3 个类型（天气 / 学习 / 问候），297 个词组，最强智能体成功率 92%。
EXE 菜单里按 `a` 也能启动 API。部署到网上：仓库里有 `Dockerfile` 和 `render.yaml`（Render 免费套餐可直接用）。

## EXE

* **双击 `E-IO.exe`** 进入中文菜单：生成数据 / 训练 / 不设限训练 / 爬虫 / 自我演化 / 生成 / 报告 / 篡改报告 / 知识库。
* 也可以在 cmd 里带参数：`E-IO.exe evolve -t 天气 -u <网址> --cycles 3`。
* 打包：Windows 上双击 `build_exe.bat`，或推到 GitHub 在 Actions 里运行 **Build E-IO**（Windows / Linux / macOS 三个版本）。

## 用自己的数据

* `data/train.jsonl` 每行一道题：`{"category": "天气", "prompt": "下雨了", "target": "外面下雨了，记得带伞"}`
* `data/corpus/<类型>.txt` 每行一条资料
* 或者全靠爬虫：`eio crawl -t 类型 -u 网址`，`eio store --add 类型 句子1 句子2` 手动加

## 常用参数（`eio train` / `eio evolve`）

| 参数 | 说明 |
|---|---|
| `--generations 20` / `--gen-epochs 10` | 代数 / 每代轮数 |
| `--agents 3` | 智能体个数 |
| `--threshold 0.55` / `--read-threshold 0.6` | 多像算"像" / 多通顺算"能看懂" |
| `--free` | 不设限：随机信息 30% + 篡改率 15% 起，可进化到 90% |
| `--wild` / `--mutate` | 单独设置随机信息概率 / 初始篡改率 |
| `--keep-mutations` | 更好的篡改结果写回知识库 |
| `--cpu 1.0` / `--workers N` | CPU 占用 |
| `--max-vocab 3000` / `--max-items 400` | 词组上限 / 每次训练抽多少题（越大越慢越吃内存） |
| `--grab N` | 自己挑 N 份资料组成词组池 |
| `--peer 0.5` / `--style 0.3` | 向别人学的力度 / 坚持自己风格的力度 |
| `--no-select` | 关闭淘汰和变异后代 |
| `--judge embed` / `--jieba` | 句向量评审 / jieba 分词（需另外安装） |
| `--resume` | 接着上次的权重继续 |

## 已知局限

* 只能用知识库里出现过的词组（加上篡改造出的新字串），没见过的题目只能就近拼。
* 网页抓来的句子比示例难得多：短时间训练成功率只有百分之十几，需要更多代数。
* 维基这类网站会带"分类""模板"等杂句，用 `--include` 限制网址能好很多。
* 默认中文每 2 个字切一组，开 `--jieba` 会自然很多；内置评审看字面重合，`--judge embed` 更懂同义改写。
* 爬虫请只抓你有权使用的网站，别把 `--delay` 调得太小。

## 许可证

GPL-3.0（见 LICENSE）。
