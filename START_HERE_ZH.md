# Task 3：B0 / B1 / B2 运行指南

本包以你上传的项目为基础，保留20本说明书解析文本和已有评估代码，补齐三个 baseline 的答案生成、GPU配置、断点恢复和结果汇总。它是完整项目，可以单独解压运行，无需覆盖组员目录。

## 0. 这次要运行什么

| 条件 | 生成题数 | 输入 |
|---|---:|---|
| B0 | 595 | 问题和目标设备名称，无说明书正文 |
| B1 oracle-document | 595 | 在正确说明书内用 BM25 检索的前5页 |
| B1 open-corpus | 595 | 在全部20本说明书内用 BM25 检索的前5页 |
| B2 | 480 | 页码可靠的正确页面全文 |

总计2,265次答案生成。四组答案统一在480道可回答题上比较；B0/B1另报告595题的主要范围，包含510道可回答和85道不可回答题。3本版本不匹配说明书的题目不评分，但说明书仍作为open-corpus干扰项。Tesla只进入B0/B1答案评估，不进入B2。

默认配置：Qwen/Qwen3-8B，单GPU BF16，关闭thinking，greedy，seed=42，最多256个输出token，完整prompt最多8192 token，资料预算6144 token，BM25整页检索top-5。具体数值在 `configs/baselines.json`。这是可复现的起始实验配置，greedy遵循项目原DECISIONS；它不是Qwen作者推荐的采样配置。任何参数变化应使用新的输出目录、重跑所有比较条件。

模型commit保存在 `configs/model_lock.json`，prepare会复用锁定版本，不会每次跟随main更新。

## 1. 上传并解压

在你之前使用的PACE账户/项目空间里上传 `task3_baselines.zip`。可以用VS Code远程窗口拖入，或从自己电脑运行（替换用户名、主机与目标目录）：

```bash
scp ~/Downloads/task3_baselines.zip YOUR_GT_USERNAME@YOUR_PACE_LOGIN:YOUR_PROJECT_DIRECTORY/
```

在PACE终端进入上传目录：

```bash
unzip task3_baselines.zip
cd task3_baselines
```

使用有足够空间的项目目录：代码很小，但模型权重约16GB，安装PyTorch及下载缓存还需要额外空间。缓存默认放在项目 `.cache/`，不修改你原来的其他项目。

## 2. 安装独立环境

需要Python 3.10及以上，建议3.11。你之前若已能使用conda，可以先：

```bash
conda create -n manualqa-task3 python=3.11 -y
conda activate manualqa-task3
bash scripts/setup_task3.sh
```

若当前 `python3 --version` 已满足要求，直接运行setup即可。setup在本项目创建 `.venv`，不会改动PolicyDistill环境。若PACE需要先加载Python/conda模块，沿用你之前成功的模块命令；这里不假定你账户可访问哪个模块。

首次安装/下载需要联网。PyTorch CUDA版本由pip环境选择；真实兼容性用第4步验证。如已有课程指定CUDA PyTorch安装方式，先在本项目 `.venv` 中按课程方法安装，然后重跑setup；不要使用sudo。

## 3. 下载锁定的模型及分词数据

```bash
bash scripts/task3.sh prepare
bash scripts/task3.sh plan
bash scripts/task3.sh preflight
```

prepare会下载实际模型权重、tokenizer和NLTK分词数据，可重复运行并复用缓存。下载不需要GPU；若计算节点不能联网，先在允许联网的节点下载到共享项目目录。preflight只加载tokenizer，检查全部480道B2问题的正确页面在统一预算中完整保留。

plan应显示595、595、595、480。preflight应显示480个完整gold page通过检查。若页面超预算，先增大配置中的统一context/input预算，再用新的运行目录；B2不会静默截断正确页面。

## 4. 进入GPU计算节点

沿用你以前运行PolicyDistill时成功的PACE GPU申请方式。建议使用你之前的L40S；默认BF16需要支持BF16的GPU。不要在登录节点启动模型推理。

在已分配的GPU节点上，进入项目目录，检查：

```bash
nvidia-smi
.venv/bin/python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

应显示 `cuda: True` 和GPU名称。建议显存至少24GB，L40S等更宽裕。若GPU不支持BF16，可在开始全部实验前将dtype统一设为float16；CPU float32只用于明确的调试，不适合全量任务。

若希望任务在SSH断开后继续，使用包内 `scripts/pace_task3.sbatch`。**account、partition、GPU名称和QoS必须使用你账户已知可用的值**，不同PACE集群不相同，不能直接照抄示例占位符：

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION --gres=gpu:YOUR_GPU_TYPE:1 scripts/pace_task3.sbatch smoke
```

如果你所在ICE设置不需要account，则省略该参数；如果申请方式需要QoS，则加上你之前使用的QoS。必须从项目根目录提交。脚本默认4 CPU、48GB系统内存、8小时；按你队列限制调整。相同格式将最后的 `smoke` 改为 `full`、`calibrate` 或 `judge` 可运行后续阶段。每阶段完成且检查成功后再提交下一阶段，避免多个任务同时写同一目录。

## 5. 先跑小样本

在GPU计算节点：

```bash
bash scripts/task3.sh smoke
```

B0/B1各12题（10道共同可回答题+2道不可回答题），B2运行相同的10道可回答题。这个阶段完成生成、保存、词汇评分、拒答统计和汇总的整条流程。

查看：

```bash
cat results/smoke/summary.md
head -n 1 results/smoke/predictions/b0.jsonl
```

小样本报告显示INCOMPLETE/开发版是正常的，因为完整评估范围仍明确为480/595，不会把12道题伪装成全量。检查回答不为空、没有generation_status=failed，并查看一两题B1/B2的metadata中保存的实际上下文是否正确。

## 6. 跑完整baseline与基础评分

```bash
bash scripts/task3.sh full
```

依次进行：B2预算检查、四组答案生成、两种BM25检索评分、词汇与拒答评分、汇总。模型在一个生成进程中复用；每题结束后立即保存检查点。

断线/超时后重新进入GPU节点，使用同一个目录和环境，再运行同一条full命令。成功回答会跳过，失败题重试。若模型、配置、数据、关键代码或依赖版本变了，程序拒绝混合旧结果，应改用新的 `--run-dir`（参见第9节）。不能让两个作业同时写同一个run-dir。

## 7. 运行LLM-as-judge

基础结果出来后，在GPU节点运行：

```bash
bash scripts/task3.sh calibrate
```

查看 `results/judge_calibration/calibration_report.json` 和逐例分歧。20个case是已有代码的合成校准题，不是项目实验结果。评分规则采用现有五分制，4分及以上为通过；报告里需说明规则，人工查看明显评分分歧。

然后：

```bash
bash scripts/task3.sh judge
```

这会给已有回答打分并更新summary，不会重新生成答案。检查点复用相同回答的判断，primary和common之间也复用。默认使用同一个Qwen3 checkpoint作judge，这是实用起点；因judge与回答模型相同、judge仅看到问题/参考答案/回答，结果不等同于独立人工事实核查，应与词汇分数及错误样例一起解释。

## 8. 交给组员什么

完成后查看：

```bash
cat results/baselines/summary.md
```

重要结果：

- `results/baselines/summary.csv`：四组共同480题比较，以及B0/B1的primary595结果，分开显示。
- `results/baselines/predictions/`：四个逐题回答文件。
- `results/baselines/evaluation/`：逐题评分、分组指标、拒答结果和judge结果。
- `results/baselines/retrieval/`：BM25的Recall/MRR。
- `results/baselines/run_manifest.json` 和 `generation/`：模型版本、配置、代码/数据哈希、硬件和完成数量。

可以打包结果（不要打包模型缓存和虚拟环境）：

```bash
tar -czf task3_results.tar.gz results/baselines results/judge_calibration configs/baselines.json configs/model_lock.json
```

基础结果已完成但judge还未跑时，可先只打包 `results/baselines` 和 `configs`，报告中明确LLM评分尚未完成。最终写progress report需要根据真实输出写方法、分数和观察，本包不预填模型成绩。

## 9. 单独重跑与常见问题

单独生成某组（共用默认配置、lock；显式设cache变量）：

```bash
source scripts/task3_env.sh
"$TASK3_PY" run_baselines.py --method b0 --run-dir results/baselines
"$TASK3_PY" run_baselines.py --method b1_oracle --run-dir results/baselines
"$TASK3_PY" run_baselines.py --method b1_open --run-dir results/baselines
"$TASK3_PY" run_baselines.py --method b2 --run-dir results/baselines
```

新配置使用新目录，例如 `--run-dir results/experiment_v2`；随后 `evaluate_baselines.py --run-dir results/experiment_v2`。两种检索结果也必须用同一语料和unit，在新目录下通过 `run_bm25.py --output-dir ...`生成，最后对新目录运行summarize。shell快捷命令full使用固定默认目录，改配置后不要继续写旧结果。

- `CUDA unavailable`：先进入GPU作业节点，检查GPU和PyTorch安装，不要让CPU代替GPU跑完整模型。
- `No module named ...`：使用项目 `.venv`；重新运行setup。若设置了 `TASK3_PYTHON`，确保它指向该环境而不是旧环境。
- 下载失败：在联网节点重跑prepare，保持HF_HOME与后续推理一致。不要清空已经下载的cache。
- `Different code/model/config/data/subset`：旧结果和当前条件不相同。恢复原条件，或换新run-dir；不要修改检查点中的哈希。
- `generation failed`：程序保留失败原因后停止，修复后同一命令重跑；失败不计为拒答。
- `finish_reason=length`：回答触及输出上限，不一定错误。抽查截断案例；若要增加输出上限，所有条件统一配置并重跑。
- summary严格模式报缺文件：确认四组生成、两组retrieval、所有evaluation已完成。只对小样本用 `--allow-incomplete`。
- 不要通过删除缺失题、伪造拒答或复制参考答案来满足完整性。

运行离线测试：`bash scripts/task3.sh test`。测试中的stub仅验证程序行为，不代表真实Qwen实验。

## 10. 文件改动说明与方法备注

新增 `baseline_model.py`、`run_baselines.py`、`prepare_baselines.py`、`evaluate_baselines.py`、`summarize_baselines.py`、`configs/`、`scripts/`、Task3专用依赖和测试。

对原Python代码的修改限于答案评估的三个文件：`evaluation/answer/cli.py`（子集与GPU参数，避免残留旧judge报告）、`judge_backends.py`（device/dtype和上下文检查）、`run_llm_judge.py`（缓存纳入device/dtype）。另给README添加入口，并在.gitignore中排除缓存及运行结果。说明书文本、题目、`corpus.py`、BM25和检索评分未修改。

B0允许使用模型已有知识；B1/B2要求依据给定资料，并使用同一grounded prompt。所有条件都提供目标设备名称，以消除问题里“该设备”的指代歧义。因此报告应写明B0的必要指令差异，不能声称三个baseline的prompt字节完全相同。B1前5页中最后一页可能按统一token预算截断，原始来源和实际输入均保存在metadata；B2不截断。

官方接口参考（2026-11-09核对）：

- https://huggingface.co/Qwen/Qwen3-8B
- https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen3
- https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html

模型真实生成速度、GPU显存和回答质量必须由你的PACE小样本运行确认。开发环境的验证范围记录在 `validation/VALIDATION.md`。
