# CAPPM-CQ-PAIR

基于 [CAPPM](https://github.com/xu12341223/cappm) 的 MRI 与血浆蛋白多模态分类扩展。仓库提供类别对查询通信、决策复核、必要的消融对照及六项任务的验证集汇总。原始 CAPPM 源码、受试者数据、模型权重与训练日志由研究环境单独管理。

## 研究问题

- **CQ_PAIR** 在融合前为每个模态选择其预测概率最高的两个类别。另一模态结合自身特征和训练时更新的类别锚点生成消息。两路同时执行残差更新，再由 HealNet 融合。
- **Review V2** 在推理阶段比较融合头前两名与两个单模态头的预测。只有两路均支持候选类别并通过分差、概率比和训练集类别先验检查时才改判。复核不改变原始概率，因而不会单独改变 AUROC 或 AUPR。

## 验证集结果

每项任务独立训练。按受试者划分数据，划分种子为 42。以下为五个训练种子（0–4）的 Macro-F1 均值，单位为百分比。末列按未四舍五入的均值之差计算，单位为百分点。

| 任务 | CAPPM | CQ_PAIR | CAPPM + V2 | CQ_PAIR + V2 | 组合相对 CAPPM |
|---|---:|---:|---:|---:|---:|
| ANM | 58.29 | 60.44 | 57.88 | 61.03 | +2.74 |
| ANM_early | 54.51 | 56.37 | 53.92 | 56.44 | +1.93 |
| ANM_MMSE | 40.47 | 35.07 | 39.94 | 34.89 | −5.58 |
| ADNI | 35.41 | 34.85 | 35.36 | 34.80 | −0.62 |
| ADNI_early | 34.01 | 34.01 | 33.18 | 33.18 | −0.84 |
| ADNI_MMSE | 37.48 | 40.26 | 37.48 | 40.26 | +2.78 |

ANM 上，组合模型的准确率由 60.00% 提高到 61.64%。V2 在 CQ_PAIR 的基础上额外提升了 0.59 个百分点的 Macro-F1。六项任务来自 ANMerge 和 ADNI 两个队列，部分受试者跨任务重复。组合相对基线三项提升、三项下降，目前未验证稳定的跨队列增益。各方法按验证集 Macro-F1 选取检查点，表中没有独立测试集结果。

[validation.csv](results/validation.csv) 包含全部 24 组均值及主指标的种子间标准差（ddof=0）。分数取值为 0 到 1。在仓库根目录执行以下命令即可查看对比表，仅需 Python 标准库。

```bash
python check_results.py
```

## 代码入口

| 文件 | 用途 |
|---|---|
| [cappm_class_query.py](cappm_class_query.py) | ANM 三分类主实验，包含双向查询、锚点更新与训练适配 |
| [cq_extension/cappm_cq_ablation.py](cq_extension/cappm_cq_ablation.py) | 多任务通信实现、无锚点和单向通信等对照 |
| [cq_extension/review.py](cq_extension/review.py) | V2、组成规则对照、按受试者配对重采样 |
| [cq_extension/inference.py](cq_extension/inference.py) | 划分、预处理与检查点校验，三头推理 |
| [cq_extension/run.py](cq_extension/run.py) | 数据检查、多任务训练及验证入口 |

## 在已有 CAPPM 环境中运行

训练依赖原实验使用的六任务版 CAPPM 和经授权取得的中间数据。请在单独的本地工作副本中运行。保留本仓库的目录结构，将已获授权的基线目录 `cappm/`、`processing/` 和中间数据目录 `data/` 放在仓库根目录下。仅加载可信的 pickle 和 PyTorch 权重文件。基线版本可用 [baseline.sha256](baseline.sha256) 中的源码摘要核对。若不匹配，先核实原版模型、训练脚本和数据预处理接口。

以下命令适用于 Linux 和单卡 CUDA。原实验 PyTorch 版本为 2.8.0+cu128。请先安装适用于本机的 PyTorch，再安装其余依赖。已有检查点时，跳过对应训练步骤。

```bash
sha256sum -c baseline.sha256
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
python cq_extension/run.py --stage prepare --tasks ANM
python cappm_class_query.py --stage check --device cuda
```

### ANM 基线和 CQ_PAIR

仅在没有已有权重的干净工作目录中执行以下训练。基线和 CQ_PAIR 使用相同的编码器、训练损失和预算。每个种子训练 50 轮，批量 16，Adam，学习率 0.0001，恒定调度，gamma 0.95。

```bash
(
  cd cappm || exit 1
  python -u train.py --dataset ANM --data_root ../processed_data --model model \
    --epochs 50 --batch_size 16 --learning_rate 0.0001 --optimizer adam \
    --gamma 0.95 --lr_schedule constant --ckpt_path CAPPM_subject_split \
    --use_conflict --use_healnet --seeds 0 1 2 3 4 --device cuda --num_workers 4 --train
)
python -u cappm_class_query.py --stage train --run-name CQ_PAIR --seeds 0 1 2 3 4 --device cuda
python -u cq_extension/run.py --stage eval --tasks ANM --device cuda
```

### 其余任务和消融

```bash
python cq_extension/run.py --stage prepare --tasks ANM_early ADNI ANM_MMSE ADNI_early ADNI_MMSE
python -u cq_extension/run.py --stage run --tasks ANM_early ADNI ANM_MMSE ADNI_early ADNI_MMSE --device cuda
python -u cq_extension/run.py --stage eval --device cuda
```

若需重做核心消融，可在尚未训练这些对照的目录中运行以下循环。完整 CQ_PAIR 权重须已存在。

```bash
for stage in train eval
do
  python -u cq_extension/cappm_cq_ablation.py --project-root . --stage "$stage" \
    --dataset ANM --variants no_anchor mri_to_protein protein_to_mri \
    --seeds 0 1 2 3 4 --device cuda --split val || break
done
```

`ANM_MMSE` 使用五档标签，`ADNI_MMSE` 使用四档。训练末批仅一条时，将最后两批调整为 15 条和 2 条。所有任务的训练、评估输出保留在本地。注意网页上传不会自动过滤本机文件，提交前请检查文件列表。

## 数据与来源

基线来源为 [xu12341223/cappm](https://github.com/xu12341223/cappm)。本目录保留研究扩展及汇总统计，不提供上游代码的再分发许可或临床数据的使用授权。请根据原项目和数据提供方的要求取得访问权限。
