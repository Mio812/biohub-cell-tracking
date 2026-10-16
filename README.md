# Biohub — Cell Tracking During Development（Kaggle）

斑马鱼胚胎 3D+时间显微影像中的细胞检测、跨帧关联与分裂识别。
队伍 **Bioinformatics is not solution**（yuyizhu + dfgtde），比赛于 2026-09-29 结束。

## 最终成绩

| | 公榜（58 个视频） | 私榜（141 个视频，最终成绩） |
|---|---|---|
| 分数 | 0.96653 | **0.92235** |
| 排名 | 47 | **248 / 3950（铜牌）** |

最终勾选的两个提交（私榜取两者较高者）：

| 提交 | 内容 | 公榜 | 私榜 |
|---|---|---|---|
| 56567153 `c-m-j-k953-dl9` V1 | 公开 0.953 底座（修复截止 7.5 h → 9 h）+ J2 + M + 分叉否决 + C | 0.96653 | 0.92218 |
| 56477501 `c-m-j-e-base` V6 | V30 Harmonic Fusion 底座 + E+ + J2 + M + 分叉否决 + C | 0.95851 | **0.92235** |

两个 notebook 的完整源码在 [`final_notebooks/`](final_notebooks/)。

## 方案

以公开的强底座为主线，在它的最终图上叠加我们自己的后处理层。每一层都先在本地带标注的训练片上测量，再决定是否提交：

- **E+**：边一致性过滤，并把孤立节点重新接回轨迹。
- **J2**：用相邻帧图像的 FFT 互相关测出视野跳变（画面平移 5–17 µm），在跳变帧做位移补偿后重新关联。
- **M**：自训练的小型 3D CNN 有丝分裂检测器（3 帧 × 13 × 41 × 41 体素裁剪，3 个种子集成），在单子节点旁的孤立节点处补上第二个子细胞。
- **分叉否决**：对底座自带的、父节点打分低于阈值的分叉，删去后续较短的一支。
- **C**：灾难兜底。某个视频输出明显崩坏时，换成我们自己的流水线输出。
- **dl9**：发现公开 0.953 底座在运行满 7.5 h 后会对剩余视频降级处理（关掉重链、补缺口、安全分裂），本地测试床从未触发过。把截止时间改到 9 h 后，隐藏集上的视频全部完整处理（D123/D125）。

## 测量方法

- **测试床**：训练集里带标注的影片（起初只用 87 部有分裂的片，后来扩展到全部 199 部），使用官方评分器（royerlab 的 `tracking_cellmot`），M 用交叉验证分数。
- **先登记规则再看数字**：每个候选在出结果之前，就把上线条件写进 [`docs/FINAL_CHECKLIST.md`](docs/FINAL_CHECKLIST.md)。
- **公榜只做否决，不做挑选**：避免在 58 个公榜视频上过拟合。
- 完整的研究记录（D1–D151，含所有失败的尝试和被关闭的方向）在 [`docs/EDA_FINDINGS.md`](docs/EDA_FINDINGS.md)。

## 复盘：为什么私榜掉了 201 名

- 私榜明显更难，所有队伍的分数都大幅下降（第 1 名 0.978，金牌线 0.942）。
- 我们的层在私榜上相对底座仍然是正收益：0.953 公开 notebook 的作者在私榜上是 0.91780（第 703 名），我们是 0.92235。但收益只有约 +0.005，远小于本地测试床估计的 +0.02 和公榜上的 +0.013。
- 本地估计偏高的可能原因：训练片里伪影帧（冻结、跳变）约 12%，而隐藏集不到 2%；底座的检测器用全部训练片训练过，测试床对底座是样本内；而私榜视频与训练片的分布差异，我们无法在本地测量。
- 我们没有选中的 v5（56462011）在私榜上是 0.92410，是我们所有提交里最高的。

## 目录结构

```
src/biohub/          数据读取、评分封装等流水线代码
scripts/             全部分析、构建、校验与提交脚本（dNN_*.py 对应 EDA_FINDINGS 里的 DNN 条目）
  build_fusion_*.py    在公开底座 notebook 上追加 E / J / M / C 单元格
  verify_final.py      推送前逐行审计 notebook（只允许登记过的改动）
  m_deployed.py        与部署单元格逐边一致的 M + 否决复刻（D146）
final_notebooks/     最终勾选的两个 Kaggle notebook
docs/                FINAL_CHECKLIST.md（规则与提交记录）、EDA_FINDINGS.md（研究记录）、NOTES.md
```

**未包含**：比赛数据（Kaggle 规则不允许再分发）、`work/` 下的中间产物（约 179 GB）、训练好的 M 权重（Kaggle 私有数据集 `yuyizhu/biohub-mitosis-v1`）、Python 虚拟环境。脚本里的 `data/`、`work/` 路径需要在本地重新生成。

## 第三方代码与许可

- 底座 notebook：[`kunaldesale2408/biohub-cell-tracking`](https://www.kaggle.com/code/kunaldesale2408/biohub-cell-tracking)（Apache-2.0，公榜 0.953）与 [`flexonafft/biohub-harmonic-fusion`](https://www.kaggle.com/code/flexonafft/biohub-harmonic-fusion)（Apache-2.0）。`final_notebooks/` 中的底座单元格保持原样，我们的改动只在追加的单元格里，以及 `verify_final.py` 审计过的几行配置。
- 权重（仅在 Kaggle 上挂载，不在本仓库里）：pilkwang 发布的 DeepCenter / temporal UNet3D / support-pack 数据集，以及 anvithpothula 的 `biohub-v1284-head-s075`（CC0）。
- 评分器：[royerlab/kaggle-cell-tracking-competition](https://github.com/royerlab/kaggle-cell-tracking-competition)，本地以 `external/scorer` 使用，未纳入本仓库。
