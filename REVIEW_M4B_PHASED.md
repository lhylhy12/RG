# M4-B 分阶段训练与耦合对照可行性审阅

日期：2026-12-08。范围：用户提出的 Phase-0 独立单模、同起点三臂 Stage-2，以及 Lovász / EdgeHead 增量；本次只做分析，没有实现新训练模式或启动实验。

结论：有条件可行。聚焦 M4-B 是合理的资源选择，但尚无同协议证据证明其结构胜过 RGF。当前机制适合定位融合适配与单模保持的权衡，不能预先认定非对称冻结一定胜出。

## 已核实的实现与结果

- `rgbt/m4b_cmx.py` 删除 FRM，独立四尺度编码，使用 GN16 MLP256 的 D_R/D_T，四阶段原版 FFM 与 MLP512 融合头；融合分支不把特征回写编码器，但融合损失会反传进入参与训练的编码器。独立单模态头不等于编码器优化隔离。
- 当前三路损失为 `L_F + 0.5 L_R + 0.5 L_T`。用户提议的单位权重会改变单模保持与融合适配的比例；机制对照应固定权重再改变冻结策略。
- 当前代码尚无 Phase-0 / 三臂模式，学习率循环每步将各参数组设置为同一值；仅在建优化器时设置0.1倍不能落实差分学习率。
- 每轮 `wrapped.train()` 会重开随机层。MiT-B2含DropPath，单模态Decoder含Dropout2d；冻结梯度不等于固定训练特征。应在父模型切train后，对被冻结的编码器子模块和单头单独eval，参数关闭梯度且排除出优化器。FFM在backbone内，不能整体backbone.eval来冻结编码器。
- 当前按val缺失均值选择best。Arm 1的双单模固定时，该指标在固定评估下恒定，best通常留在首次验证，不能代表最终融合表现。三臂统一使用Stage-2末轮权重。
- 用户回传的三分之一数据纯CE test：RGB-only47.0474、Thermal-only48.4089；val则RGB51.6103、Thermal42.8317。它们是联合训练的分支，无法证明独立Phase-0上RGB恒强或Thermal恒弱。单次NCKD结果也不能证明所有蒸馏无效。

## 建议的最小对照

Phase-0：RGB和Thermal分别只用自身输入与CE，从相同ImageNet来源独立训练；固定训练步数与末轮规则。不从E2E-Joint分割权重提取分支冒充独立训练。固定优化器、batch、几何增强、单头结构和各模态自己的随机流；若未见收敛，仅称固定预算权重。

Stage-2每个种子共用同一Phase-0检查点对、相同融合完整初始化状态（包括BN buffer）、相同数据序列、步数、末轮规则与优化器重置规则。不同冻结臂计算量不同，另行报告实际时间与显存。

| 对照 | RGB分支 | Thermal分支 | 融合路 | 训练目标 |
|---|---|---|---|---|
| CE续训 | 各自继续CE | 各自继续CE | 无 | 对应单模CE |
| Arm 1 / DF-Freeze | 冻结并eval | 冻结并eval | 训练 | L_F |
| Arm 2 / Asym-Freeze-R | 冻结并eval | 训练 | 训练 | L_F + 0.5 L_T |
| Arm 3 / Sym-Unfreeze | 训练 | 训练 | 训练 | L_F + 0.5 L_R + 0.5 L_T |

可训练编码器统一0.1倍学习率，可训练单头与融合路1倍；CE续训也匹配对应分支的学习率、系数、增强和更新次数。冻结臂仍可计算单模分数，但不需要为冻结分支反传CE。

CE续训用于回答“是否只是多训练一段”；若最终想声称融合梯度改善单模编码器，还需对胜出臂做一次对应的detach对照：单模分支继续自身CE，融合路接收detach特征并正常训练。无需现在把所有组合铺开。

Arm 2是预先指定冻结RGB的假设。若要声称普适的强弱模态策略，需Phase-0的val依据及反向冻结控制；不按test结果切换方向。

E2E-Joint保留现有全量300轮实验作为工程基线，分别标注last与val-best。Phase-0预算加Stage-2预算需要单独列出；若实验总预算限制为300轮，应预先分配两阶段，不能默认各跑300轮再称等预算。阶段1/2总预算与端到端预算不匹配时，差异不能全部归因于耦合机制。

## 后续增量

Lovász：可以预先固定 `CE + 0.25 Lovász-Softmax` 为一次增量，输入概率、ignore255、`classes`策略和空间插值统一。作者实现的 `per_image=False` 对传入的batch展开排序；在常规DDP调用下是本rank的batch，不是自动跨卡或全数据集优化，因此固定卡数与每卡batch。0.25是实验设定，非已验证最优值。不在稀少类或test上反复扫权。

边界：40%错误集中在±2px且边界错率超过内部2倍，可作为预先固定的试验筛选条件，但不是边界为主要因果瓶颈的证据。在val定义原图GT多类别边界带，排除ignore，报告错误占比、边界面积占比、边界/内部条件错误率及逐类结果。细长物体可能几乎全部属于边界带；RGB与Thermal使用同一GT带。四分之一/全分辨率对照保持原图中的带宽含义与监督权重，并明确是特征接点还是监督分辨率发生变化。忽略区域的插值或缩放不得变成伪边界。

附加EdgeHead只有在单向读取既有特征、分割路径不依赖其输出时，才能在推理完全移除。LASNet的边界辅助监督可作灵感，但其Edge Sharpening Module属于持久主干结构，不能将整套方法照搬后直接声称零推理成本。Lovász与可移除辅助头可做到部署无新增运算；训练排序/反传仍有开销。

暂缓CWD/原型KD、高通、FMD、暗化有助于保持问题清楚，但理由应写成风险或优先级，而非已证明无效。特征通道对应不足、夜间信息缺失、BN跨状态混合都需要本任务证据才能成为因果结论。

## 允许的结论

| 观测 | 可支持的结论 | 不能直接推出 |
|---|---|---|
| Arm 1保留单模且融合提高 | 固定单模特征仍可训练有用融合 | 冻结优于全部自适应策略 |
| Arm 2融合优于Arm 1且RGB不变 | 此设置下，保留RGB并适配Thermal的策略有效 | Thermal-only必然改善或任意数据集RGB更强 |
| Arm 3融合提高、单模下降 | 同起点下出现融合适配与单模保持的经验权衡 | 已证明梯度冲突是唯一原因 |
| 解冻臂单模不优于匹配CE续训 | 不能把额外单模收益归因于融合耦合 | 融合本身没有价值 |

先完成纯CE核心比较，再给胜出策略加独立增量。单种子只用于筛选，关键结论需匹配种子复核；需要统计分析时按图像配对，避免把像素当独立样本。当前设计是研究骨架，不代表方法新颖性或投稿贡献已成立。

## 一手文献核对

网络检索工具未返回可用内容，以下通过直接读取一手网页/作者代码核实；未伪造检索引用。URL以代码形式记录，便于复查。

1. Wang, Tran, Feiszli. *What Makes Training Multi-Modal Classification Networks Hard?* CVPR2020：讨论容量和模态过拟合速率差异，提出Gradient-Blending；可支持诊断动机，不能证明固定RGB分阶段冻结最优。`https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.html`
2. Berman, Rannen Triki, Blaschko. *The Lovász-Softmax loss: A tractable surrogate for the optimization of the intersection-over-union measure in neural networks.* CVPR2018。论文 `https://arxiv.org/abs/1705.08790`；作者实现 `https://raw.githubusercontent.com/bermanmaxim/LovaszSoftmax/master/pytorch/lovasz_losses.py`。
3. Li et al. *RGB-T Semantic Segmentation with Location, Activation, and Sharpening.* TCSVT：论文明确含训练边界监督及持久ESM。`https://arxiv.org/abs/2210.14530`；作者模型 `https://raw.githubusercontent.com/MathLee/LASNet/main/toolbox/models/LASNet.py`。
4. Zhou et al. *Edge-aware Guidance Fusion Network for RGB-Thermal Scene Parsing.* AAAI2022：核对作者仓库标题/会议，未据此核实本提案诊断阈值或零推理成本。`https://raw.githubusercontent.com/ShaohuaDong2021/EGFNet/main/README.md`。

## 审阅记录

新鲜审阅代理：`/root/m4b_coupling_review`；模型请求 `gpt-6.1-sol`、推理强度 `xhigh`，因为本会话可用模型列表不含技能默认的 `gpt-6-astra`。审阅者独立读取了相关本地实现和结果，未独立复核文献；文献由执行者读取。核心修正获得一致意见。`review_independence: same-family`，`acceptance_status: provisional`。完整请求、答复和元数据保存在 `.aris/traces/research-review/2026-12-08_m4b_phased/`。
