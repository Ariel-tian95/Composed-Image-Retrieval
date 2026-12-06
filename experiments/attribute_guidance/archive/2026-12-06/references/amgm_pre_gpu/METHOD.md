# 数学定义与优化协议

## 输入与空间

原始 `q0=normalize(ContextI2W(reference,text))` 不改变。原ViT-L/14 `encode_image_tokens` 返回 `[1,257,1024]`（含CLS，尚未ln_post/proj）；本模块排除CLS，逐Patch应用冻结 `visual.ln_post`、`visual.proj`，再L2归一化为 `[1,256,768]`。这只是将Patch投影到共享维度的工程接口，CLIP并未逐Patch接受与文本一一对应的定位监督；不宣称等价于全局检索向量或VTE内部latent。缓存绑定图片、源码、checkpoint和预处理摘要。

文本概念 `c=normalize(E('a photo of a garment with <native value>'))`，属性类型也独立编码，注意力Query初值 `m=(c+E(attribute))/2`；源已知另编码s，未知源为0并记录掩码。每行保留属性名、操作、source/target/excluded和可靠性。多个Remove排除值拆成独立操作，不通过否定句独自建立负向语义。

方向d：Modify且袖长/领口源明确且互斥时取c-s；其他Modify和Add取c；Remove取-c；Keep残差为0，由显式保留约束损失保护。多标签Add不减去共存属性。Relative/冲突/未知、未训练类别及缺可靠参考的隐式Keep弃权。参考证据不会为未知源捏造绝对状态。

## 单层注意力与融合

共享可训练P为64×768；初始取前64坐标的单位投影，不是随机高维MLP。令 Q=sqrt(h)*normalize(Pm)，K=sqrt(h)*normalize(Pv)，则 `A=softmax(Q K^T/sqrt(h))`，屏蔽无效Patch并屏蔽无效操作行。Value使用投影后的768维局部向量v，`z=A v`。每行的证据锚为已知源s，否则为正概念c，与z余弦形成局部一致性u。

逐行增益 `g=(0.5+sigmoid(local_gain*u))*2*sigmoid(operation_gain[type])`；如果提供全局参考特征，乘以 `1+0.1*tanh(global_gain)*cos(global,m)`。残差只沿显式方向d：`delta_a = g_a*r_a*d_a`；可靠度r来自明确解析分数（无分数时1）或必要的参考证据，不将未经校准置信当真实概率。有效非Keep项平均后按L2截断至1；`q=normalize(q0+0.08*delta)`。alpha配置只接受[0,0.2]。alpha=0、无有效操作或局部证据全部无效时返回原q0，逐位相同。

F为关闭属性注意力的均匀局部池化诊断，并将局部一致性置0，梯度不经P；其余初值和方向相同。注意力只影响显式方向强度，无法独立控制任意局部语义；这种限制换取可审计性，也可能损失表达能力。

## 协议B及损失

初始检索排除参考图取Top100，六头只作用于候选/参考真实图像特征，绝不将图像属性头作用于组合query解释成准确概率。复用scoring.py可靠证据和adaptation.py的feedback_target函数（只复用目标构造，不调用IVS更新）：`a=softmax(s/0.07)`；未知候选保留a_i，可靠集合M内按 `softmax(s_M/0.07+2*f_M)` 重新分配原a_M质量。目标detach，少于5个可靠候选或教师与原分布数值等价时跳过优化并返回q0。

- 反馈：`L_f=KL(t || softmax(q*galleryTop100^T/0.07))`。
- 操作：`L_o=mean_a r_a*max(0,0.01-dot(q-q0,normalize(d_a)))`，逐项短缺独立非负，其他属性不能抵消某项违反；仅是共享空间方向代理，不是已验证语义损失。
- 保持：`L_p=||q-q0||^2 + sum_Keep dot(q-q0,normalize(m_a))^2`。
- 总损失：`L=L_f+0.1*L_o+10*L_p`。无区域真值，不启用grounding/熵损失，不把稀疏性当概念监督。

仅AMGM参数参与AdamW，lr=1e-4、weight_decay=0、3步、梯度裁剪0.1。每次重新建立优化器，结束finally恢复全部新增初始参数及清空梯度，不跨查询累积；非有限或最终漂移>0.15返回q0。q0本身、候选/参考特征和教师目标均detach，原模型不进入优化器。

初始确定性语义残差非零，因此保持损失首步即可产生梯度；显式记录每个损失及参数的梯度。hinge若已满足0.01边界则梯度为0，这是实际观察到的饱和，不宣称它始终提供训练信号。Keep专用gain当前无学习路径；不提供全局参考时global_gain无梯度。没有参数幅度正则（避免将首步零梯度项冒充有效保护），使用残差和漂移硬边界。

## 评价

实现A原始、D无更新确定性语义引导、E三步AMGM、F无属性注意力、G仅可靠候选反馈置乱。G不置乱操作Token，是教师质量消融；合成实验另测试Token语义置乱。B原重排/C原IVS保留在历史入口，不将其未运行结果加入当前表。H、I、J本轮未执行。

全部组使用相同完整图库、查询和参考排除规则；不丢弃解析失败/回退查询。完整排序落盘后才关联目标。输出R@10/50/100、MRR@100、精确全库名次变化。预设E-A/E-D/E-F/E-G×4指标，参考图聚类bootstrap2000、sign-flip10000、阶段内16检验Holm；CI为未校正描述区间。没有真实结果前不报告显著性。
