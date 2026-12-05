# FashionIQ驱动的12维服装属性分类头

这是基于FashionIQ **train修改文本需求**设计、用iMaterialist保存的768维图像特征训练的12维属性识别模型。特征来源是Context-I2W官方CLIP ViT-L/14。

本交付默认使用 **B**，用于探索新增FashionIQ属性的变化判断与候选重排序实验。**A**用于消融对照和原始监督属性基线：当前已有标签验证表现A更稳，不能把B的新类别覆盖解释成准确性提升。

## 模型与词表

|属性头|输出类别数|
|---|---:|
|category|106|
|color|29|
|sleeve_length|6|
|sleeve_style|3|
|strap_style|6|
|neckline|12|
|pattern|30|
|material|29|
|texture|11|
|decorative_details|19|
|fit|3|
|garment_length|4|

合计258个输出；各头为Linear(768,256)→ReLU→Dropout(0.2)→Linear(256,K)，独立sigmoid分数，允许多标签共现。权重内含必要schema/config，与vocabulary中的属性ID及神经元顺序逐项核对。

- A：原始正例与明确语义派生标签，206类获得监督。
- B：同样的源标签，加132,663条训练集CLIP候选伪正例关系，伪标签权重0.3，256类获得监督。
- Clear和Maternity保留位置，但trained_class_mask为false，必须屏蔽。
- 上下位关系保留；Strapless不是Sleeveless，Puff Sleeves不是Short Sleeves。

## 已知训练结果

A/B各实际训练30个epoch，最佳epoch均为25。B袖长**3类条件**准确率86.11%，A为86.20%；它不是6类完整袖长准确率。7个可比较头在共同原始监督类别池的平均**观察召回@3**：A为84.88%，B为83.92%；**83.92%不是整体分类准确率**。

新增50类没有独立准确率。CLIP候选是未经人工确认的弱监督，VLM结果没有用作真值。分数尚未独立校准，不能当准确概率。PU类别先验也是实验假设，详见reports/training_report.md。

## 安装

已验证Python3.12.10、NumPy2.4.6、PyTorch2.12.0+cpu。建议独立虚拟环境；仅推理不需要transformers、pyarrow、训练数据或原始项目。

```shell
python -m venv .venv
# Windows：.venv\Scripts\activate
# Linux/macOS：source .venv/bin/activate
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

在本目录运行：

```shell
python examples/demo_inference.py --model B
python examples/verify_delivery.py
python examples/demo_inference.py --model B --features your_clip_features.npy
```

不提供--features时，示例仅生成固定随机数做接口测试，不代表真实图像预测或准确率。

## 最小使用示例

在`classification head`目录启动Python（路径带空格，命令行切换目录时请加引号）：

```python
import sys
from pathlib import Path
import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root / "inference"))
from inference_12_heads import Predictor, predict_from_features

features = np.load("your_clip_features.npy", allow_pickle=False)  # [N,768]
predictor = Predictor(root / "checkpoints" / "attribute_heads_B.pt")
result = predictor.predict_from_features(features)  # 也接受PyTorch张量
# predict_from_features(features) 无模型参数时同样默认加载B

color = result["color"]
mask = np.asarray(color["trained_class_mask"], dtype=bool)
valid_names = np.asarray(color["attribute_names"])[mask]
valid_scores = color["scores"][:, mask]
valid_ids = np.asarray(color["attribute_ids"])[mask]

# 词表读取：不要重新排序神经元或按名称自行拼接
import json
vocabulary = json.loads((root / "vocabulary" / "image_attribute_vocabulary.json").read_text(encoding="utf-8"))
print(valid_names, valid_scores.shape)
```

每个头返回attribute_names、attribute_ids、scores（NumPy [N,K]）、trained_class_mask，以及校准标志。输入会转float32并L2归一化；零向量、NaN/Inf或错误形状被拒绝。空批次[N=0,768]可返回空分数。

## 原图与使用边界

**权重不包含官方CLIP主干。** 若输入原图，应由调用方使用兼容的Context-I2W官方CLIP ViT-L/14及其RGB/224评估预处理先提取768维特征，再调用本接口。不能随意换成其他CLIP。历史兼容性依据为40张原图的数值复现抽检，并非对全部37,952张逐图重编码。

本包只交付已验证的特征接口，不提供或声称验证过predict(image_path)。不得沿用旧六头阈值，0.5在训练报告中仅作分布诊断。尤其A的未训练类别即使输出数值，也必须用trained_class_mask排除。

## 独立交付测试

在该交付目录中执行了示例及verify_delivery.py，使用固定种子7条768维特征，严格加载A/B权重，验证12头/258个有限分数、A206/B256监督掩码、Clear/Maternity屏蔽、词表属性ID和顺序、NumPy与Torch一致、空批次及无效输入检查。测试只导入本包inference目录，没有导入原项目的训练脚本；原图编码器没有作为本次测试项目。

实际测试版本和结果见reports/delivery_verification.json，文件内容校验见SHA256SUMS。模型文件约9.41 MiB/个，通过普通Git存储，无需LFS。交付不包含完整特征、图片、训练缓存、虚拟环境或官方CLIP检查点。
