# 成员 A · 六属性候选推理交付

把整个 step5b 目录交付给成员 A。deliverable 下包含 CPU/CUDA 可配置的推理代码、官方视觉编码所需的 Context-I2W 源码及许可证、六个冻结分类头、词表、阈值、输出 JSON Schema、依赖清单和多图调用示例。

## 准备权重与依赖

1. 复用已有官方检查点，或从官方链接手动获取。默认放在 deliverable/weights/official_checkpoint.pt。文件大小为 2,532,409,369 字节，SHA256 为 155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4。包内未重复附带这份权重。缺少权重时图片推理和完整交付校验都会明确报错。[Context-I2W 官方源码](https://github.com/Pter61/context-i2w) · [官方检查点](https://drive.google.com/file/d/1yHv9SgY1-2KrAvd2MmFqH40x4P3gLotQ/view)
2. 安装 deliverable/requirements.txt 的依赖。CPU 验收环境为 Python 3.10.20、PyTorch 2.12.0+cpu、torchvision 0.27.0+cpu。若要用 GPU，请安装与目标驱动兼容的 CUDA 版 PyTorch 及匹配的 torchvision。
3. 默认源码位于 deliverable/context_i2w。可在 deliverable/config.json 设置 device、context_repo 和 context_checkpoint。相对路径以配置文件所在目录为基准。使用 FASHION_ATTR_CONFIG 可指定另一份配置。FASHION_CONTEXT_REPO、FASHION_CONTEXT_CHECKPOINT 和 FASHION_ATTR_DEVICE 可覆盖对应配置。设置应在每个进程首次调用模型前完成。

PowerShell 校验及运行示例，从收到的 step5b 根目录执行。

~~~powershell
(Get-FileHash -Algorithm SHA256 -LiteralPath './deliverable/weights/official_checkpoint.pt').Hash.ToLowerInvariant()
python -B verify_delivery.py --image './example.jpg'
cd deliverable
python -B example.py --device cpu '../example.jpg' '../another.jpg'
# 在已安装 CUDA 版 PyTorch 并确认设备可用时
python -B example.py --device cuda:0 '../example.jpg'
~~~

也可在 deliverable 中直接导入。示例中的路径请换成本地授权图片。

~~~python
import json
import os
from predict import initialize, predict

os.environ["FASHION_ATTR_DEVICE"] = "cpu"
initialize()
for path in ("example.jpg", "another.jpg"):
    print(json.dumps(predict(path), ensure_ascii=False, allow_nan=False))
~~~

模型在同一进程中复用。CUDA 无法使用时接口明确报错，可换用 CPU 启动新进程。若宿主程序已经导入其他项目的 model 或 third_party，使用独立 Python 进程避免同名模块冲突。

## 输出与验证范围

按固定顺序返回 category、color、sleeve_length、neckline、pattern、material_texture。每个属性包含 value、confidence、status 和完整的 probabilities。单标签 confidence 为选中类别的 softmax 分数。多标签 value 和 confidence 都为列表并逐项对应。unknown 表示没有类别达到冻结阈值，不能据此判定属性不存在。分数未做概率校准。

本包的 Context-I2W 编码器是来源未完全核实的兼容候选。第 4 步多标签结果为观察标签代理指标。GPU 尚未实测，三张真实服装照片验收尚未完成。图片功能测试验证运行和输出格式。包内无训练数据、图片或预提取训练特征。