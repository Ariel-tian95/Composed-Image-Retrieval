"""冻结官方 Context-I2W 与 memberb 12 头模型的批量特征接口。"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .memberb_adapter import MemberBAttributeAdapter


def _freeze_eval(module: torch.nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None


def assert_frozen_eval(modules: Sequence[torch.nn.Module]) -> None:
    """验证冻结状态；可在每个缓存批次后调用。"""
    for module in modules:
        if module.training:
            raise RuntimeError("原始模型必须保持 eval() 状态")
        for name, parameter in module.named_parameters():
            if parameter.requires_grad or parameter.grad is not None:
                raise RuntimeError(f"冻结模型参数状态异常：{name}")


def _official_context_module(context_root: Path):
    context_root = context_root.expanduser().resolve()
    src = context_root / "src"
    if not (src / "eval_retrieval.py").is_file():
        raise FileNotFoundError(f"找不到官方 src/eval_retrieval.py：{context_root}")
    for path in (str(src), str(context_root)):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    # Notebook 内若加载过另一份 Context-I2W，清除不同根目录的同名模块缓存。
    for name, loaded in list(sys.modules.items()):
        if not (
            name == "eval_retrieval"
            or name in {"eval_utils", "data", "params", "logger", "utils"}
            or name == "model"
            or name.startswith("model.")
            or name == "third_party"
            or name.startswith("third_party.")
        ):
            continue
        module_file = getattr(loaded, "__file__", None)
        if module_file is None:
            continue
        try:
            Path(module_file).resolve().relative_to(context_root)
        except ValueError:
            sys.modules.pop(name, None)
    return importlib.import_module("eval_retrieval")


@dataclass
class FrozenContextI2W:
    """调用官方 IVS、VTE、伪词映射及 CLIP 检索编码路径。"""

    model: torch.nn.Module
    img2text: torch.nn.Module
    preprocess: Any
    tokenize: Any
    device: torch.device

    @classmethod
    def load(
        cls,
        context_root: str | Path,
        checkpoint_path: str | Path,
        model_name: str = "ViT-L/14",
        clip_model_path: str | Path | None = None,
        middle_dim: int = 512,
        n_layer: int = 2,
        device: str = "cpu",
    ) -> "FrozenContextI2W":
        root = Path(context_root).expanduser().resolve()
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"找不到 Context-I2W 检查点：{checkpoint}")
        model_source = model_name
        if clip_model_path is not None:
            model_source_path = Path(clip_model_path).expanduser().resolve()
            if not model_source_path.is_file():
                raise FileNotFoundError(f"找不到 cir-model-weights 中的 CLIP 权重：{model_source_path}")
            model_source = str(model_source_path)
        module = _official_context_module(root)
        device_obj = torch.device(device)
        gpu = device_obj.index if device_obj.type == "cuda" else None
        if device_obj.type == "cuda" and gpu is None:
            gpu = 0
        args = SimpleNamespace(
            # 可直接从 Kaggle cir-model-weights 文件加载 CLIP 初始权重，epoch 检查点随后由官方 loader 覆盖。
            model=model_source,
            middle_dim=int(middle_dim),
            n_layer=int(n_layer),
            precision="fp32",
            gpu=gpu,
            distributed=False,
            dp=False,
            multigpu=[],
            use_bn_sync=False,
            resume=str(checkpoint),
            checkpoint_path=str(checkpoint.parent),
        )
        original_clip_load = module.load
        original_torch_load = torch.load

        def load_clip_on_selected_device(name: str, jit: bool = False):
            return original_clip_load(name, device=str(device_obj), jit=jit)

        # 官方 eval_retrieval 没有把 device 显式传给 CLIP loader；适配时固定到配置设备。
        module.load = load_clip_on_selected_device
        if device_obj.type == "cpu":
            def load_checkpoint_on_cpu(*args: Any, **kwargs: Any):
                kwargs.setdefault("map_location", "cpu")
                return original_torch_load(*args, **kwargs)

            torch.load = load_checkpoint_on_cpu
        try:
            if device_obj.type == "cpu":
                # 官方 loader 在 CUDA 主机上会因 gpu=None 误走 DDP 分支；仅加载期间强制 CPU 路径。
                with patch("torch.cuda.is_available", return_value=False):
                    model, img2text, preprocess = module.load_model(args)
            else:
                model, img2text, preprocess = module.load_model(args)
        finally:
            module.load = original_clip_load
            torch.load = original_torch_load
        model.to(device_obj)
        img2text.to(device_obj)
        _freeze_eval(model)
        _freeze_eval(img2text)
        from third_party.open_clip.clip import tokenize

        runtime = cls(model, img2text, preprocess, tokenize, device_obj)
        assert_frozen_eval(runtime.modules)
        return runtime

    @property
    def modules(self) -> tuple[torch.nn.Module, torch.nn.Module]:
        return self.model, self.img2text

    def assert_frozen_eval(self) -> None:
        assert_frozen_eval(self.modules)

    @torch.inference_mode()
    def encode_gallery(self, images: torch.Tensor) -> torch.Tensor:
        """官方 CLIP 全局图库特征，按 FashionIQ 检索流程 L2 归一化。"""
        images = images.to(self.device)
        features = self.model.encode_image(images)
        return F.normalize(features.float(), dim=-1)

    @torch.inference_mode()
    def compose_queries(
        self,
        reference_images: torch.Tensor | None,
        caption1: Sequence[str],
        caption2: Sequence[str],
        reference_image_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """使用 FashionIQ 官方模板与 IVS/VTE/pseudo-word 检索编码。"""
        batch_size = (
            reference_images.shape[0]
            if reference_images is not None
            else reference_image_tokens.shape[0]
            if reference_image_tokens is not None
            else -1
        )
        if batch_size < 0:
            raise ValueError("查询组合需要参考图像或官方 Context-I2W 图像 token 特征")
        if len(caption1) != len(caption2) or len(caption1) != batch_size:
            raise ValueError("reference 图像与两段修改文本的 batch 数量必须一致")
        texts = [
            (
                f"a photo of <|replace|> , {second} and {first}"
                if second.strip()
                else f"a photo of <|replace|> , {first}"
            )
            for first, second in zip(caption1, caption2)
        ]
        text_tokens = self.tokenize(texts).to(self.device)
        clip_text = self.model.encode_text(text_tokens)
        if reference_image_tokens is None:
            reference_tokens = self.model.encode_image_tokens(reference_images.to(self.device))
        else:
            reference_tokens = reference_image_tokens.to(self.device)
            if reference_tokens.ndim != 3:
                raise ValueError("reference_image_tokens 必须为官方 VTE 的 [B,L,vision_width]")
            expected_width = int(getattr(self.model, "vision_width", reference_tokens.shape[-1]))
            if reference_tokens.shape[-1] != expected_width:
                raise ValueError("reference_image_tokens 必须为官方 VTE 的 [B,L,vision_width]")
        pseudo_words = self.img2text(clip_text, reference_tokens)
        split_ind = int(self.tokenize(["<|replace|>"])[0][1].item())
        composed = self.model.encode_text_img_retrieval(
            text_tokens, pseudo_words, split_ind=split_ind, repeat=False
        )
        return {
            "text_features": F.normalize(clip_text.float(), dim=-1),
            "composed_features": F.normalize(composed.float(), dim=-1),
        }

    @staticmethod
    def topk(
        composed_features: torch.Tensor,
        gallery_features: torch.Tensor,
        k: int = 100,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if composed_features.ndim != 2 or gallery_features.ndim != 2:
            raise ValueError("检索特征必须为二维张量")
        if composed_features.shape[-1] != gallery_features.shape[-1]:
            raise ValueError("查询与图库特征维度不一致")
        count = min(int(k), gallery_features.shape[0])
        if count < 1:
            raise ValueError("图库不能为空")
        similarities = F.normalize(composed_features.float(), dim=-1) @ F.normalize(
            gallery_features.float(), dim=-1
        ).T
        return similarities.topk(count, dim=-1, largest=True, sorted=True)


@dataclass
class FrozenMemberB12Heads:
    """从外部 memberb checkout 加载官方 A/B Predictor 与有序适配器。"""

    predictor: Any
    adapter: MemberBAttributeAdapter
    device: torch.device
    inference_module: Any

    @classmethod
    def load(
        cls,
        memberb_root: str | Path,
        experiment: str,
        device: str = "cpu",
    ) -> "FrozenMemberB12Heads":
        if experiment not in {"A", "B"}:
            raise ValueError("memberb 12 头只支持 A 或 B")
        root = Path(memberb_root).expanduser().resolve()
        base = root / "classification head"
        inference_file = base / "inference" / "inference_12_heads.py"
        vocabulary_file = base / "vocabulary" / "image_attribute_vocabulary.json"
        checkpoint_file = base / "checkpoints" / f"attribute_heads_{experiment}.pt"
        for path in (inference_file, vocabulary_file, checkpoint_file):
            if not path.is_file():
                raise FileNotFoundError(f"缺少 memberb {experiment} 资源：{path}")
        inference_dir = str(inference_file.parent)
        if inference_dir in sys.path:
            sys.path.remove(inference_dir)
        sys.path.insert(0, inference_dir)
        loaded_heads = sys.modules.get("model_12_heads")
        loaded_heads_file = getattr(loaded_heads, "__file__", None)
        if loaded_heads_file is not None:
            try:
                Path(loaded_heads_file).resolve().relative_to(inference_file.parent.resolve())
            except ValueError:
                sys.modules.pop("model_12_heads", None)
        module_name = f"memberb_inference_12_heads_{experiment.lower()}"
        spec = importlib.util.spec_from_file_location(module_name, inference_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"不能导入 memberb 官方推理接口：{inference_file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        predictor = module.Predictor(checkpoint_file)
        device_obj = torch.device(device)
        # memberb 官方 Predictor 明确在 CPU 上处理输入和模型，不改其实现/权重。
        predictor.model.to(torch.device("cpu"))
        _freeze_eval(predictor.model)
        vocabulary = json.loads(vocabulary_file.read_text(encoding="utf-8"))
        adapter = MemberBAttributeAdapter.from_predictor(vocabulary, predictor)
        adapter.trained_class_mask = adapter.trained_class_mask.to(device_obj)
        result = cls(predictor, adapter, device_obj, module)
        result.assert_frozen()
        return result

    def assert_frozen(self) -> None:
        assert_frozen_eval((self.predictor.model,))

    @torch.inference_mode()
    def predict(self, normalized_clip_features: torch.Tensor) -> dict[str, torch.Tensor]:
        self.assert_frozen()
        features = normalized_clip_features.to(torch.device("cpu"))
        raw = self.predictor.predict_from_features(features)
        flat = self.adapter.flatten_prediction(raw)
        flat["scores"] = flat["scores"].to(self.device)
        flat["trained_class_mask"] = flat["trained_class_mask"].to(self.device)
        flat["attribute_valid_mask"] = flat["attribute_valid_mask"].to(self.device)
        self.assert_frozen()
        return flat


def load_external_models(config: Mapping[str, Any]) -> tuple[FrozenContextI2W, FrozenMemberB12Heads]:
    """从配置载入真实冻结模型；所有模型路径均由调用者提供。"""
    context_cfg = config["context_i2w"]
    memberb_cfg = config["memberb"]
    device = str(config.get("device", "cpu"))
    context = FrozenContextI2W.load(
        context_cfg["root"],
        context_cfg["checkpoint_path"],
        model_name=context_cfg.get("model_name", "ViT-L/14"),
        clip_model_path=context_cfg.get("clip_model_path"),
        middle_dim=context_cfg.get("middle_dim", 512),
        n_layer=context_cfg.get("n_layer", 2),
        device=device,
    )
    classifier = FrozenMemberB12Heads.load(
        memberb_cfg["root"], memberb_cfg["experiment"], device=device
    )
    return context, classifier
