# seal-extractor 中文说明

[English README](README.md)

**基于 OpenCV + 视觉大模型的中文文档印章提取库**

---

## 核心能力

- 自动检测文档图片中的红色/蓝色印章区域（纯 OpenCV，无需 LLM）
- 逐个裁剪印章，通过视觉大模型识别文字并语义匹配字段
- 不依赖形状判断（圆形度/长宽比），大模型理解你的字段 `description`，任意形状/倾斜印章均可处理
- 支持任意 OpenAI 兼容接口（SiliconFlow、OpenAI、本地 Ollama 等）
- 同时提供同步 API 和异步 API

---

## 安装

```bash
# 克隆仓库
git clone https://github.com/Hypho/seal-extractor.git
cd seal-extractor

# 以开发模式安装（推荐）
pip install -e .

# 或直接安装依赖
pip install opencv-python numpy openai
```

---

## 快速上手

```python
from seal_extractor import SealExtractor

extractor = SealExtractor(
    api_key="sk-...",
    base_url="https://api.siliconflow.cn/v1",   # 换成你使用的 API 地址
    model="Qwen/Qwen3-VL-72B-Instruct",
)

result = extractor.extract(
    image="授权书.jpg",        # 文件路径 / Path 对象 / bytes 均可
    fields=[
        {
            "key": "company_seal",
            "label": "公章",
            "description": "公章（公司印章），圆形，包含公司名称，通常含'公司'、'有限'等字样",
        },
        {
            "key": "legal_seal",
            "label": "法人章",
            "description": "法人章（人名章），通常是 2-4 个汉字的人名",
        },
    ],
)

print(result["company_seal"]["seal_text"])   # "ABC科技有限公司"
print(result["company_seal"]["bbox"])        # {"x": 312, "y": 890, "width": 95, "height": 96}
# result["company_seal"]["seal_image"]  →  "data:image/jpeg;base64,..."（可直接嵌入 HTML）
```

---

## 返回结果结构

每个字段的返回值：

```python
{
    "seal_image":     "data:image/jpeg;base64,...",  # 裁剪后的印章原图
    "seal_thumbnail": "data:image/jpeg;base64,...",  # 缩略图（最大边长 150px）
    "seal_text":      "ABC科技有限公司",               # 印章内识别到的文字
    "bbox":           {"x": int, "y": int, "width": int, "height": int},  # 位置
    "reason":         "根据公章 description 匹配",    # 大模型的匹配原因
}
```

未匹配到印章的字段，以上所有值均为 `None`。

---

## API 说明

### `extractor.extract(image, fields, preprocess=False)`
完整流水线：检测 → 裁剪 → 大模型匹配。

### `extractor.detect(image, seal_type=None)`
仅检测印章区域，**不调用大模型**，返回 bbox 列表。

### `extractor.preprocess(image, remove_red=True, auto_crop=True)`
图像预处理：提取红色通道（去除印章干扰）+ 自动裁剪文档区域，返回处理后的 bytes。

### `await extractor.extract_async(image, fields)`
异步版本，适用于 FastAPI 等异步框架。

---

## 技术原理

### 印章检测（OpenCV）
将图像转换到 HSV 色彩空间，通过颜色分割提取红色/蓝色区域，形态学操作去噪后获取轮廓 bbox。

### 去红预处理
提取 BGR 图像的 R 通道：红色印章在 R 通道接近纯白，黑色文字接近纯黑，自然实现"去红留黑"。

### 大模型语义匹配
将原图（位置参考）+ 各印章裁剪图一起发给视觉大模型，通过字段 `description` 让模型判断哪个印章对应哪个字段，完全不依赖固定规则。

---

## License

MIT
