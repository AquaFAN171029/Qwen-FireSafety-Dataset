from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from PIL import Image, ImageDraw
from tqdm import tqdm

import torch
from diffusers import QwenImageEditPlusPipeline

from config.device_config import DEVICE_CONFIG

# 背景参数
@dataclass(frozen=True)
class CanvasCfg:
    width: int
    height: int
    background_color: Tuple[int, int, int]
    box_border_width: int   # bouding box的粗细


@dataclass(frozen=True)
class BBoxCfg:
    allow_overlap: bool # 是否允许红框重叠 ( 只是为了保留可调整性， 但设置False)
    max_iou: float # 最大允许的红框重叠程度
    max_tries: int # 最高循环次数
    margin: int # 红款距离边上的最小距离


@dataclass(frozen=True)
class QwenCfg:
    model: str # 模型的版本
    dtype: str
    cpu_offload: bool
    guidance_scale: float
    true_cfg_scale: float
    num_inference_steps: int
    base_seed: int


@dataclass(frozen=True)
class OutputCfg:
    image_format: str
    quality: int
    save_previews: bool # 存不存带红框的底图
    save_labels: bool # 存不存label


@dataclass(frozen=True)
class GlobalCfg:
    canvas: CanvasCfg
    bbox: BBoxCfg
    qwen: QwenCfg
    output: OutputCfg


@dataclass(frozen=True)
class Paths: # 设置所有文件夹路径
    root: Path

    @property
    def lists(self) -> Path:
        return self.root / "lists"

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def inputs(self) -> Path:
        return self.root / "inputs"

    @property
    def aspect_ratios(self) -> Path:
        return self.inputs / "aspect_ratios"

    @property
    def equip_images(self) -> Path:
        return self.inputs / "equip_images"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def out_images(self) -> Path:
        return self.outputs / "images"

    @property
    def out_labels(self) -> Path:
        return self.outputs / "labels"

    @property
    def out_previews(self) -> Path:
        return self.outputs / "previews"

# 读categories。txt
def read_categories(path: Path) -> List[str]:
    cat = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            cat.append(ln)
    return cat

# 读counts。txt
def read_counts(path: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) != 2:
            raise ValueError(f"Invalid counts line: '{ln}'. Expected: <category> <number>")
        counts[parts[0]] = int(parts[1])
    return counts

# 读长宽比文件夹
def read_aspect_ratio(path: Path) -> float:
    s = path.read_text(encoding="utf-8").strip()
    r = float(s)
    if r <= 0:
        raise ValueError(f"Aspect ratio must be > 0. Got {r} in {path}")
    return r

# 读设备引导图
def list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    patterns = ("*.png", "*.jpg", "*.jpeg", "*.webp")
    out: List[Path] = []
    for p in patterns:
        out.extend(folder.glob(p))
    return sorted(out)

# 封装全局设置
def load_global_cfg(path: Path) -> GlobalCfg:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    canvas = CanvasCfg(
        width=int(raw["canvas"]["width"]),
        height=int(raw["canvas"]["height"]),
        background_color=tuple(raw["canvas"]["background_color"]),
        box_border_width=int(raw["canvas"].get("box_border_width", 6)),
    )
    bbox = BBoxCfg(
        allow_overlap=bool(raw["bbox_sampling"]["allow_overlap"]),
        max_iou=float(raw["bbox_sampling"]["max_iou"]),
        max_tries=int(raw["bbox_sampling"]["max_tries"]),
        margin=int(raw["bbox_sampling"].get("margin", 10)),
    )
    qwen = QwenCfg(
        model=str(raw["qwen"]["model"]),
        dtype=str(raw["qwen"].get("dtype", "bfloat16")),
        cpu_offload=bool(raw["qwen"].get("cpu_offload", True)),
        guidance_scale=float(raw["qwen"].get("guidance_scale", 1.0)),
        true_cfg_scale=float(raw["qwen"].get("true_cfg_scale", 4.0)),
        num_inference_steps=int(raw["qwen"].get("num_inference_steps", 50)),
        base_seed=int(raw["qwen"].get("base_seed", 100)),
    )
    out = OutputCfg(
        image_format=str(raw["output"].get("image_format", "jpg")).lower(),
        quality=int(raw["output"].get("quality", 95)),
        save_previews=bool(raw["output"].get("save_previews", True)),
        save_labels=bool(raw["output"].get("save_labels", True)),
    )
    return GlobalCfg(canvas=canvas, bbox=bbox, qwen=qwen, output=out)


# 定义红框重叠度IoU计算方法
def iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def sample_boxes(
    W: int, # 黑色背景的尺寸
    H: int,
    ratio_w_over_h: float, # 设备长宽比
    n_boxes: int,
    scale_min: float,
    scale_max: float,
    cfg: BBoxCfg,
) -> List[List[float]]:
    """
    在黑色背景上取 n_boxes 个红框
    高度是随机的一个scale取值乘黑色背景高度
    宽度是高度H乘设备长宽比
    """
    boxes: List[List[float]] = []
    tries = 0

    while len(boxes) < n_boxes and tries < cfg.max_tries:
        tries += 1

        h = random.uniform(scale_min, scale_max) * H
        w = ratio_w_over_h * h

        # clamp to canvas
        max_w = W - 2 * cfg.margin
        max_h = H - 2 * cfg.margin
        if w > max_w:
            w = max_w
            h = w / ratio_w_over_h
        if h > max_h:
            h = max_h
            w = ratio_w_over_h * h

        if w < 6 or h < 6:
            continue

        x1 = random.uniform(cfg.margin, W - cfg.margin - w)
        y1 = random.uniform(cfg.margin, H - cfg.margin - h)
        x2 = x1 + w
        y2 = y1 + h
        cand = [x1, y1, x2, y2]

        if not cfg.allow_overlap and boxes:
            if any(iou(cand, bb) > cfg.max_iou for bb in boxes):
                continue

        boxes.append(cand)

    return boxes

# 按坐标画红框
def render_layout(canvas: CanvasCfg, boxes: List[List[float]]) -> Image.Image:
    img = Image.new("RGB", (canvas.width, canvas.height), color=canvas.background_color)
    d = ImageDraw.Draw(img)
    for x1, y1, x2, y2 in boxes:
        d.rectangle([x1, y1, x2, y2], outline="red", width=canvas.box_border_width)
    return img

# 按坐标生成yolo的txt
def to_yolo_labels(boxes: List[List[float]], W: int, H: int, class_id: int) -> List[str]:
    lines = []
    for x1, y1, x2, y2 in boxes:
        w = x2 - x1
        h = y2 - y1
        cx = x1 + w / 2
        cy = y1 + h / 2
        lines.append(f"{class_id} {cx / W:.6f} {cy / H:.6f} {w / W:.6f} {h / H:.6f}")
    return lines


# 加载模型
def load_qwen(cfg: QwenCfg) -> QwenImageEditPlusPipeline:
    dtype = torch.bfloat16 if cfg.dtype.lower() in ("bf16", "bfloat16") else torch.float16
    pipe = QwenImageEditPlusPipeline.from_pretrained(cfg.model, torch_dtype=dtype)

    if cfg.cpu_offload:
        pipe.enable_model_cpu_offload()
        try:
            pipe.text_encoder.to("cpu")
        except Exception:
            pass

    return pipe

# 生图
def qwen_edit_two_images(
    pipe: QwenImageEditPlusPipeline,
    layout: Image.Image,
    equip_ref: Image.Image,
    prompt: str,
    negative_prompt: str,
    cfg: QwenCfg,
    seed: int,
) -> Image.Image:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.inference_mode():
        out = pipe(
            image=[layout, equip_ref],
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=cfg.guidance_scale,
            true_cfg_scale=cfg.true_cfg_scale,
            num_inference_steps=cfg.num_inference_steps,
            num_images_per_prompt=1,
            generator=gen,
        )
    return out.images[0]


# 检查模块
def validate_inputs(paths: Paths, categories: List[str], counts: Dict[str, int]) -> None:
    problems: List[str] = []

    for cat in categories:
        if cat not in DEVICE_CONFIG:
            problems.append(f"- '{cat}' not found in config/device_config.py (DEVICE_CONFIG key missing)")
            continue

        if cat not in counts:
            problems.append(f"- '{cat}' missing in lists/counts.txt")

        # aspect ratio file
        ar_file = paths.root / DEVICE_CONFIG[cat]["aspect_ratio_file"]
        if not ar_file.exists():
            problems.append(f"- missing aspect ratio file: {ar_file}")

        # equip directory & at least 1 image (required by your strategy)
        equip_dir = paths.root / DEVICE_CONFIG[cat]["equip_dir"]
        equip_imgs = list_images(equip_dir)
        if not equip_dir.exists():
            problems.append(f"- missing equip folder: {equip_dir}")
        elif not equip_imgs:
            problems.append(f"- equip folder has no images: {equip_dir}")

    if problems:
        msg = "Input validation failed:\n" + "\n".join(problems)
        msg += (
            "\n\nNaming must match exactly across:\n"
            "1) lists/categories.txt\n"
            "2) inputs/aspect_ratios/<category>.txt\n"
            "3) inputs/equip_images/<category>/\n"
            "4) DEVICE_CONFIG keys in config/device_config.py\n"
        )
        raise RuntimeError(msg)


# 一个类别内的生成函数
def run_category(
    cat: str,
    n: int,
    paths: Paths,
    gcfg: GlobalCfg,
    pipe: QwenImageEditPlusPipeline,
    global_start_idx: int,
) -> int:
    cfg = DEVICE_CONFIG[cat]

    class_id = int(cfg["class_id"])
    ratio = read_aspect_ratio(paths.root / cfg["aspect_ratio_file"])

    equip_dir = paths.root / cfg["equip_dir"]
    equip_paths = list_images(equip_dir)  # validated non-empty

    boxes_min = int(cfg["boxes_per_image_min"])
    boxes_max = int(cfg["boxes_per_image_max"])
    scale_min = float(cfg["scale_min"])
    scale_max = float(cfg["scale_max"])

    prompt = str(cfg["prompt"])
    negative = str(cfg.get("negative_prompt", ""))

    pbar = tqdm(total=n, desc=cat)
    idx = global_start_idx

    while pbar.n < n:
        n_boxes = random.randint(boxes_min, boxes_max)
        boxes = sample_boxes(
            W=gcfg.canvas.width,
            H=gcfg.canvas.height,
            ratio_w_over_h=ratio,
            n_boxes=n_boxes,
            scale_min=scale_min,
            scale_max=scale_max,
            cfg=gcfg.bbox,
        )
        if not boxes:
            continue

        layout = render_layout(gcfg.canvas, boxes)
        idx_str = f"{idx:06d}"

        # 黑底红框图
        if gcfg.output.save_previews:
            prev_path = paths.out_previews / f"{cat}_{idx_str}_preview.{gcfg.output.image_format}"
            layout.save(prev_path, quality=gcfg.output.quality)

        # label
        if gcfg.output.save_labels:
            yolo = to_yolo_labels(boxes, gcfg.canvas.width, gcfg.canvas.height, class_id)
            (paths.out_labels / f"{cat}_{idx_str}.txt").write_text("\n".join(yolo), encoding="utf-8")

        # 设备参考图
        equip_ref_path = random.choice(equip_paths)
        equip_ref = Image.open(equip_ref_path).convert("RGB").resize((gcfg.canvas.width, gcfg.canvas.height))

        # qwen
        seed = gcfg.qwen.base_seed + idx
        gen_img = qwen_edit_two_images(
            pipe=pipe,
            layout=layout,
            equip_ref=equip_ref,
            prompt=prompt,
            negative_prompt=negative,
            cfg=gcfg.qwen,
            seed=seed,
        )

        out_path = paths.out_images / f"{cat}_{idx_str}.{gcfg.output.image_format}"
        gen_img.save(out_path, quality=gcfg.output.quality)

        idx += 1
        pbar.update(1)

    pbar.close()
    return idx


# 主函数
def main() -> None:
    random.seed(42)

    paths = Paths(root=Path(__file__).resolve().parent)
    gcfg = load_global_cfg(paths.config / "global_config.yaml")

    categories = read_categories(paths.lists / "categories.txt")
    counts = read_counts(paths.lists / "counts.txt")

    paths.out_images.mkdir(parents=True, exist_ok=True)
    paths.out_labels.mkdir(parents=True, exist_ok=True)
    paths.out_previews.mkdir(parents=True, exist_ok=True)

    validate_inputs(paths, categories, counts)

    print(f"[INFO] Loading Qwen model: {gcfg.qwen.model}")
    pipe = load_qwen(gcfg.qwen)
    print("[INFO] Model loaded.\n")

    global_idx = 0
    for cat in categories:
        n = int(counts[cat])
        print(f"[CATEGORY] {cat}: {n} images")
        global_idx = run_category(
            cat=cat,
            n=n,
            paths=paths,
            gcfg=gcfg,
            pipe=pipe,
            global_start_idx=global_idx,
        )

    print("\n[ALL DONE]")
    print(f"images: {paths.out_images}")
    print(f"labels: {paths.out_labels}")
    print(f"previews: {paths.out_previews}")


if __name__ == "__main__":
    main()
