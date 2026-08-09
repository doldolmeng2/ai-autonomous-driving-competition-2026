"""학습된 PIDNet 을 불러와 한 장씩 세그멘테이션하는 얇은 래퍼.

기존 lane_offset 노드에 끼워 넣기 쉽도록 만들었다. 지금 노드는
`segment_colors()` 가 HSV/YCrCb 임계값으로 색 분류 이미지를 만들고,
`make_white_mask()` / `make_green_mask()` 가 거기서 마스크를 꺼내 쓴다.
이 클래스의 `masks()` 가 같은 형태(0/255 uint8)를 돌려주므로 그 두 함수만
교체하면 되고, BEV 워프부터 뒤쪽 로직은 손대지 않아도 된다.

모델 정의와 가중치 로딩은 PIDNet 공식 레포 것을 그대로 쓴다.
레포 경로가 sys.path 에 있어야 한다(setup_pidnet.sh 가 배치해 준다).

사용 예:
    from dsbuild.segmenter import LaneSegmenter

    seg = LaneSegmenter('models/lane_pidnet_s.pt', 'models/dataset_info.json')
    pred = seg.predict(frame_bgr)          # (H, W) uint8, 값 = 클래스 id
    m = seg.masks(pred)
    white = m['lane_solid'] | m['lane_dashed']
    green = m['green_mat']
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _ensure_pidnet_on_path(pidnet_root=None):
    """PIDNet 레포를 import 할 수 있게 sys.path 에 넣는다."""
    candidates = []
    if pidnet_root:
        candidates.append(Path(pidnet_root))
    env = os.environ.get('PIDNET_ROOT')
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve().parents[1]
    candidates += [here / 'PIDNet', here.parent / 'PIDNet']

    for path in candidates:
        if (path / 'models' / 'pidnet.py').exists():
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
            return path
    raise ImportError(
        'PIDNet 레포를 찾지 못했다. lane_seg/setup_pidnet.sh 를 먼저 실행하거나 '
        'PIDNET_ROOT 환경변수로 경로를 지정할 것.\n'
        f'  찾아본 곳: {[str(c) for c in candidates]}'
    )


class LaneSegmenter:
    """학습된 차선 세그멘테이션 모델.

    model_path:   학습 결과 .pt (예: models/lane_pidnet_s.pt)
    dataset_info: export_dataset.py 가 만든 dataset_info.json.
                  클래스 이름과 **순서**가 여기 들어 있다. 순서가 학습 때와
                  다르면 예측 id 해석이 통째로 어긋나므로 반드시 같이 쓴다.
    """

    def __init__(self, model_path, dataset_info, arch='pidnet-s',
                 device='cuda', pidnet_root=None, half=False):
        import torch

        self._torch = torch
        _ensure_pidnet_on_path(pidnet_root)
        import models as pidnet_models

        info = json.loads(Path(dataset_info).read_text(encoding='utf-8'))
        self.class_names = list(info['class_names'])
        self.ignore_index = int(info.get('ignore_index', 255))
        self.name_to_id = {name: i for i, name in enumerate(self.class_names)}

        self.device = device
        self.half = bool(half) and device != 'cpu'

        model = pidnet_models.pidnet.get_pred_model(arch, len(self.class_names))
        state = torch.load(model_path, map_location='cpu', weights_only=False)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        model_dict = model.state_dict()
        # 학습 시 FullModel/DataParallel 로 감싸져 'model.' 접두사가 붙는다.
        loaded = {
            k[6:]: v for k, v in state.items()
            if k[6:] in model_dict and v.shape == model_dict[k[6:]].shape
        }
        if not loaded:
            loaded = {
                k: v for k, v in state.items()
                if k in model_dict and v.shape == model_dict[k].shape
            }
        if not loaded:
            raise RuntimeError(f'{model_path}: 모델과 맞는 가중치가 하나도 없다')
        self.loaded_tensors = len(loaded)
        model_dict.update(loaded)
        model.load_state_dict(model_dict, strict=False)

        model = model.to(device).eval()
        if self.half:
            model = model.half()
        self.model = model

    # ------------------------------------------------------------------
    def predict(self, image_bgr):
        """BGR 프레임 -> (H, W) uint8 라벨 맵. 값은 class_names 의 인덱스."""
        import torch.nn.functional as F

        torch = self._torch
        # 학습 때(BaseDataset.input_transform, city=True)와 같은 전처리여야 한다.
        tensor = image_bgr.astype(np.float32)[:, :, ::-1] / 255.0
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(tensor.transpose(2, 0, 1).copy()).unsqueeze(0)
        tensor = tensor.to(self.device)
        if self.half:
            tensor = tensor.half()

        with torch.no_grad():
            logits = self.model(tensor)
            logits = F.interpolate(
                logits.float(), size=image_bgr.shape[:2],
                mode='bilinear', align_corners=True,
            )
            return torch.argmax(logits, dim=1)[0].to('cpu').numpy().astype(np.uint8)

    def masks(self, pred, names=None):
        """라벨 맵 -> {클래스 이름: 0/255 uint8 마스크}.

        기존 노드의 white_mask / green_mask 와 같은 형태라 그대로 갈아끼울 수 있다.
        """
        wanted = names if names is not None else self.class_names
        out = {}
        for name in wanted:
            index = self.name_to_id.get(name)
            if index is None:
                continue
            out[name] = ((pred == index).astype(np.uint8)) * 255
        return out

    def lane_masks(self, pred):
        """기존 노드가 쓰는 두 마스크만 바로 돌려준다. (white, green)

        white 는 실선과 점선을 합친 것이다. 둘을 나눠 쓰고 싶으면
        masks() 로 개별 클래스를 받으면 된다.
        """
        parts = self.masks(pred, ['lane_solid', 'lane_dashed', 'green_mat'])
        white = cv2.bitwise_or(
            parts.get('lane_solid', np.zeros(pred.shape, np.uint8)),
            parts.get('lane_dashed', np.zeros(pred.shape, np.uint8)),
        )
        green = parts.get('green_mat', np.zeros(pred.shape, np.uint8))
        return white, green

    def colorize(self, pred, palette_bgr=None):
        """사람이 보는 컬러 이미지. 디버그 퍼블리시용."""
        if palette_bgr is None:
            palette_bgr = self.default_palette()
        return palette_bgr[pred]

    def default_palette(self):
        """configs/classes.yaml 이 있으면 그 색을, 없으면 기본 색을 쓴다."""
        palette = np.zeros((256, 3), np.uint8)
        fallback = [
            (30, 30, 30), (235, 110, 60), (40, 40, 235), (0, 195, 255),
            (70, 215, 40), (235, 220, 0), (225, 60, 240),
        ]
        try:
            from dsbuild.classes import ClassSet
            cset = ClassSet.load()
            for index, name in enumerate(self.class_names):
                entry = cset.by_name(name)
                if entry is not None:
                    palette[index] = entry.color_bgr
                    continue
                palette[index] = fallback[index % len(fallback)]
        except Exception:
            for index in range(len(self.class_names)):
                palette[index] = fallback[index % len(fallback)]
        return palette
