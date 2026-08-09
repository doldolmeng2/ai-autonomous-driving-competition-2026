"""configs/classes.yaml 로딩과 색상 팔레트."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'classes.yaml'

# 팔레트에 정의되지 않은 id 가 마스크에 있으면 이 색으로 칠해서 눈에 띄게 한다.
UNKNOWN_COLOR_BGR = (0, 0, 255)
IGNORE_COLOR_BGR = (90, 90, 90)


@dataclass(frozen=True)
class ClassDef:
    id: int
    name: str
    color: tuple      # RGB
    desc: str = ''

    @property
    def color_bgr(self):
        r, g, b = self.color
        return (b, g, r)


class ClassSet:
    """클래스 목록 + id/이름 조회 + 오버레이용 팔레트."""

    def __init__(self, classes, ignore_index=255, draft=None):
        self.classes = tuple(sorted(classes, key=lambda c: c.id))
        self.ignore_index = int(ignore_index)
        self.draft = draft or {}

        self._by_id = {c.id: c for c in self.classes}
        self._by_name = {c.name: c for c in self.classes}
        if len(self._by_id) != len(self.classes):
            raise ValueError('classes.yaml 에 중복된 id 가 있다')
        if len(self._by_name) != len(self.classes):
            raise ValueError('classes.yaml 에 중복된 name 이 있다')
        if self.ignore_index in self._by_id:
            raise ValueError(
                f'ignore_index({self.ignore_index}) 가 클래스 id 와 겹친다'
            )
        for c in self.classes:
            if not 0 <= c.id <= 255:
                raise ValueError(f'클래스 id 는 0~255 여야 한다: {c.name}={c.id}')

        self._palette = self._build_palette()

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else DEFAULT_CONFIG
        with path.open(encoding='utf-8') as fp:
            data = yaml.safe_load(fp) or {}

        raw = data.get('classes')
        if not isinstance(raw, list) or not raw:
            raise ValueError(f'{path}: classes 목록이 비어 있다')

        classes = []
        for item in raw:
            color = tuple(int(v) for v in item['color'])
            if len(color) != 3 or not all(0 <= v <= 255 for v in color):
                raise ValueError(f"{item.get('name')}: color 는 RGB 3개 값이어야 한다")
            classes.append(
                ClassDef(
                    id=int(item['id']),
                    name=str(item['name']),
                    color=color,
                    desc=str(item.get('desc', '')).strip(),
                )
            )
        return cls(
            classes,
            ignore_index=int(data.get('ignore_index', 255)),
            draft=data.get('draft') or {},
        )

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.classes)

    def __iter__(self):
        return iter(self.classes)

    @property
    def ids(self):
        return [c.id for c in self.classes]

    @property
    def names(self):
        return [c.name for c in self.classes]

    def by_id(self, class_id):
        return self._by_id.get(int(class_id))

    def by_name(self, name):
        return self._by_name.get(name)

    def label_of(self, value):
        """오버레이/로그에 쓸 짧은 이름."""
        if int(value) == self.ignore_index:
            return 'ignore'
        found = self.by_id(value)
        return found.name if found else f'?{value}'

    def color_of(self, value):
        if int(value) == self.ignore_index:
            return IGNORE_COLOR_BGR
        found = self.by_id(value)
        return found.color_bgr if found else UNKNOWN_COLOR_BGR

    # ------------------------------------------------------------------
    def _build_palette(self):
        """(256, 3) uint8 BGR 룩업 테이블. colorize 를 palette[mask] 한 방에."""
        palette = np.full((256, 3), UNKNOWN_COLOR_BGR, dtype=np.uint8)
        for c in self.classes:
            palette[c.id] = c.color_bgr
        palette[self.ignore_index] = IGNORE_COLOR_BGR
        return palette

    def colorize(self, mask):
        """id 마스크 -> 컬러 BGR 이미지."""
        return self._palette[mask]

    def unknown_values(self, mask):
        """정의되지 않은 라벨 값 목록. 검수/검증용."""
        allowed = set(self.ids) | {self.ignore_index}
        present = set(np.unique(mask).tolist())
        return sorted(present - allowed)

    # ------------------------------------------------------------------
    def draft_color_to_id(self):
        """color_profiles.yaml 의 색 이름 -> 클래스 id."""
        mapping = {}
        for color_name, class_name in (self.draft.get('color_to_class') or {}).items():
            found = self.by_name(class_name)
            if found is None:
                raise ValueError(
                    f'draft.color_to_class 의 {class_name!r} 는 정의된 클래스가 아니다'
                )
            mapping[color_name] = found.id
        return mapping

    def draft_priority(self):
        """겹친 픽셀을 정할 색 이름 우선순위(높은 것부터)."""
        order = list(self.draft.get('priority') or [])
        mapping = self.draft_color_to_id()
        # 우선순위에 안 적힌 색이 있어도 뒤에 붙여서 조용히 빠지지 않게 한다.
        order += [name for name in mapping if name not in order]
        return [name for name in order if name in mapping]
