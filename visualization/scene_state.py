from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from data.volume_data import SliceViewVolumeData, VolumeData


@dataclass
class VolumeSceneState:
    """Shared scene state for 2D and 3D viewers."""

    volume_data: VolumeData = field(default_factory=VolumeData)
    mpr_volume_data: SliceViewVolumeData = field(default_factory=SliceViewVolumeData)
    roi_overlay: object | None = None
    constellation_overlay: object | None = None
    current_view_mode: str = '2D_T1'
    cursor_ijk: tuple[int, int, int] = (0, 0, 0)

    def set_volume_data(self, volume_data: VolumeData) -> None:
        self.volume_data = volume_data
        self.reset_cursor_to_center()

    def set_mpr_volume_data(self, volume_data: VolumeData) -> None:
        self.mpr_volume_data.configure_from_volume(volume_data)

    def set_view_mode(self, mode: str) -> None:
        self.current_view_mode = str(mode).strip() or '2D_T1'

    def reset_cursor_to_center(self) -> None:
        shape = self.shape
        if len(shape) != 3:
            self.cursor_ijk = (0, 0, 0)
            return
        self.cursor_ijk = tuple(int(max(0, (dim - 1) // 2)) for dim in shape)

    @property
    def has_volume(self) -> bool:
        return bool(self.volume_data is not None and self.volume_data.raw_array is not None)

    @property
    def has_mpr_volume(self) -> bool:
        return bool(self.mpr_volume_data is not None and self.mpr_volume_data.has_volume)

    @property
    def shape(self) -> tuple[int, int, int]:
        shape = tuple(int(v) for v in (self.volume_data.shape or ())) if self.volume_data is not None else ()
        if len(shape) == 3:
            return shape
        return (0, 0, 0)

    def set_cursor(self, i: Optional[int] = None, j: Optional[int] = None, k: Optional[int] = None) -> tuple[int, int, int]:
        x_dim, y_dim, z_dim = self.shape
        cur_i, cur_j, cur_k = self.cursor_ijk
        new_i = cur_i if i is None else int(i)
        new_j = cur_j if j is None else int(j)
        new_k = cur_k if k is None else int(k)
        if x_dim > 0:
            new_i = max(0, min(x_dim - 1, new_i))
        else:
            new_i = 0
        if y_dim > 0:
            new_j = max(0, min(y_dim - 1, new_j))
        else:
            new_j = 0
        if z_dim > 0:
            new_k = max(0, min(z_dim - 1, new_k))
        else:
            new_k = 0
        self.cursor_ijk = (new_i, new_j, new_k)
        return self.cursor_ijk
