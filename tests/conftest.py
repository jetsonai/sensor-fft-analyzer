"""pytest 공통 설정: 저장소 최상위를 import 경로에 넣어 `from src import ...` 가 되게 한다."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


FS = 1000.0  # 테스트 신호의 샘플링 레이트 [Hz]


@pytest.fixture
def base_signal():
    """10 s 길이의 기준 신호: 중심 2048 + 10 Hz 사인파(진폭 300) + 가우시안 노이즈(표준편차 5).

    Returns:
        t (ndarray), x (ndarray)
    """
    rng = np.random.default_rng(0)
    n = int(FS * 10)
    t = np.arange(n) / FS
    x = 2048 + 300 * np.sin(2 * np.pi * 10 * t) + rng.normal(0, 5, n)
    return t, x
