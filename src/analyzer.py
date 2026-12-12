"""신호 처리 모듈: 글리치 탐지, FFT, 피크 검출, 글리치-에러 연관 분석."""

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks, get_window

MAD_TO_SIGMA = 1.4826  # 정규분포에서 MAD를 표준편차로 바꾸는 계수


def estimate_fs(t):
    """타임스탬프 간격의 중앙값으로 샘플링 레이트를 추정한다."""
    if len(t) < 2:
        raise ValueError("샘플링 레이트를 추정하려면 샘플이 2개 이상 필요합니다.")
    dt = np.median(np.diff(t))
    if dt <= 0:
        raise ValueError("타임스탬프가 증가하지 않습니다.")
    return 1.0 / dt


def detect_glitches(x, z_thresh=6.0, min_gap=5):
    """1차 차분과 로버스트 z-점수로 글리치(순간 스파이크)를 찾는다.

    1) d = x[i+1] - x[i] 로 이웃 샘플 간 변화량을 구한다.
    2) 표준편차 대신 중앙값·MAD로 기준을 잡는다.
       (표준편차는 글리치 자체 때문에 커져서 기준이 느슨해지기 때문)
    3) |z| > z_thresh 인 위치를 찾는다.
    4) 스파이크 하나는 올라갈 때·내려올 때 두 번 걸리므로,
       min_gap 샘플 이내의 위치는 하나의 이벤트로 묶는다.

    Returns:
        ndarray[int]: 각 글리치의 대표 위치(원신호가 가장 크게 벗어난 샘플)
    """
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return np.array([], dtype=int)

    d = np.diff(x)
    med = np.median(d)
    mad = np.median(np.abs(d - med))
    scale = MAD_TO_SIGMA * mad
    if scale == 0:  # 신호가 거의 일정한 경우
        scale = np.mean(np.abs(d - med)) or 1.0
    z = (d - med) / scale

    hits = np.flatnonzero(np.abs(z) > z_thresh)
    if hits.size == 0:
        return np.array([], dtype=int)

    groups = np.split(hits, np.flatnonzero(np.diff(hits) > min_gap) + 1)
    result = []
    for g in groups:
        lo, hi = g[0], g[-1] + 1          # 차분 i는 x[i]와 x[i+1] 사이
        ctx = x[max(0, lo - 50): hi + 51]  # 주변 구간의 중앙값을 기준선으로 사용
        seg = x[lo: hi + 1]
        result.append(lo + int(np.argmax(np.abs(seg - np.median(ctx)))))
    return np.array(result, dtype=int)


def compute_fft(x, fs, window="hann"):
    """단측 진폭 스펙트럼을 계산한다.

    - 평균(DC)을 빼서 0Hz 성분이 가장 크게 나오는 것을 막는다.
    - 창 함수(기본 Hann)로 스펙트럼 번짐을 줄인다.
    - 진폭 보정: 2·|X| / sum(window) → 진폭 A인 사인파가 A 근처로 나온다.

    Returns:
        freqs (ndarray), amp (ndarray)
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        raise ValueError("FFT를 계산하려면 샘플이 2개 이상 필요합니다.")
    w = get_window(window, n) if window else np.ones(n)
    spec = rfft((x - x.mean()) * w)
    amp = 2.0 * np.abs(spec) / w.sum()
    amp[0] /= 2.0  # DC 성분은 2배하지 않음
    freqs = rfftfreq(n, d=1.0 / fs)
    return freqs, amp


def top_peaks(freqs, amp, n=3, min_hz=1.0):
    """스펙트럼에서 진폭이 큰 봉우리 n개를 (주파수, 진폭) 목록으로 돌려준다."""
    valid = freqs >= min_hz
    idx, _ = find_peaks(np.where(valid, amp, 0.0))
    idx = idx[np.argsort(amp[idx])[::-1]][:n]
    return [(float(freqs[i]), float(amp[i])) for i in idx]


def match_glitch_errors(glitch_times, events, window_sec=0.1):
    """각 글리치 시각 ±window_sec 안에 발생한 통신 에러 수를 센다.

    Returns:
        list[dict]: 글리치별 {"time_s", "n_errors", "codes"}
    """
    err_t = np.array([e.t for e in events])
    rows = []
    for tg in glitch_times:
        near = np.flatnonzero(np.abs(err_t - tg) <= window_sec) if err_t.size else []
        codes = sorted({events[i].code for i in near})
        rows.append({"time_s": float(tg), "n_errors": int(len(near)), "codes": codes})
    return rows
