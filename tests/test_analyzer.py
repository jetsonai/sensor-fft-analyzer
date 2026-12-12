"""analyzer 모듈 테스트: Welch FFT 피크, 청크 단위 글리치 탐지, 청크 경계 처리."""

import numpy as np
import pytest

from src import analyzer
FS = 1000.0  # 테스트 신호의 샘플링 레이트 [Hz] (conftest.base_signal 과 같은 값)


def feed_in_chunks(detector, t, x, bounds):
    """bounds 위치에서 잘라 청크 단위로 넣고, 마지막에 finish()까지 호출한다."""
    edges = [0, *sorted(bounds), len(x)]
    for a, b in zip(edges[:-1], edges[1:]):
        detector.feed(t[a:b], x[a:b])
    detector.finish()
    return [k for k, _, _ in detector.found]


def welch_spectrum(x, fs, chunk, seg_sec=4.0):
    w = analyzer.StreamingWelch(fs, nperseg=round(fs * seg_sec))
    for a in range(0, len(x), chunk):
        w.feed(x[a:a + chunk])
    return w.result()


# ---------------------------------------------------------------- Welch FFT

@pytest.mark.parametrize("chunk", [10_000, 3_333, 1_000, 7])
def test_welch_top_peak_is_60hz(chunk):
    """60 Hz 사인파(+DC·노이즈)를 넣으면 1위 피크가 60 Hz ±1 Hz, 진폭도 맞아야 한다."""
    rng = np.random.default_rng(1)
    t = np.arange(int(FS * 10)) / FS
    x = 2048 + 100 * np.sin(2 * np.pi * 60 * t) + rng.normal(0, 5, t.size)

    freqs, amp = welch_spectrum(x, FS, chunk)
    (f1, a1), *_ = analyzer.top_peaks(freqs, amp, n=3)

    assert f1 == pytest.approx(60.0, abs=1.0)
    assert a1 == pytest.approx(100.0, rel=0.05)  # 진폭 보정이 맞으면 100 LSB 근처


def test_welch_peak_with_stronger_low_freq_component():
    """더 큰 저주파 성분이 있어도 60 Hz 피크가 상위에 정확히 잡혀야 한다(피크 순서 확인)."""
    t = np.arange(int(FS * 10)) / FS
    x = 50 * np.sin(2 * np.pi * 60 * t) + 200 * np.sin(2 * np.pi * 10 * t)
    peaks = analyzer.top_peaks(*welch_spectrum(x, FS, 2_500), n=2)
    assert [round(f) for f, _ in peaks] == [10, 60]


def test_welch_short_input_falls_back_to_single_segment():
    """구간 길이보다 짧은 데이터도 한 구간으로 계산해 60 Hz 피크를 찾는다."""
    t = np.arange(1_000) / FS          # 1 s < 4 s 구간
    x = np.sin(2 * np.pi * 60 * t)
    w = analyzer.StreamingWelch(FS, nperseg=4_000)
    w.feed(x)
    (f1, _), *_ = analyzer.top_peaks(*w.result(), n=1)
    assert w.n_seg == 0
    assert f1 == pytest.approx(60.0, abs=1.0)


# ---------------------------------------------------------------- 글리치 탐지

SPIKES = [(2_000, +1500, 1), (5_000, -1500, 3), (8_000, +1500, 2)]  # (위치, 크기, 폭)


@pytest.fixture
def spiky(base_signal):
    t, x = base_signal
    x = x.copy()
    for p, a, w in SPIKES:
        x[p:p + w] += a
    return t, x


def test_detect_glitches_finds_exactly_three(spiky):
    """스파이크 3개 → 기존 일괄 함수가 정확히 3개, 각 스파이크 구간 안에서 찾는다."""
    _, x = spiky
    found = analyzer.detect_glitches(x)
    assert len(found) == 3
    for k, (p, _, w) in zip(found, SPIKES):
        assert p <= k < p + w


@pytest.mark.parametrize("chunk", [10_000, 1_500, 999, 64])
def test_streaming_detector_finds_exactly_three(spiky, chunk):
    """청크 단위 탐지기도 청크 크기와 상관없이 정확히 3개를 찾고, 일괄 함수와 결과가 같다."""
    t, x = spiky
    det = analyzer.StreamingGlitchDetector()
    found = feed_in_chunks(det, t, x, range(chunk, len(x), chunk))
    assert len(found) == 3
    assert found == analyzer.detect_glitches(x).tolist()
    # 함께 돌려주는 시각·값도 원본 배열과 일치
    for k, tg, v in det.found:
        assert tg == t[k] and v == x[k]


def test_no_glitch_in_clean_signal(base_signal):
    """스파이크가 없으면 아무것도 찾지 않아야 한다(오탐 없음)."""
    t, x = base_signal
    det = analyzer.StreamingGlitchDetector()
    assert feed_in_chunks(det, t, x, range(1_000, len(x), 1_000)) == []


# 스파이크(위치 5000, 폭 3 → 샘플 5000·5001·5002) 기준 상대 위치에 청크 경계를 둔다.
#  0: 스파이크 첫 샘플부터 새 청크          +1, +2: 스파이크 한가운데에서 잘림
#  +3: 스파이크 바로 다음에서 잘림          -1: 스파이크 직전 한 샘플만 앞 청크
#  +4~+60: 판정 보류(min_gap)·기준선 문맥(±50) 구간 안에서 잘림
BOUNDARY_OFFSETS = [-60, -51, -50, -5, -1, 0, 1, 2, 3, 4, 6, 8, 50, 51, 52, 53, 60]


@pytest.mark.parametrize("offset", BOUNDARY_OFFSETS)
def test_spike_across_chunk_boundary_found_once(base_signal, offset):
    """청크 경계에 걸친 스파이크도 빠지거나 두 번 세지 않고 정확히 1개로 찾는다."""
    t, x = base_signal
    x = x.copy()
    p, w = 5_000, 3
    x[p:p + w] += 1500

    det = analyzer.StreamingGlitchDetector()
    found = feed_in_chunks(det, t, x, [p + offset])

    assert len(found) == 1
    assert p <= found[0] < p + w
    assert found == analyzer.detect_glitches(x).tolist()


@pytest.mark.parametrize("cut", [4_999, 5_000, 5_001, 5_002, 5_003])
def test_spike_split_over_many_tiny_chunks(base_signal, cut):
    """스파이크가 여러 개의 아주 작은 청크(2~3샘플)에 걸쳐 흩어져도 1개로 찾는다."""
    t, x = base_signal
    x = x.copy()
    x[5_000:5_003] -= 1500
    det = analyzer.StreamingGlitchDetector()
    bounds = [2_000, cut - 2, cut, cut + 1, cut + 3]
    found = feed_in_chunks(det, t, x, sorted(set(bounds)))
    assert len(found) == 1 and 5_000 <= found[0] < 5_003


def test_feed_returns_only_newly_confirmed(spiky):
    """feed()는 이번 호출에서 새로 확정된 글리치만 돌려준다(중복 반환 없음)."""
    t, x = spiky
    det = analyzer.StreamingGlitchDetector()
    returned = []
    for a in range(0, len(x), 700):
        returned += det.feed(t[a:a + 700], x[a:a + 700])
    returned += det.finish()
    assert returned == det.found
    assert len({k for k, _, _ in returned}) == 3


# ---------------------------------------------------------------- 그래프용 축소

def test_decimate_minmax_keeps_extremes(spiky):
    """축소 후에도 전체 최솟값·최댓값(=스파이크)은 남아 있어야 한다."""
    _, x = spiky
    idx = analyzer.decimate_minmax(x, bucket=500)
    assert np.all(np.diff(idx) > 0)            # 정렬·중복 없음
    assert np.argmax(x) in idx and np.argmin(x) in idx
    assert len(idx) <= 2 * (len(x) // 500 + 1)
