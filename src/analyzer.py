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


class StreamingGlitchDetector:
    """detect_glitches() 와 같은 방식을 청크 단위로 수행한다.

    청크 경계 처리
      - 이전 청크의 꼬리(carry)를 다음 청크 앞에 붙여서 차분을 구하므로
        경계를 가로지르는 차분(x[k-1] → x[k])도 빠지지 않는다.
      - 아직 '닫히지 않은' 후보 묶음(마지막 히트가 버퍼 끝에서 min_gap 이내이거나,
        기준선 계산에 필요한 뒤쪽 ±CTX 샘플이 아직 안 들어온 경우)은 확정하지 않고
        다음 청크로 넘긴다(pending). 그래서 경계에 걸친 스파이크도 한 이벤트로 묶인다.
      - 이미 검사한 차분 위치(scanned)는 다시 세지 않으므로 중복 탐지가 없다.

    판정 기준(중앙값·MAD)은 청크마다 새로 계산한다(장시간 기록에서 기준선이
    천천히 변해도 따라감). 청크가 min_stats 보다 짧으면 직전 기준을 그대로 쓴다.
    """

    CTX = 50  # 기준선(중앙값)을 잡을 때 앞뒤로 보는 샘플 수

    def __init__(self, z_thresh=6.0, min_gap=5, min_stats=10_000):
        self.z_thresh = z_thresh
        self.min_gap = min_gap
        self.min_stats = min_stats
        self._x = np.empty(0)        # carry: 아직 필요한 과거 샘플
        self._t = np.empty(0)
        self._b0 = 0                 # carry 첫 샘플의 전역 인덱스
        self._scanned = 0            # 검사가 끝난 차분의 전역 인덱스(배타적 끝)
        self._pending = np.empty(0, dtype=np.int64)  # 확정 전 히트(전역 차분 인덱스)
        self._stats = None           # (median, scale)
        self.found = []              # [(전역 인덱스, 시각, 값), ...]

    def _robust_stats(self, d):
        if d.size < self.min_stats and self._stats is not None:
            return self._stats
        med = np.median(d)
        scale = MAD_TO_SIGMA * np.median(np.abs(d - med))
        if scale == 0:
            scale = np.mean(np.abs(d - med)) or 1.0
        self._stats = (med, scale)
        return self._stats

    def feed(self, t, x, final=False):
        """청크를 넣는다. 이번 호출에서 확정된 글리치 [(idx, t, x), ...] 를 돌려준다."""
        xb = np.concatenate([self._x, np.asarray(x, dtype=float)])
        tb = np.concatenate([self._t, np.asarray(t, dtype=float)])
        b0 = self._b0
        n_end = b0 + xb.size          # 버퍼 끝(배타적) 전역 인덱스

        if xb.size >= 2:
            d = np.diff(xb)
            new = d[self._scanned - b0:]  # 아직 검사하지 않은 차분만
            if new.size:
                med, scale = self._robust_stats(new)
                hits = np.flatnonzero(np.abs((new - med) / scale) > self.z_thresh) + self._scanned
                self._pending = np.concatenate([self._pending, hits])
                self._scanned = n_end - 1

        emitted = []
        keep = np.empty(0, dtype=np.int64)
        if self._pending.size:
            groups = np.split(self._pending, np.flatnonzero(np.diff(self._pending) > self.min_gap) + 1)
            for gi, g in enumerate(groups):
                closed = (self._scanned - g[-1] > self.min_gap) and (g[-1] + 1 + self.CTX < n_end)
                if not (closed or final):
                    keep = np.concatenate(groups[gi:])  # 뒤 묶음도 순서 유지를 위해 함께 보류
                    break
                lo, hi = g[0], g[-1] + 1
                ctx = xb[max(b0, lo - self.CTX) - b0: hi + self.CTX + 1 - b0]
                seg = xb[lo - b0: hi + 1 - b0]
                k = lo + int(np.argmax(np.abs(seg - np.median(ctx))))
                emitted.append((k, float(tb[k - b0]), float(xb[k - b0])))
        self._pending = keep
        self.found.extend(emitted)

        # 다음 청크에 필요한 꼬리만 남긴다: 보류 묶음의 앞쪽 문맥 + 경계 차분용 마지막 샘플
        first_needed = self._pending[0] if self._pending.size else self._scanned
        cut = max(b0, min(first_needed, n_end - 1) - self.CTX)
        self._x, self._t, self._b0 = xb[cut - b0:].copy(), tb[cut - b0:].copy(), cut
        return emitted

    def finish(self):
        """마지막 호출: 보류 중인 묶음을 모두 확정한다."""
        return self.feed(np.empty(0), np.empty(0), final=True)


class StreamingWelch:
    """Welch 방식 진폭 스펙트럼을 청크 단위로 누적 계산한다.

    - 길이 nperseg 구간을 noverlap 만큼 겹치며 잘라 각 구간에
      평균 제거(detrend) → 창 함수 → rFFT 를 적용하고 |X|² 를 평균한다.
    - 진폭 보정: 2·sqrt(mean|X|²) / sum(window)
      → 진폭 A 인 사인파가 (빈 중앙에 오면) A 로 나온다(기존 compute_fft와 같은 단위).
    - 청크 사이에 남은 샘플(leftover)은 다음 청크 앞에 붙이므로
      구간이 청크 경계를 가로질러도 결과는 전체를 한 번에 계산한 것과 같다.
    - 데이터가 nperseg 보다 짧으면 있는 만큼을 한 구간으로 계산한다.
    """

    def __init__(self, fs, nperseg, noverlap=None, window="hann"):
        self.fs = fs
        self.nperseg = int(nperseg)
        if self.nperseg < 2:
            raise ValueError("nperseg는 2 이상이어야 합니다.")
        self.noverlap = self.nperseg // 2 if noverlap is None else int(noverlap)
        self.step = self.nperseg - self.noverlap
        self.window = window
        self.w = get_window(window, self.nperseg)
        self._buf = np.empty(0)
        self._psum = np.zeros(self.nperseg // 2 + 1)
        self.n_seg = 0

    def feed(self, x):
        buf = np.concatenate([self._buf, np.asarray(x, dtype=float)])
        if buf.size >= self.nperseg:
            segs = np.lib.stride_tricks.sliding_window_view(buf, self.nperseg)[::self.step]
            # 메모리 상한을 위해 구간을 묶음으로 나눠 FFT
            for i in range(0, len(segs), 256):
                s = segs[i:i + 256]
                s = (s - s.mean(axis=1, keepdims=True)) * self.w
                self._psum += (np.abs(rfft(s, axis=1)) ** 2).sum(axis=0)
            self.n_seg += len(segs)
            buf = buf[len(segs) * self.step:]
        self._buf = buf.copy()

    def result(self):
        """(freqs, amp) 를 돌려준다."""
        if self.n_seg:
            psum, n, w, nper = self._psum, self.n_seg, self.w, self.nperseg
        else:  # 짧은 데이터: 남은 샘플 전체를 한 구간으로
            x = self._buf
            if x.size < 2:
                raise ValueError("FFT를 계산하려면 샘플이 2개 이상 필요합니다.")
            nper = x.size
            w = get_window(self.window, nper)
            psum, n = np.abs(rfft((x - x.mean()) * w)) ** 2, 1
        amp = 2.0 * np.sqrt(psum / n) / w.sum()
        amp[0] /= 2.0
        return rfftfreq(nper, d=1.0 / self.fs), amp

    @property
    def resolution(self):
        return self.fs / (self.nperseg if self.n_seg else max(self._buf.size, 1))


def decimate_minmax(x, bucket):
    """bucket 샘플마다 최솟값·최댓값 위치(청크 내 인덱스)를 돌려준다(그래프용 축소)."""
    if bucket <= 1 or x.size <= 2:
        return np.arange(x.size)
    n_full = x.size // bucket
    idx = []
    if n_full:
        v = x[:n_full * bucket].reshape(n_full, bucket)
        base = np.arange(n_full) * bucket
        idx += [base + v.argmin(axis=1), base + v.argmax(axis=1)]
    if x.size > n_full * bucket:
        r = x[n_full * bucket:]
        idx.append(np.array([n_full * bucket + r.argmin(), n_full * bucket + r.argmax()]))
    return np.unique(np.concatenate(idx))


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
