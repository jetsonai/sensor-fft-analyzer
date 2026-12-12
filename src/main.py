"""CLI 진입점: 데이터 읽기 → 글리치 탐지 → FFT → 에러 연관 분석 → 그래프·리포트 저장.

GB 단위 CSV도 메모리를 넘지 않도록 파일을 청크 단위로 한 번만 훑으며(single pass)
  - 글리치 탐지: StreamingGlitchDetector (청크 경계에 걸친 글리치도 이어서 처리)
  - 스펙트럼:   StreamingWelch (구간 평균, 전체 FFT를 한 번에 하지 않음)
  - 그래프:     구간별 최솟값·최댓값만 남긴 축소 파형 + 첫 글리치 주변 원본 샘플
을 동시에 계산한다. 메모리 사용량은 파일 크기와 무관하게 청크 크기에 비례한다.

실행 예 (저장소 최상위 폴더에서)
  python -m src.main --adc sample_data/sensor_dump.csv --log sample_data/comm_error.log
"""

import argparse
import logging
import sys
from collections import deque
from pathlib import Path

import numpy as np

from src import analyzer, parser, reporter

log = logging.getLogger("sensor-fft")

PLOT_BUCKETS = 20_000  # 전체 파형 그래프에 남길 구간 수(구간마다 최솟값·최댓값 2점)
ZOOM_SEC = 0.1         # reporter.plot_waveform 의 확대 구간 ±[s]


def build_args(argv=None):
    ap = argparse.ArgumentParser(description="센서 덤프·통신 에러 로그 분석 및 FFT 리포트 생성기")
    ap.add_argument("--adc", required=True, help="ADC 덤프 CSV 경로 (timestamp,adc_value)")
    ap.add_argument("--log", default=None, help="통신 에러 로그 경로 (선택)")
    ap.add_argument("--fs", type=float, default=None,
                    help="샘플링 레이트 [Hz]. 생략하면 타임스탬프로 추정")
    ap.add_argument("--thresh", type=float, default=6.0, help="글리치 탐지 z-점수 기준 (기본 6.0)")
    ap.add_argument("--window", type=float, default=0.1, help="글리치-에러 연관 시간창 ±[s] (기본 0.1)")
    ap.add_argument("--top", type=int, default=3, help="보고할 FFT 피크 개수 (기본 3)")
    ap.add_argument("--seg-sec", type=float, default=4.0,
                    help="Welch 구간 길이 [s] (기본 4.0 → 주파수 해상도 0.25 Hz)")
    ap.add_argument("--chunk", type=int, default=1_000_000,
                    help="한 번에 읽을 CSV 행 수 (기본 1,000,000)")
    ap.add_argument("--out", default="output", help="결과 저장 폴더 (기본 output)")
    return ap.parse_args(argv)


def _estimate_rows(path, probe_bytes=1 << 16):
    """파일 앞부분의 평균 줄 길이로 전체 행 수를 어림한다(그래프 축소 비율 결정용)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(probe_bytes)
    n_lines = max(head.count(b"\n"), 1)
    return int(size / (len(head) / n_lines))


def _timeline_bin(duration, max_bins=2_000):
    """에러 타임라인 막대 폭: 기본 0.5 s, 긴 기록은 막대가 max_bins개를 넘지 않게 1·2·5 단위로 키운다."""
    for b in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if duration / b <= max_bins:
            return b
    return duration / max_bins


def _chunks(adc_path, chunk_size):
    """빈 청크는 건너뛰고, 첫 청크는 fs 추정이 가능하도록 샘플 2개 이상이 되게 모아서 준다."""
    pend_t, pend_x, pend_bad = [], [], 0
    started = False
    for t, x, nb in parser.iter_adc(adc_path, chunk_size):
        if started:
            yield t, x, nb
            continue
        pend_t.append(t)
        pend_x.append(x)
        pend_bad += nb
        if sum(a.size for a in pend_x) >= 2:
            started = True
            yield np.concatenate(pend_t), np.concatenate(pend_x), pend_bad
    if not started:
        yield (np.concatenate(pend_t) if pend_t else np.empty(0),
               np.concatenate(pend_x) if pend_x else np.empty(0), pend_bad)


def run(args):
    adc_path = Path(args.adc)
    if not adc_path.is_file():
        log.error("ADC 파일을 찾을 수 없습니다: %s", adc_path)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bucket = max(1, _estimate_rows(adc_path) // PLOT_BUCKETS)
    detector = analyzer.StreamingGlitchDetector(z_thresh=args.thresh)
    welch = None
    fs = fs_source = None
    n = n_bad = 0
    t_first = t_last = None
    plot_parts = []            # [(전역 인덱스, t, x)] 축소 파형·확대 구간
    recent = deque(maxlen=3)   # 첫 글리치 확대용으로 최근 청크 원본 보관
    zoom_tc = None             # 첫 글리치 시각(정해지면 확대 구간 수집)
    zoom_done = False

    # 1~3) 한 번 훑으면서 글리치 탐지 + Welch 스펙트럼 + 그래프용 축소
    try:
        for t, x, nb in _chunks(adc_path, args.chunk):
            n_bad += nb
            if x.size == 0:
                continue
            if fs is None:
                if x.size < 2:
                    break
                fs_est = analyzer.estimate_fs(t)
                if args.fs:
                    fs, fs_source = args.fs, "지정값"
                    if abs(fs_est - fs) / fs > 0.01:
                        log.warning("지정한 fs=%.1f Hz와 타임스탬프 추정값 %.1f Hz가 다릅니다.", fs, fs_est)
                else:
                    fs, fs_source = fs_est, "타임스탬프 추정"
                welch = analyzer.StreamingWelch(fs, nperseg=max(2, round(fs * args.seg_sec)))
                t_first = t[0]
                # 글리치가 없을 때 쓰는 앞부분 확대 구간
                head = np.flatnonzero(t <= t_first + 2 * ZOOM_SEC)
                plot_parts.append((head, t[head], x[head]))

            gidx = np.arange(n, n + x.size)
            emitted = detector.feed(t, x)
            welch.feed(x)
            sel = analyzer.decimate_minmax(x, bucket)
            plot_parts.append((gidx[sel], t[sel], x[sel]))

            # 첫 글리치 주변 ±ZOOM_SEC 원본 샘플 수집 (청크 경계를 넘어가도 이어서 수집)
            if not zoom_done:
                recent.append((gidx, t, x))
                if zoom_tc is None and emitted:
                    zoom_tc = emitted[0][1]
                    src = list(recent)
                else:
                    src = [recent[-1]]
                if zoom_tc is not None:
                    for gi, tt, xx in src:
                        m = np.abs(tt - zoom_tc) <= ZOOM_SEC
                        if m.any():
                            plot_parts.append((gi[m], tt[m], xx[m]))
                    if t[-1] > zoom_tc + ZOOM_SEC:
                        zoom_done = True
                        recent.clear()

            n += x.size
            t_last = t[-1]
            log.debug("%d 샘플 처리", n)
    except Exception as e:  # 빈 파일, 열 이름 오류 등
        log.error("ADC 파일을 읽지 못했습니다: %s", e)
        return 1

    if n < 16:
        log.error("유효한 샘플이 너무 적습니다 (%d개).", n)
        return 1
    if n_bad:
        log.warning("숫자가 아닌 행 %d개를 건너뛰었습니다.", n_bad)
    log.info("ADC 샘플 %d개 읽음 (깨진 행 %d개 제외)", n, n_bad)

    last = detector.finish()
    if zoom_tc is None and last:  # 첫 글리치가 파일 맨 끝에서야 확정된 경우
        zoom_tc = last[0][1]
        for gi, tt, xx in recent:
            m = np.abs(tt - zoom_tc) <= ZOOM_SEC
            plot_parts.append((gi[m], tt[m], xx[m]))
    recent.clear()

    found = detector.found
    g_idx = np.array([k for k, _, _ in found], dtype=np.int64)
    g_times = np.array([tg for _, tg, _ in found])
    g_vals = np.array([v for _, _, v in found])
    log.info("글리치 %d개 탐지", g_idx.size)

    freqs, amp = welch.result()
    peaks = analyzer.top_peaks(freqs, amp, n=args.top)
    log.info("Welch 스펙트럼: 구간 %d개 평균, 해상도 %.3f Hz, 상위 피크 %s", welch.n_seg, welch.resolution,
             ", ".join(f"{f:.1f}Hz" for f, _ in peaks))
    duration = n / fs

    # 통신 로그 (ADC보다 훨씬 작으므로 통째로 읽음)
    events, log_skipped, error_by_code = [], 0, None
    bin_edges = per_bin = None
    if args.log:
        if Path(args.log).is_file():
            events, log_skipped = parser.parse_error_log(args.log)
            error_by_code, bin_edges, per_bin = parser.count_errors(events, t_last,
                                                                    bin_sec=_timeline_bin(t_last))
            log.info("통신 에러 %d건 읽음", len(events))
        else:
            log.warning("로그 파일이 없어 통신 에러 분석을 건너뜁니다: %s", args.log)

    # 4) 글리치-에러 연관
    rows = analyzer.match_glitch_errors(g_times, events, window_sec=args.window)
    for r, v in zip(rows, g_vals):
        r["value"] = v
    # 한 에러가 두 글리치 창에 모두 걸려도 한 번만 센다 (가장 가까운 글리치까지 거리로 판정)
    n_near = 0
    if events and g_times.size:
        gs = np.sort(g_times)
        et = np.array([e.t for e in events])
        pos = np.searchsorted(gs, et)
        d_left = np.abs(et - gs[np.clip(pos - 1, 0, gs.size - 1)])
        d_right = np.abs(gs[np.clip(pos, 0, gs.size - 1)] - et)
        n_near = int(np.count_nonzero(np.minimum(d_left, d_right) <= args.window))
    # 비교 기준: 글리치 주변 시간창이 전체 측정 시간에서 차지하는 비율
    covered = 0.0
    last_end = t_first
    for tg in sorted(g_times):
        lo, hi = max(tg - args.window, last_end), min(tg + args.window, t_last)
        covered += max(0.0, hi - lo)
        last_end = max(last_end, hi)
    time_ratio = covered / (t_last - t_first)

    # 5) 출력 — 축소 파형 + 확대 구간 + 글리치 점을 전역 인덱스로 합쳐 원래 순서대로 정렬
    plot_parts.append((g_idx, g_times, g_vals))
    p_idx = np.concatenate([p[0] for p in plot_parts])
    p_t = np.concatenate([p[1] for p in plot_parts])
    p_x = np.concatenate([p[2] for p in plot_parts])
    p_idx, first = np.unique(p_idx, return_index=True)
    p_t, p_x = p_t[first], p_x[first]
    g_plot = np.searchsorted(p_idx, g_idx)

    figures = ["waveform_glitch.png", "fft_spectrum.png"]
    reporter.plot_waveform(p_t, p_x, g_plot, out / figures[0], zoom_sec=ZOOM_SEC)
    reporter.plot_spectrum(freqs, amp, peaks, out / figures[1])
    if per_bin is not None:
        figures.append("error_timeline.png")
        reporter.plot_error_timeline(bin_edges, per_bin, g_times, out / figures[2])

    reporter.write_summary(out / "summary_report.md", {
        "adc_path": str(adc_path), "log_path": args.log if error_by_code is not None else None,
        "n_samples": n, "n_bad": n_bad, "fs": fs, "fs_source": fs_source, "duration": duration,
        "freq_res": welch.resolution, "n_seg": welch.n_seg, "seg_sec": welch.nperseg / fs,
        "thresh": args.thresh, "glitch_times": g_times, "glitch_rows": rows, "window_sec": args.window,
        "peaks": peaks, "error_by_code": error_by_code, "log_skipped": log_skipped,
        "n_near": n_near, "near_ratio": n_near / len(events) if events else 0.0, "time_ratio": time_ratio,
        "figures": figures,
    })
    log.info("결과 저장 완료: %s", out.resolve())
    return 0


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    sys.exit(run(build_args(argv)))


if __name__ == "__main__":
    main()
