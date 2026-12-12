"""CLI 진입점: 데이터 읽기 → 글리치 탐지 → FFT → 에러 연관 분석 → 그래프·리포트 저장.

실행 예 (저장소 최상위 폴더에서)
  python -m src.main --adc sample_data/sensor_dump.csv --log sample_data/comm_error.log
"""

import argparse
import logging
import sys
from pathlib import Path

from src import analyzer, parser, reporter

log = logging.getLogger("sensor-fft")


def build_args(argv=None):
    ap = argparse.ArgumentParser(description="센서 덤프·통신 에러 로그 분석 및 FFT 리포트 생성기")
    ap.add_argument("--adc", required=True, help="ADC 덤프 CSV 경로 (timestamp,adc_value)")
    ap.add_argument("--log", default=None, help="통신 에러 로그 경로 (선택)")
    ap.add_argument("--fs", type=float, default=None,
                    help="샘플링 레이트 [Hz]. 생략하면 타임스탬프로 추정")
    ap.add_argument("--thresh", type=float, default=6.0, help="글리치 탐지 z-점수 기준 (기본 6.0)")
    ap.add_argument("--window", type=float, default=0.1, help="글리치-에러 연관 시간창 ±[s] (기본 0.1)")
    ap.add_argument("--top", type=int, default=3, help="보고할 FFT 피크 개수 (기본 3)")
    ap.add_argument("--out", default="output", help="결과 저장 폴더 (기본 output)")
    return ap.parse_args(argv)


def run(args):
    adc_path = Path(args.adc)
    if not adc_path.is_file():
        log.error("ADC 파일을 찾을 수 없습니다: %s", adc_path)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) 데이터 읽기
    try:
        t, x, n_bad = parser.load_adc(adc_path)
    except Exception as e:  # 빈 파일, 열 이름 오류 등
        log.error("ADC 파일을 읽지 못했습니다: %s", e)
        return 1
    if x.size < 16:
        log.error("유효한 샘플이 너무 적습니다 (%d개).", x.size)
        return 1
    log.info("ADC 샘플 %d개 읽음 (깨진 행 %d개 제외)", x.size, n_bad)

    fs_est = analyzer.estimate_fs(t)
    if args.fs:
        fs, fs_source = args.fs, "지정값"
        if abs(fs_est - fs) / fs > 0.01:
            log.warning("지정한 fs=%.1f Hz와 타임스탬프 추정값 %.1f Hz가 다릅니다.", fs, fs_est)
    else:
        fs, fs_source = fs_est, "타임스탬프 추정"
    duration = x.size / fs

    events, log_skipped, error_by_code = [], 0, None
    bin_edges = per_bin = None
    if args.log:
        if Path(args.log).is_file():
            events, log_skipped = parser.parse_error_log(args.log)
            error_by_code, bin_edges, per_bin = parser.count_errors(events, t[-1], bin_sec=0.5)
            log.info("통신 에러 %d건 읽음", len(events))
        else:
            log.warning("로그 파일이 없어 통신 에러 분석을 건너뜁니다: %s", args.log)

    # 2) 글리치 탐지
    g_idx = analyzer.detect_glitches(x, z_thresh=args.thresh)
    g_times = t[g_idx]
    log.info("글리치 %d개 탐지", g_idx.size)

    # 3) FFT
    freqs, amp = analyzer.compute_fft(x, fs)
    peaks = analyzer.top_peaks(freqs, amp, n=args.top)
    log.info("FFT 상위 피크: %s", ", ".join(f"{f:.1f}Hz" for f, _ in peaks))

    # 4) 글리치-에러 연관
    rows = analyzer.match_glitch_errors(g_times, events, window_sec=args.window)
    for r, i in zip(rows, g_idx):
        r["value"] = x[i]
    # 한 에러가 두 글리치 창에 모두 걸려도 한 번만 센다
    n_near = sum(1 for e in events if any(abs(e.t - tg) <= args.window for tg in g_times))
    # 비교 기준: 글리치 주변 시간창이 전체 측정 시간에서 차지하는 비율
    covered = 0.0
    last_end = t[0]
    for tg in sorted(g_times):
        lo, hi = max(tg - args.window, last_end), min(tg + args.window, t[-1])
        covered += max(0.0, hi - lo)
        last_end = max(last_end, hi)
    time_ratio = covered / (t[-1] - t[0])

    # 5) 출력
    figures = ["waveform_glitch.png", "fft_spectrum.png"]
    reporter.plot_waveform(t, x, g_idx, out / figures[0])
    reporter.plot_spectrum(freqs, amp, peaks, out / figures[1])
    if per_bin is not None:
        figures.append("error_timeline.png")
        reporter.plot_error_timeline(bin_edges, per_bin, g_times, out / figures[2])

    reporter.write_summary(out / "summary_report.md", {
        "adc_path": str(adc_path), "log_path": args.log if error_by_code is not None else None,
        "n_samples": x.size, "n_bad": n_bad, "fs": fs, "fs_source": fs_source, "duration": duration,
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
