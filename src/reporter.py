"""출력 모듈: 파형·스펙트럼·에러 그래프(PNG)와 요약 리포트(Markdown)를 만든다."""

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

import numpy as np  # noqa: E402

# 한글 글꼴이 있으면 한글 라벨, 없으면 영어 라벨을 쓴다.
_KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]
_installed = {f.name for f in font_manager.fontManager.ttflist}
_font = next((f for f in _KOREAN_FONTS if f in _installed), None)
if _font:
    plt.rcParams["font.family"] = _font
plt.rcParams["axes.unicode_minus"] = False


def _L(ko, en):
    return ko if _font else en


def plot_waveform(t, x, glitch_idx, out_path, zoom_sec=0.1):
    """위: 전체 파형 + 글리치 표시 / 아래: 첫 글리치 주변 확대."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    ax = axes[0]
    ax.plot(t, x, lw=0.6, color="#3b6ea5", label=_L("ADC 원시값", "ADC raw"))
    if len(glitch_idx):
        ax.scatter(t[glitch_idx], x[glitch_idx], s=50, color="#d62728", zorder=3,
                   label=_L(f"글리치 {len(glitch_idx)}개", f"{len(glitch_idx)} glitches"))
    ax.set_title(_L("시간 영역 파형과 글리치 탐지 결과", "Time-domain waveform with detected glitches"))
    ax.set_xlabel(_L("시간 [s]", "Time [s]"))
    ax.set_ylabel("ADC [LSB]")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    if len(glitch_idx):
        tc = t[glitch_idx[0]]
        m = (t >= tc - zoom_sec) & (t <= tc + zoom_sec)
        ax.plot(t[m], x[m], marker=".", ms=3, lw=0.8, color="#3b6ea5")
        ax.scatter([tc], [x[glitch_idx[0]]], s=80, color="#d62728", zorder=3)
        ax.set_title(_L(f"첫 번째 글리치 확대 (t = {tc:.3f} s)", f"Zoom on first glitch (t = {tc:.3f} s)"))
    else:
        m = t <= t[0] + 2 * zoom_sec
        ax.plot(t[m], x[m], lw=0.8, color="#3b6ea5")
        ax.set_title(_L("앞부분 확대 (글리치 없음)", "Zoom on start (no glitch)"))
    ax.set_xlabel(_L("시간 [s]", "Time [s]"))
    ax.set_ylabel("ADC [LSB]")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_spectrum(freqs, amp, peaks, out_path):
    """dB 스케일 진폭 스펙트럼 + 상위 피크 표시."""
    db = 20 * np.log10(np.maximum(amp, 1e-6))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(freqs, db, lw=0.7, color="#3b6ea5")
    for f, a in peaks:
        y = 20 * np.log10(max(a, 1e-6))
        ax.scatter([f], [y], color="#d62728", zorder=3)
        ax.annotate(f"{f:.1f} Hz\n{a:.1f} LSB", (f, y), textcoords="offset points",
                    xytext=(8, 4), fontsize=9, color="#d62728")
    ax.set_title(_L("FFT 단측 진폭 스펙트럼", "Single-sided amplitude spectrum (FFT)"))
    ax.set_xlabel(_L("주파수 [Hz]", "Frequency [Hz]"))
    ax.set_ylabel(_L("진폭 [dB re 1 LSB]", "Amplitude [dB re 1 LSB]"))
    ax.set_xlim(0, freqs[-1])
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_error_timeline(bin_edges, per_bin, glitch_times, out_path):
    """시간 구간별 통신 에러 수 막대그래프 + 글리치 시각 세로선."""
    fig, ax = plt.subplots(figsize=(12, 4))
    width = bin_edges[1] - bin_edges[0]
    ax.bar(bin_edges[:-1], per_bin, width=width * 0.9, align="edge", color="#8c8c8c",
           label=_L("통신 에러 수", "Comm errors"))
    for i, tg in enumerate(glitch_times):
        ax.axvline(tg, color="#d62728", ls="--", lw=1, label=_L("글리치 시각", "Glitch") if i == 0 else None)
    ax.set_title(_L("시간대별 통신 에러와 글리치 발생 시각", "Comm errors per time bin vs. glitch times"))
    ax.set_xlabel(_L("시간 [s]", "Time [s]"))
    ax.set_ylabel(_L(f"에러 수 / {width:g} s", f"Errors / {width:g} s"))
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def write_summary(path, s):
    """분석 결과 딕셔너리를 Markdown 요약 리포트로 저장한다."""
    lines = [
        "# 센서 덤프·통신 로그 분석 리포트",
        "",
        f"- 생성 시각: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- ADC 파일: `{s['adc_path']}`",
        f"- 로그 파일: `{s['log_path'] or '(없음)'}`",
        "",
        "## 1. 입력 데이터",
        "",
        "| 항목 | 값 |",
        "|---|---|",
        f"| 유효 샘플 수 | {s['n_samples']:,} |",
        f"| 건너뛴 깨진 행 | {s['n_bad']} |",
        f"| 샘플링 레이트 | {s['fs']:.1f} Hz ({s['fs_source']}) |",
        f"| 측정 길이 | {s['duration']:.3f} s |",
        f"| 주파수 해상도 | {s.get('freq_res', s['fs'] / max(s['n_samples'], 1)):.3f} Hz |",
        "",
        "## 2. 글리치 탐지",
        "",
        f"- 탐지 기준: 1차 차분의 로버스트 z-점수 > {s['thresh']}",
        f"- 탐지된 글리치: **{len(s['glitch_times'])}개**",
        "",
    ]
    if s["glitch_rows"]:
        lines += ["| # | 시각 [s] | ADC 값 | 주변 ±%.0f ms 통신 에러 | 에러 코드 |" % (s["window_sec"] * 1000),
                  "|---|---|---|---|---|"]
        for i, r in enumerate(s["glitch_rows"], 1):
            lines.append(f"| {i} | {r['time_s']:.3f} | {r['value']:.0f} | {r['n_errors']} | "
                         f"{', '.join(r['codes']) or '-'} |")
        lines.append("")

    lines += ["## 3. 주파수 분석 (FFT 상위 피크)", ""]
    if s.get("n_seg"):
        lines += [f"- Welch 방식: {s['seg_sec']:g} s 구간 {s['n_seg']:,}개(50% 겹침, Hann 창)의 평균", ""]
    lines += ["| 순위 | 주파수 [Hz] | 진폭 [LSB] |", "|---|---|---|"]
    for i, (f, a) in enumerate(s["peaks"], 1):
        lines.append(f"| {i} | {f:.2f} | {a:.1f} |")
    lines.append("")

    lines += ["## 4. 통신 에러 통계", ""]
    if s["error_by_code"] is None:
        lines.append("- 로그 파일이 없어 분석하지 않았습니다.")
    else:
        total = sum(s["error_by_code"].values())
        lines += [f"- 전체 ERROR: **{total}건** (형식 오류로 건너뛴 줄 {s['log_skipped']}줄)", "",
                  "| 에러 코드 | 건수 |", "|---|---|"]
        for code, c in s["error_by_code"].most_common():
            lines.append(f"| {code} | {c} |")
        lines += ["", f"- 글리치 주변 ±{s['window_sec'] * 1000:.0f} ms에 몰린 에러: "
                      f"**{s['n_near']}건 / {total}건 ({s['near_ratio']:.0%})**",
                  f"- 비교 기준: 이 시간창들은 전체 측정 시간의 {s['time_ratio']:.2%}에 불과함 "
                  f"→ 에러가 고르게 발생했다면 약 {s['time_ratio']:.2%}만 걸렸어야 함"]
    lines.append("")

    lines += ["## 5. 출력 그래프", ""]
    for name in s["figures"]:
        lines.append(f"![{name}]({name})")
    lines.append("")

    Path(path).write_text("\n".join(lines), encoding="utf-8")
