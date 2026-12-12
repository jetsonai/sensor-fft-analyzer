"""테스트용 샘플 데이터 생성기.

만드는 파일 (기본 위치: sample_data/)
  - sensor_dump.csv   : 12비트 ADC 원시값 덤프 (timestamp,adc_value)
  - comm_error.log    : 같은 시간축의 통신 에러 로그
  - ground_truth.json : 일부러 넣은 글리치의 정답 위치 (검증용)

신호 구성
  중심 2048 + 10Hz 사인파(진폭 300) + 60Hz 전원 노이즈(진폭 60)
  + 180Hz 3고조파(진폭 15) + 가우시안 노이즈(표준편차 8)
  → 임의 위치에 ±1500 크기의 스파이크(글리치)를 삽입
  → 0~4095 범위로 자름(12비트 ADC 포화 모사)

사용 예
  python scripts/generate_sample.py
  python scripts/generate_sample.py --duration 600 --n-glitch 20   # 대용량 테스트
"""

import argparse
import json
from pathlib import Path

import numpy as np

ADC_MAX = 4095
ADC_MID = 2048
ERROR_CODES = ["CRC_ERR", "TIMEOUT", "FRAME_DROP"]


def make_signal(fs, duration, rng):
    n = int(fs * duration)
    t = np.arange(n) / fs
    x = (
        ADC_MID
        + 300 * np.sin(2 * np.pi * 10 * t)
        + 60 * np.sin(2 * np.pi * 60 * t + 0.3)
        + 15 * np.sin(2 * np.pi * 180 * t + 1.1)
        + rng.normal(0, 8, n)
    )
    return t, x


def insert_glitches(x, n_glitch, fs, rng):
    """글리치를 서로 0.5초 이상 떨어진 위치에 넣고 정답 목록을 돌려준다."""
    n = len(x)
    margin = int(0.2 * fs)
    min_sep = int(0.5 * fs)
    positions = []
    tries = 0
    while len(positions) < n_glitch and tries < 10_000:
        tries += 1
        p = int(rng.integers(margin, n - margin))
        if all(abs(p - q) >= min_sep for q in positions):
            positions.append(p)
    positions.sort()

    truth = []
    for p in positions:
        width = int(rng.integers(1, 4))  # 1~3 샘플 폭
        amp = float(rng.choice([-1, 1]) * rng.uniform(1300, 1700))
        x[p:p + width] += amp
        truth.append({"index": p, "time_s": round(p / fs, 4), "width": width, "amplitude": round(amp, 1)})
    return truth


def write_csv(path, t, adc, n_bad_rows, rng, block=1_000_000):
    """CSV를 쓰고, 예외 처리 확인용으로 깨진 행을 몇 개 섞는다.

    대용량 파일도 메모리를 넘지 않도록 block 행씩 나눠 쓴다(같은 시드면 결과 파일은 동일).
    """
    bad_samples = ["ERR", "", "nan", "0x7FF", "--"]
    bad = {}
    for k in range(n_bad_rows):
        pos = int(rng.integers(1, len(t) - 1))
        bad[pos] = bad_samples[k % len(bad_samples)]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("timestamp,adc_value\n")
        for a in range(0, len(t), block):
            lines = [f"{ti:.4f},{int(v)}" for ti, v in zip(t[a:a + block], adc[a:a + block])]
            for pos in (p for p in bad if a <= p < a + block):
                lines[pos - a] = f"{t[pos]:.4f},{bad[pos]}"
            f.write("\n".join(lines) + "\n")


def write_log(path, duration, truth, rng):
    """배경 에러 + 글리치 주변 집중 에러 + INFO 줄을 섞은 로그를 만든다."""
    entries = []

    # 1초마다 정상 상태 메시지 (분석 시 걸러져야 하는 줄)
    for s in range(int(duration) + 1):
        entries.append((float(s), "INFO", "HEARTBEAT", "MCU"))

    # 평상시에도 드물게 발생하는 에러 (초당 약 1건)
    n_bg = rng.poisson(1.0 * duration)
    for _ in range(n_bg):
        entries.append((float(rng.uniform(0, duration)), "ERROR",
                        str(rng.choice(ERROR_CODES)), str(rng.choice(["UART1", "UART2"]))))

    # 글리치 시점 ±50ms 안에 CRC_ERR·TIMEOUT 집중
    for g in truth:
        for _ in range(int(rng.integers(3, 7))):
            tt = g["time_s"] + float(rng.uniform(-0.05, 0.05))
            entries.append((max(tt, 0.0), "ERROR", str(rng.choice(["CRC_ERR", "TIMEOUT"])), "UART1"))

    entries.sort(key=lambda e: e[0])
    text = "\n".join(f"[{tt:08.3f}] {lvl:<5} {code} src={src}" for tt, lvl, code, src in entries)
    path.write_text(text + "\n", encoding="utf-8")
    return sum(1 for e in entries if e[1] == "ERROR")


def main():
    ap = argparse.ArgumentParser(description="센서 덤프·통신 로그 샘플 생성기")
    ap.add_argument("--fs", type=float, default=1000.0, help="샘플링 레이트 [Hz] (기본 1000)")
    ap.add_argument("--duration", type=float, default=10.0, help="길이 [초] (기본 10)")
    ap.add_argument("--n-glitch", type=int, default=5, help="삽입할 글리치 개수 (기본 5)")
    ap.add_argument("--bad-rows", type=int, default=3, help="섞을 깨진 행 개수 (기본 3)")
    ap.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    ap.add_argument("--out", default="sample_data", help="저장 폴더 (기본 sample_data)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t, x = make_signal(args.fs, args.duration, rng)
    truth = insert_glitches(x, args.n_glitch, args.fs, rng)
    adc = np.clip(np.round(x), 0, ADC_MAX).astype(int)

    write_csv(out / "sensor_dump.csv", t, adc, args.bad_rows, rng)
    n_err = write_log(out / "comm_error.log", args.duration, truth, rng)
    (out / "ground_truth.json").write_text(
        json.dumps({"fs": args.fs, "duration_s": args.duration, "glitches": truth}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[생성 완료] {out / 'sensor_dump.csv'}  ({len(adc):,}행, 깨진 행 {args.bad_rows}개 포함)")
    print(f"[생성 완료] {out / 'comm_error.log'}  (ERROR {n_err}건)")
    print("[정답 글리치 위치]")
    for g in truth:
        print(f"  index={g['index']:>7}  t={g['time_s']:>8.3f}s  폭={g['width']}  크기={g['amplitude']:+.0f}")


if __name__ == "__main__":
    main()
