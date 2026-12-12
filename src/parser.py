"""데이터 읽기 모듈: ADC 덤프 CSV와 통신 에러 로그를 읽는다."""

import logging
import re
from collections import Counter
from typing import NamedTuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# 예: [0003.412] ERROR CRC_ERR src=UART1
LOG_PATTERN = re.compile(r"^\[(?P<t>\d+(?:\.\d+)?)\]\s+(?P<level>[A-Z]+)\s+(?P<code>\w+)(?:\s+src=(?P<src>\S+))?")


class ErrorEvent(NamedTuple):
    t: float      # 경과 시간 [s]
    code: str     # CRC_ERR, TIMEOUT, FRAME_DROP ...
    src: str      # 발생 위치 (UART1 등)


def load_adc(path, chunk_size=100_000):
    """ADC 덤프 CSV를 청크 단위로 읽는다.

    숫자로 바꿀 수 없는 행(문자열, 빈 값, NaN)은 버리고 그 개수를 센다.

    Returns:
        t (ndarray), x (ndarray), n_bad (int)
    """
    t_parts, x_parts = [], []
    n_bad = 0
    reader = pd.read_csv(path, chunksize=chunk_size, dtype=str,
                         keep_default_na=False, on_bad_lines="skip")
    for chunk in reader:
        missing = {"timestamp", "adc_value"} - set(chunk.columns)
        if missing:
            raise ValueError(f"CSV에 필요한 열이 없습니다: {sorted(missing)}")
        t = pd.to_numeric(chunk["timestamp"], errors="coerce")
        x = pd.to_numeric(chunk["adc_value"], errors="coerce")
        ok = t.notna() & x.notna()
        n_bad += int((~ok).sum())
        t_parts.append(t[ok].to_numpy(dtype=float))
        x_parts.append(x[ok].to_numpy(dtype=float))

    if not t_parts:
        return np.array([]), np.array([]), n_bad
    if n_bad:
        log.warning("숫자가 아닌 행 %d개를 건너뛰었습니다.", n_bad)
    return np.concatenate(t_parts), np.concatenate(x_parts), n_bad


def parse_error_log(path):
    """통신 로그에서 ERROR 줄만 뽑아 ErrorEvent 목록으로 돌려준다.

    Returns:
        events (list[ErrorEvent]), n_skipped (형식이 맞지 않은 줄 수)
    """
    events = []
    n_skipped = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = LOG_PATTERN.match(line)
            if m is None:
                n_skipped += 1
                continue
            if m["level"] != "ERROR":
                continue  # INFO 등은 분석 대상이 아님
            events.append(ErrorEvent(float(m["t"]), m["code"], m["src"] or "-"))
    if n_skipped:
        log.warning("형식이 맞지 않는 로그 %d줄을 건너뛰었습니다.", n_skipped)
    return events, n_skipped


def count_errors(events, duration, bin_sec=1.0):
    """에러를 코드별로 세고, bin_sec 간격의 시간 구간별 개수도 구한다.

    Returns:
        by_code (Counter), bin_edges (ndarray), per_bin (ndarray)
    """
    by_code = Counter(e.code for e in events)
    n_bins = max(1, int(np.ceil(duration / bin_sec)))
    bin_edges = np.arange(n_bins + 1) * bin_sec
    per_bin, _ = np.histogram([e.t for e in events], bins=bin_edges)
    return by_code, bin_edges, per_bin
