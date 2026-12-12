"""parser 모듈 테스트: 깨진 행이 섞인 CSV를 청크 단위로 읽을 때의 처리."""

from pathlib import Path

import numpy as np
import pytest

from src import parser

BAD_VALUES = ["ERR", "", "nan", "0x7FF", "--"]


def write_csv(path, n_rows, bad_rows):
    """n_rows 행짜리 CSV를 쓰고, bad_rows 위치의 adc 값을 깨진 값으로 바꾼다."""
    lines = ["timestamp,adc_value"]
    for i in range(n_rows):
        v = BAD_VALUES[bad_rows.index(i) % len(BAD_VALUES)] if i in bad_rows else str(2000 + i % 100)
        lines.append(f"{i / 1000:.4f},{v}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("chunk", [1_000_000, 100, 7, 1])
def test_iter_adc_counts_bad_rows(tmp_path, chunk):
    """깨진 행 5개(문자열·빈 값·nan·16진수·기호)가 청크 크기와 상관없이 정확히 5로 세어진다."""
    bad = [3, 250, 251, 499, 777]
    f = tmp_path / "dump.csv"
    write_csv(f, 1_000, bad)

    ts, xs, n_bad = [], [], 0
    for t, x, nb in parser.iter_adc(f, chunk_size=chunk):
        ts.append(t)
        xs.append(x)
        n_bad += nb
    t, x = np.concatenate(ts), np.concatenate(xs)

    assert n_bad == len(bad)
    assert x.size == 1_000 - len(bad)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(t))
    # 남은 행은 원래 값 그대로, 깨진 행의 타임스탬프는 빠져 있어야 한다
    good = [i for i in range(1_000) if i not in bad]
    np.testing.assert_allclose(t, np.array(good) / 1000)
    np.testing.assert_array_equal(x, [2000 + i % 100 for i in good])


def test_load_adc_matches_iter(tmp_path):
    """load_adc(통째로 읽기)도 같은 개수를 센다."""
    f = tmp_path / "dump.csv"
    write_csv(f, 300, [0, 150, 299])          # 첫 행·마지막 행이 깨진 경우 포함
    t, x, n_bad = parser.load_adc(f, chunk_size=64)
    assert n_bad == 3
    assert x.size == 297


def test_bad_timestamp_is_also_skipped(tmp_path):
    """adc 값은 정상이어도 타임스탬프가 깨진 행은 건너뛰고 센다."""
    f = tmp_path / "dump.csv"
    f.write_text("timestamp,adc_value\n0.000,10\nBAD,20\n0.002,30\n,40\n", encoding="utf-8")
    t, x, n_bad = parser.load_adc(f)
    assert n_bad == 2
    np.testing.assert_array_equal(x, [10, 30])


def test_missing_column_raises(tmp_path):
    """필요한 열이 없으면 ValueError."""
    f = tmp_path / "dump.csv"
    f.write_text("time,value\n0.0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="adc_value"):
        parser.load_adc(f)


def test_sample_data_bad_rows():
    """저장소의 sample_data(깨진 행 3개 포함)를 읽으면 3개를 건너뛴다."""
    t, x, n_bad = parser.load_adc(Path(__file__).resolve().parents[1] / "sample_data" / "sensor_dump.csv")
    assert n_bad == 3
    assert x.size == 9_997
