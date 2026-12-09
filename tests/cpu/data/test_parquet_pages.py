"""Parallel Parquet page decoding exactness and fallback tests."""

import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.sources.parquet_pages import read_simple_string_parquet


def _write_string_table(path, rows: int, compression: str) -> pa.Table:
    texts = []
    for index in range(rows):
        if index % 17 == 0:
            texts.append(None)
        else:
            texts.append(f"row {index} " + "abcdefgh " * 450 + f" end {index}")
    table = pa.table(
        {
            "id": pa.array([str(index) for index in range(rows)], type=pa.string()),
            "text": pa.array(texts, type=pa.string()),
        }
    )
    pq.write_table(table, path, compression=compression, use_dictionary=True, row_group_size=rows)
    return table


def test_parallel_parquet_pages_match_pyarrow_with_nulls(tmp_path):
    path = tmp_path / "strings.parquet"
    expected = _write_string_table(path, rows=4000, compression="snappy")

    decoded = read_simple_string_parquet(str(path), workers=4)

    assert decoded is not None
    assert decoded.equals(pq.read_table(path))
    assert decoded.column("text").null_count == expected.column("text").null_count


def test_parallel_parquet_pages_match_pyarrow_zstd(tmp_path):
    path = tmp_path / "strings-zstd.parquet"
    _write_string_table(path, rows=4000, compression="zstd")

    decoded = read_simple_string_parquet(str(path), workers=4)

    assert decoded is not None
    assert decoded.equals(pq.read_table(path))


def test_parallel_parquet_pages_falls_back_for_multiple_row_groups(tmp_path):
    path = tmp_path / "row-groups.parquet"
    table = pa.table({"text": pa.array(["x" * 100] * 100, type=pa.string())})
    pq.write_table(table, path, compression="snappy", row_group_size=50)
    assert pq.ParquetFile(path).metadata.num_row_groups == 2

    assert read_simple_string_parquet(str(path), workers=2) is None
