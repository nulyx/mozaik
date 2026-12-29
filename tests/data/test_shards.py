import numpy as np

from mozaik.data.shards import ShardReader, ShardWriter, list_shards


def test_roundtrip(tmp_path):
    docs = ["birinci belge", "ikinci belge 😀", "third document"]
    with ShardWriter(tmp_path / "kaynak") as w:
        for d in docs:
            w.write_text(d)
        w.write(np.frombuffer(b"bytes", dtype=np.uint8))
    r = ShardReader(tmp_path / "kaynak")
    assert len(r) == 4
    assert [r.text(i) for i in range(3)] == docs
    assert r[3].tobytes() == b"bytes"
    assert r.num_bytes == sum(len(d.encode()) for d in docs) + 5
    assert list(list_shards(tmp_path)) == ["kaynak"]


def test_empty_shard(tmp_path):
    ShardWriter(tmp_path / "bos").close()
    assert len(ShardReader(tmp_path / "bos")) == 0


def test_shard_names_with_dots(tmp_path):
    with ShardWriter(tmp_path / "source.v1.0") as w:
        w.write_text("merhaba")
    assert list(list_shards(tmp_path)) == ["source.v1.0"]
    reader = ShardReader(list_shards(tmp_path)["source.v1.0"])
    assert len(reader) == 1 and reader.text(0) == "merhaba"
