import pytest

from minivec.errors import Corruption
from minivec.storage.format import HEADER, decode


@pytest.mark.parametrize(
    "data", [b"MV", HEADER.pack(b"MV01", 8, 0), HEADER.pack(b"MV02", 0, 0)]
)
def test_broken_header(tmp_path, data):
    file = tmp_path / "snapshot"
    file.write_bytes(data)
    with pytest.raises(Corruption, match="header"):
        decode(file)
