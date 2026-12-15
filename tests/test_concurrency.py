from concurrent.futures import ThreadPoolExecutor

from minivec.engine import Engine


def test_parallel(tmp_path):
    e = Engine(tmp_path)
    e.create("c", 1, "l2")

    def worker(i):
        e.call("c", "put", [{"id": str(i), "vector": [i]}])
        assert e.call("c", "search", [i], 1)[0]["id"] == str(i)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(worker, range(50)))
    assert Engine(tmp_path).call("c", "stats")["count"] == 50
