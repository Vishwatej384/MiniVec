import os
import select
import subprocess
import sys

import pytest

from minivec.engine import Engine


@pytest.mark.parametrize("stage", ["partial", "synced"])
def test_sigkill(tmp_path, stage):
    code = """
from minivec.engine import Engine
from minivec.storage import wal
import os,sys,time
e=Engine(sys.argv[1])
e.create('x',1)
e.call('x','put',[dict(id='safe',vector=[1])])
original=wal.append
def interrupted(path,event):
    if sys.argv[2]=='synced':original(path,event)
    else:
        with path.open('ab') as f:
            f.write(b'12345678 {"seq":2,')
            f.flush()
            os.fsync(f.fileno())
    print('paused',flush=True)
    time.sleep(60)
wal.append=interrupted
e.call('x','put',[dict(id='second',vector=[2])])
"""
    with subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path), stage],
        stdout=subprocess.PIPE,
        env=dict(os.environ, PYTHONPATH="src"),
    ) as p:
        try:
            assert select.select([p.stdout], [], [], 15)[0]
            assert p.stdout.readline() == b"paused\n"
        finally:
            p.kill()
            p.wait()
    e = Engine(tmp_path)
    assert e.call("x", "get", "safe")["vector"] == [1]
    assert e.call("x", "stats")["count"] == 1 + (stage == "synced")
    e.call("x", "put", [{"id": "third", "vector": [3]}])
    assert Engine(tmp_path).call("x", "get", "third")["vector"] == [3]
