import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


@pytest.fixture(scope="session")
def models_dir():
    d = os.path.join(ROOT, "models")
    if not os.path.exists(os.path.join(d, "video_int8.onnx")):
        from jetson_sim.models import build_all
        build_all(d, verbose=False)
    return d
