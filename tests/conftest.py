import pytest

from fusiondetect.config import GridConfig, ModelConfig
from fusiondetect.data.synthetic import SyntheticScene, synthetic_split
from fusiondetect.health.gate import HealthGate

TINY = ModelConfig(grid=GridConfig(-25.6, 25.6, -25.6, 25.6, cell=0.8), feat_channels=16, image_hw=(48, 80))


@pytest.fixture(scope="session")
def tiny_cfg() -> ModelConfig:
    return TINY


@pytest.fixture(scope="session")
def scene() -> SyntheticScene:
    return SyntheticScene(7, num_frames=12)


@pytest.fixture(scope="session")
def gate() -> HealthGate:
    return HealthGate.calibrate([f for s in synthetic_split("train", 4, 8) for f in s])
