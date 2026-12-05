import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    """Keep the small CPU tests fast on many-core hosts."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
