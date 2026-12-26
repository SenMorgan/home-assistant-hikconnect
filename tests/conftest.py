import pytest


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    yield

# The test harness patches habluetooth.util.recover_adapter, gone in habluetooth 10, which pip
# installs next to it (the harness does not pin it). Nothing here uses Bluetooth.
try:
    import habluetooth.util as _habluetooth_util

    if not hasattr(_habluetooth_util, "recover_adapter"):
        _habluetooth_util.recover_adapter = None
except ImportError:
    pass
