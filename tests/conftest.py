import pytest


@pytest.fixture(autouse=True)
def _no_cpu_gate(monkeypatch):
    """Tests must not wait for the machine's real load average (CPU gate in point_pool)."""
    monkeypatch.setenv("OPENEA_CPU_LIMIT_FRAC", "0")


@pytest.fixture(autouse=True)
def _fresh_model_hamiltonian(monkeypatch):
    """Every test starts without a run Hamiltonian: ``set_model_hamiltonian`` (workflow tests) writes
    os.environ, and since 2026-12-03 the route of a PP element depends on it (sfX2C molecule ->
    all-electron ANO-RCC).  setenv records the absent value, so teardown removes what a test set."""
    monkeypatch.setenv("OPENEA_MODEL_HAMILTONIAN", "NONE")


@pytest.fixture(autouse=True)
def _no_run_watch(monkeypatch):
    """Workflow tests must not spawn the diagnostic companion process (run_watch.py)."""
    monkeypatch.setenv("OPENEA_RUN_WATCH", "0")
