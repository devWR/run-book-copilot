import os
import subprocess
import sys


def test_no_tracing_variable_reaches_a_test():
    # Names only: a failure must not print a value.
    names = [n for n in os.environ if n.startswith("OTEL_")]
    names += [n for n in ("DEPLOYMENT_ENVIRONMENT", "SERVICE_VERSION") if n in os.environ]
    assert names == []


def test_importing_deepeval_loads_no_env_file(tmp_path):
    (tmp_path / ".env").write_text("FROM_ENV_FILE=1\n")
    code = "import os, deepeval; print('FROM_ENV_FILE' in os.environ)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**os.environ, "DEEPEVAL_TELEMETRY_OPT_OUT": "YES"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines()[-1] == "False"


def test_the_deepeval_pytest_plugin_is_off(pytestconfig):
    # It is loaded before conftest.py can turn the .env loading off.
    assert not pytestconfig.pluginmanager.hasplugin("deepeval")
