"""Registration smoke test for the shared control-plane command group."""

from langflow.__main__ import app


def test_langflow_root_registers_cp_group(runner) -> None:
    result = runner.invoke(app, ["cp", "--help"])

    assert result.exit_code == 0, result.output
    assert "control plane" in result.output.lower()
