"""Registration smoke test for the shared control-plane command group."""

from langflow.__main__ import app


def test_langflow_root_registers_control_plane_group(runner) -> None:
    result = runner.invoke(app, ["control-plane", "--help"])

    assert result.exit_code == 0, result.output
    assert "control plane" in result.output.lower()


def test_langflow_root_does_not_register_cp_alias(runner) -> None:
    result = runner.invoke(app, ["cp", "--help"])

    assert result.exit_code != 0
