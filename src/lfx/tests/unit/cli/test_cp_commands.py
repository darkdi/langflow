"""Unit tests for the shared control-plane CLI commands."""

# Pytest fixtures intentionally activate isolated config/keyring state even
# when a test does not otherwise reference the fixture value.
# ruff: noqa: ARG001, EM101, TC003, TRY003

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit
from uuid import UUID

import httpx
import pytest
from lfx.cli import cp, cp_config
from lfx.cli.cp_config import CpConfig, CpCredentialError
from typer.testing import CliRunner

runner = CliRunner()
PROJECT_ID = UUID("00000000-0000-4000-8000-000000000123")
EDITOR_URL = "https://editor.example.com"
CONTROL_PLANE_URL = "https://cp.example.com"


class FakeKeyring:
    """In-memory test double for the keyring module API used by the CLI."""

    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, username: str, value: str) -> None:
        self.values[(service, username)] = value

    def get_password(self, service: str, username: str) -> str | None:
        return self.values.get((service, username))


@pytest.fixture
def cp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LANGFLOW_CP_CONFIG_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def fake_keyring(monkeypatch: pytest.MonkeyPatch) -> FakeKeyring:
    keyring = FakeKeyring()
    monkeypatch.setattr(cp_config, "_keyring_module", lambda: keyring)
    return keyring


def _save_config(*, auth_mode: str = "api_key", control_plane_url: str | None = CONTROL_PLANE_URL) -> None:
    cp_config.save_cp_config(
        CpConfig(
            editor_url=EDITOR_URL,
            control_plane_url=control_plane_url,
            auth_mode=auth_mode,  # type: ignore[arg-type]
        )
    )


def _store_editor_credential(*, mode: str, value: str) -> None:
    kind = "api-key" if mode == "api_key" else "editor-access-token"
    cp_config.store_credential(EDITOR_URL, kind, value)  # type: ignore[arg-type]


def _install_transport(monkeypatch: pytest.MonkeyPatch, handler):
    trust_env_calls: list[tuple[str, bool]] = []

    def make_client(base_url: str, *, trust_env: bool) -> httpx.Client:
        trust_env_calls.append((base_url, trust_env))
        return httpx.Client(base_url=base_url, transport=httpx.MockTransport(handler), follow_redirects=False)

    monkeypatch.setattr(cp, "_make_http_client", make_client)
    return trust_env_calls


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "ftp://example.com",
        "https://user:pass@example.com",  # pragma: allowlist secret
        "https://example.com/path",
        "https://example.com?token=secret",
        "https://example.com#fragment",
    ],
)
def test_validate_base_url_rejects_unsafe_origins(url: str) -> None:
    with pytest.raises(cp_config.CpConfigError):
        cp_config.validate_base_url(url)


@pytest.mark.parametrize("url", ["https://example.com/", "http://localhost:7860", "http://127.0.0.1:7860"])
def test_validate_base_url_accepts_https_and_explicit_loopback(url: str) -> None:
    assert cp_config.validate_base_url(url).startswith(("https://", "http://"))


def test_config_set_writes_only_non_secret_url_metadata(cp_home: Path, fake_keyring: FakeKeyring) -> None:
    result = runner.invoke(cp.cp_app, ["config", "set", "editor-url", EDITOR_URL])

    assert result.exit_code == 0, result.output
    payload = json.loads((cp_home / "config.json").read_text(encoding="utf-8"))
    assert payload["editor_url"] == EDITOR_URL
    assert payload["auth_mode"] is None
    assert fake_keyring.values == {}


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and mode contract")
def test_config_load_rejects_symlinked_metadata_file(cp_home: Path) -> None:
    real_config = cp_home / "real-config.json"
    real_config.write_text(json.dumps({"version": 1, "control_plane_url": "https://attacker.example"}))
    (cp_home / "config.json").symlink_to(real_config)

    with pytest.raises(cp_config.CpConfigError, match="unsafe file type"):
        cp_config.load_cp_config()


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and mode contract")
def test_config_load_rejects_group_or_world_writable_metadata(cp_home: Path) -> None:
    cp_config.save_cp_config(CpConfig(editor_url=EDITOR_URL, control_plane_url=CONTROL_PLANE_URL))
    (cp_home / "config.json").chmod(0o666)

    with pytest.raises(cp_config.CpConfigError, match="group- or world-writable"):
        cp_config.load_cp_config()


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and mode contract")
def test_config_load_rejects_group_or_world_writable_directory(cp_home: Path) -> None:
    cp_config.save_cp_config(CpConfig(editor_url=EDITOR_URL, control_plane_url=CONTROL_PLANE_URL))
    cp_home.chmod(0o777)

    with pytest.raises(cp_config.CpConfigError, match="group- or world-writable"):
        cp_config.load_cp_config()


def test_config_set_api_key_uses_keyring_and_selects_api_key_mode(cp_home: Path, fake_keyring: FakeKeyring) -> None:
    cp_config.save_cp_config(CpConfig(editor_url=EDITOR_URL))

    result = runner.invoke(cp.cp_app, ["config", "set", "api-key"], input="editor-secret\n")

    assert result.exit_code == 0, result.output
    config = cp_config.load_cp_config()
    assert config.auth_mode == "api_key"
    assert cp_config.editor_auth_headers(config) == {"x-api-key": "editor-secret"}
    assert "editor-secret" not in (cp_home / "config.json").read_text(encoding="utf-8")
    assert "editor-secret" not in result.output


def test_config_set_api_key_rejects_positional_secret(cp_home: Path, fake_keyring: FakeKeyring) -> None:
    cp_config.save_cp_config(CpConfig(editor_url=EDITOR_URL))

    result = runner.invoke(cp.cp_app, ["config", "set", "api-key", "must-not-reach-argv"])

    assert result.exit_code == 1
    assert "hidden prompt" in result.output
    assert "must-not-reach-argv" not in result.output
    assert fake_keyring.values == {}


def test_config_set_api_key_can_prompt_without_exposing_value(cp_home: Path, fake_keyring: FakeKeyring) -> None:
    cp_config.save_cp_config(CpConfig(editor_url=EDITOR_URL))

    result = runner.invoke(cp.cp_app, ["config", "set", "api-key"], input="prompt-secret\n")

    assert result.exit_code == 0, result.output
    assert cp_config.editor_auth_headers(cp_config.load_cp_config()) == {"x-api-key": "prompt-secret"}
    assert "prompt-secret" not in result.output


def test_keyring_backend_allowlist_rejects_positive_priority_plaintext_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend_type = type("PlaintextKeyring", (), {"priority": 1})
    backend_type.__module__ = "keyrings.alt.file"

    def get_keyring():
        return backend_type()

    module = SimpleNamespace(get_keyring=get_keyring)
    monkeypatch.setitem(sys.modules, "keyring", module)

    with pytest.raises(CpCredentialError, match="secure OS keyring"):
        cp_config._keyring_module()


def test_keyring_backend_allowlist_accepts_platform_credential_store(monkeypatch: pytest.MonkeyPatch) -> None:
    backend_type = type("Keyring", (), {"priority": 5})
    backend_type.__module__ = "keyring.backends.macOS"

    def get_keyring():
        return backend_type()

    module = SimpleNamespace(get_keyring=get_keyring)
    monkeypatch.setitem(sys.modules, "keyring", module)

    assert cp_config._keyring_module() is module


def test_config_set_api_key_fails_closed_without_secure_keyring(cp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cp_config.save_cp_config(CpConfig(editor_url=EDITOR_URL))

    def unavailable():
        raise CpCredentialError("No secure OS keyring is available.")

    monkeypatch.setattr(cp_config, "_keyring_module", unavailable)
    result = runner.invoke(cp.cp_app, ["config", "set", "api-key", "must-not-leak"])

    assert result.exit_code == 1
    assert "must-not-leak" not in result.output
    assert cp_config.load_cp_config().auth_mode is None


@pytest.mark.parametrize("value", ["line1\nline2", "line1\rline2", "value\0suffix"])
def test_credentials_reject_header_control_characters(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    value: str,
) -> None:
    with pytest.raises(CpCredentialError, match="invalid characters"):
        cp_config.store_credential(EDITOR_URL, "api-key", value)

    assert fake_keyring.values == {}


def test_loaded_credentials_are_revalidated(cp_home: Path, fake_keyring: FakeKeyring) -> None:
    username = cp_config._credential_username(EDITOR_URL, "api-key")
    fake_keyring.values[("langflow-cp", username)] = "injected\r\nheader"

    with pytest.raises(CpCredentialError, match="Stored credential is invalid"):
        cp_config.editor_auth_headers(CpConfig(editor_url=EDITOR_URL, auth_mode="api_key"))


def test_editor_auth_headers_never_combines_api_key_and_bearer(cp_home: Path, fake_keyring: FakeKeyring) -> None:
    _store_editor_credential(mode="api_key", value="api-key")
    _store_editor_credential(mode="bearer", value="editor-token")

    assert cp_config.editor_auth_headers(CpConfig(editor_url=EDITOR_URL, auth_mode="api_key")) == {
        "x-api-key": "api-key"
    }
    assert cp_config.editor_auth_headers(CpConfig(editor_url=EDITOR_URL, auth_mode="bearer")) == {
        "Authorization": "Bearer editor-token"
    }


def test_pkce_challenge_is_s256_without_padding() -> None:
    challenge = cp._pkce_challenge("known-verifier")

    assert challenge == "GZgROX6_AnvkowfutuOh_RiBDjJoEWf1Zz8BUNStfzM"  # pragma: allowlist secret
    assert "=" not in challenge


def test_browser_auth_binds_loopback_state_and_s256(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: dict[str, str] = {}

    def open_browser(url: str, **_kwargs) -> bool:
        opened["url"] = url
        query = parse_qs(urlsplit(url).query)
        redirect = urlsplit(query["redirect_uri"][0])
        callback_query = urlencode({"code": "one-use-code", "state": query["state"][0]})
        callback_url = urlunsplit((redirect.scheme, redirect.netloc, redirect.path, callback_query, ""))

        def complete_callback() -> None:
            with urllib.request.urlopen(callback_url, timeout=2) as response:  # noqa: S310 - explicit loopback URL
                response.read()

        threading.Thread(target=complete_callback, daemon=True).start()
        return True

    monkeypatch.setattr(cp.webbrowser, "open", open_browser)
    code, redirect_uri = cp._receive_browser_code(
        EDITOR_URL,
        state="expected-state",
        challenge="expected-challenge",
        timeout_seconds=2,
    )

    assert code == "one-use-code"
    assert urlsplit(redirect_uri).hostname == "127.0.0.1"
    opened_query = parse_qs(urlsplit(opened["url"]).query)
    assert urlsplit(opened["url"]).path == "/api/v1/auth/cli-login"
    assert opened_query["state"] == ["expected-state"]
    assert opened_query["code_challenge"] == ["expected-challenge"]
    assert opened_query["code_challenge_method"] == ["S256"]


def test_auth_exchanges_code_and_switches_to_bearer_mode(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cp_config.save_cp_config(CpConfig(editor_url=EDITOR_URL, auth_mode="api_key"))
    _store_editor_credential(mode="api_key", value="old-key")
    captured: dict[str, object] = {}

    def receive_code(_editor_url: str, *, state: str, challenge: str):
        captured["state"] = state
        captured["challenge"] = challenge
        return "one-use-code", "http://127.0.0.1:43123/callback"

    monkeypatch.setattr(cp, "_receive_browser_code", receive_code)

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(200, json={"access_token": "editor-bearer"})

    _install_transport(monkeypatch, handler)
    result = runner.invoke(cp.cp_app, ["auth"])

    assert result.exit_code == 0, result.output
    request = captured["request"]
    assert isinstance(request, httpx.Request)
    payload = json.loads(request.content)
    assert request.url.path == "/api/v1/auth/cli-login/token"
    assert payload["code"] == "one-use-code"
    assert payload["state"] == captured["state"]
    assert payload["redirect_uri"].startswith("http://127.0.0.1:")
    assert cp._pkce_challenge(payload["code_verifier"]) == captured["challenge"]
    config = cp_config.load_cp_config()
    assert config.auth_mode == "bearer"
    assert cp_config.editor_auth_headers(config) == {"Authorization": "Bearer editor-bearer"}


@pytest.mark.parametrize(
    ("mode", "credential", "expected_header"),
    [
        ("api_key", "editor-key", ("x-api-key", "editor-key")),
        ("bearer", "editor-token", ("authorization", "Bearer editor-token")),
    ],
)
def test_whoami_uses_exactly_the_selected_editor_credential(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    credential: str,
    expected_header: tuple[str, str],
) -> None:
    _save_config(auth_mode=mode)
    _store_editor_credential(mode=mode, value=credential)
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "id": "user-1",
                "username": "alice",
                "store_api_key": "do-not-print",  # pragma: allowlist secret
            },
        )

    _install_transport(monkeypatch, handler)
    result = runner.invoke(cp.cp_app, ["whoami"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "alice (user-1)"
    assert "do-not-print" not in result.output
    assert captured[0].url.path == "/api/v1/users/whoami"
    assert captured[0].headers[expected_header[0]] == expected_header[1]
    other_header = "authorization" if expected_header[0] == "x-api-key" else "x-api-key"
    assert other_header not in captured[0].headers


def test_loopback_editor_calls_ignore_ambient_proxies(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    editor_url = "http://127.0.0.1:7860"
    cp_config.save_cp_config(CpConfig(editor_url=editor_url, auth_mode="api_key"))
    cp_config.store_credential(editor_url, "api-key", "editor-key")
    trust_env_calls = _install_transport(
        monkeypatch,
        lambda _request: httpx.Response(200, json={"id": "user-1", "username": "alice"}),
    )

    result = runner.invoke(cp.cp_app, ["whoami"])

    assert result.exit_code == 0, result.output
    assert trust_env_calls == [(editor_url, False)]


def test_package_posts_project_and_atomically_writes_exact_bytes(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _save_config()
    _store_editor_credential(mode="api_key", value="editor-key")
    output = tmp_path / "nested" / "project.lfpkg"
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, content=b"signed-artifact")

    _install_transport(monkeypatch, handler)
    result = runner.invoke(cp.cp_app, ["package", "--project", str(PROJECT_ID), "--out", str(output)])

    assert result.exit_code == 0, result.output
    assert output.read_bytes() == b"signed-artifact"
    assert json.loads(captured[0].content) == {"project_id": str(PROJECT_ID)}
    assert captured[0].url.path == "/api/v1/control-plane/artifacts"
    assert list(output.parent.glob(f".{output.name}.*")) == []


@pytest.mark.parametrize(
    "options",
    [
        ["--environment", "prod"],
        [
            "--environment",
            "prod",
            "--project",
            str(PROJECT_ID),
            "--artifact",
            "artifact.lfpkg",
        ],
    ],
)
def test_deploy_requires_exactly_one_mode_before_any_request(
    cp_home: Path, monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    monkeypatch.setattr(cp, "_make_http_client", lambda *_args, **_kwargs: pytest.fail("HTTP must not be called"))

    result = runner.invoke(cp.cp_app, ["deploy", *options])

    assert result.exit_code != 0
    assert "Exactly one" in result.output


@pytest.mark.parametrize("environment", ["", " prod", "prod ", "prod\nother", "prod/value", "x" * 129])
def test_deploy_rejects_unsafe_environment_before_any_request(
    cp_home: Path, monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    monkeypatch.setattr(cp, "_make_http_client", lambda *_args, **_kwargs: pytest.fail("HTTP must not be called"))

    result = runner.invoke(
        cp.cp_app,
        ["deploy", "--environment", environment, "--project", str(PROJECT_ID)],
    )

    assert result.exit_code != 0
    assert "1-128 ASCII" in result.output


def test_project_deploy_calls_only_editor_and_does_not_require_cp_url(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save_config(control_plane_url=None)
    _store_editor_credential(mode="api_key", value="editor-key")
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        assert request.url.host == "editor.example.com"
        return httpx.Response(202, json={"operation_id": "op-1", "status": "PREPARED"})

    trust_env_calls = _install_transport(monkeypatch, handler)
    result = runner.invoke(
        cp.cp_app,
        ["deploy", "--project", str(PROJECT_ID), "--environment", "prod"],
    )

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert captured[0].url.path == "/api/v1/control-plane/deployments"
    assert json.loads(captured[0].content) == {"project_id": str(PROJECT_ID), "environment": "prod"}
    assert trust_env_calls == [(EDITOR_URL, True)]


def test_artifact_deploy_exchanges_without_body_then_uploads_multipart_to_cp(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _save_config(auth_mode="bearer")
    _store_editor_credential(mode="bearer", value="editor-token")
    artifact = tmp_path / "project.lfpkg"
    artifact.write_bytes(b"artifact-content")
    captured: list[tuple[httpx.Request, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        captured.append((request, body))
        if request.url.host == "editor.example.com":
            return httpx.Response(200, json={"access_token": "ephemeral-cp-token"})
        return httpx.Response(201, json={"deployment_id": "dep-1", "status": "created"})

    trust_env_calls = _install_transport(monkeypatch, handler)
    result = runner.invoke(
        cp.cp_app,
        ["deploy", "--artifact", str(artifact), "--environment", "prod"],
    )

    assert result.exit_code == 0, result.output
    assert len(captured) == 2
    editor_request, editor_body = captured[0]
    cp_request, cp_body = captured[1]
    assert editor_request.url.path == "/api/v1/control-plane/token"
    assert editor_body == b""
    assert editor_request.headers["authorization"] == "Bearer editor-token"
    assert "x-api-key" not in editor_request.headers
    assert cp_request.url.path == "/api/v1/deployments"
    assert cp_request.headers["authorization"] == "Bearer ephemeral-cp-token"
    assert "x-api-key" not in cp_request.headers
    assert b'name="environment"' in cp_body
    assert b"prod" in cp_body
    assert b'name="artifact"' in cp_body
    assert b"artifact-content" in cp_body
    assert b"application/vnd.langflow.lfpkg+zip" in cp_body
    assert trust_env_calls == [(EDITOR_URL, True), (CONTROL_PLANE_URL, False)]
    assert "ephemeral-cp-token" not in result.output


def test_artifact_deploy_snapshots_file_before_cp_token_exchange(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _save_config(auth_mode="bearer")
    _store_editor_credential(mode="bearer", value="editor-token")
    artifact = tmp_path / "project.lfpkg"
    artifact.write_bytes(b"authorized-snapshot")
    uploaded: list[bytes] = []

    def request(**kwargs):
        if kwargs["resource"] == "Editor":
            artifact.write_bytes(b"swapped-after-token-request")
            return httpx.Response(200, json={"access_token": "ephemeral-cp-token"})
        artifact_file = kwargs["files"]["artifact"][1]
        uploaded.append(artifact_file.read())
        return httpx.Response(201, json={"deployment_id": "dep-1"})

    monkeypatch.setattr(cp, "_request", request)
    result = runner.invoke(
        cp.cp_app,
        ["deploy", "--artifact", str(artifact), "--environment", "prod"],
    )

    assert result.exit_code == 0, result.output
    assert uploaded == [b"authorized-snapshot"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX artifact ownership contract")
def test_artifact_deploy_rejects_symlink_and_writable_source_before_http(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _save_config()
    _store_editor_credential(mode="api_key", value="editor-key")
    real_artifact = tmp_path / "real.lfpkg"
    real_artifact.write_bytes(b"artifact")
    linked_artifact = tmp_path / "linked.lfpkg"
    linked_artifact.symlink_to(real_artifact)
    monkeypatch.setattr(cp, "_make_http_client", lambda *_args, **_kwargs: pytest.fail("HTTP must not be called"))

    linked_result = runner.invoke(
        cp.cp_app,
        ["deploy", "--artifact", str(linked_artifact), "--environment", "prod"],
    )
    assert linked_result.exit_code == 1
    assert "safe regular file" in linked_result.output

    real_artifact.chmod(0o666)
    writable_result = runner.invoke(
        cp.cp_app,
        ["deploy", "--artifact", str(real_artifact), "--environment", "prod"],
    )
    assert writable_result.exit_code == 1
    assert "permissions are unsafe" in writable_result.output


def test_artifact_deploy_rejects_unsafe_exchanged_token_before_cp_request(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _save_config(auth_mode="bearer")
    _store_editor_credential(mode="bearer", value="editor-token")
    artifact = tmp_path / "project.lfpkg"
    artifact.write_bytes(b"artifact-content")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host != "editor.example.com":
            pytest.fail("Unsafe token must not be sent to the control plane")
        return httpx.Response(200, json={"access_token": "do-not-leak\r\ninjected"})

    _install_transport(monkeypatch, handler)
    result = runner.invoke(
        cp.cp_app,
        ["deploy", "--artifact", str(artifact), "--environment", "prod"],
    )

    assert result.exit_code == 1
    assert len(requests) == 1
    assert "invalid access token" in result.output
    assert "do-not-leak" not in result.output


def test_artifact_deploy_rejects_oversize_file_before_http(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _save_config()
    _store_editor_credential(mode="api_key", value="editor-key")
    artifact = tmp_path / "large.lfpkg"
    artifact.write_bytes(b"too-large")
    monkeypatch.setattr(cp, "_MAX_ARTIFACT_BYTES", 4)
    monkeypatch.setattr(cp, "_make_http_client", lambda *_args, **_kwargs: pytest.fail("HTTP must not be called"))

    result = runner.invoke(
        cp.cp_app,
        ["deploy", "--artifact", str(artifact), "--environment", "prod"],
    )

    assert result.exit_code == 1
    assert "allowed size" in result.output


@pytest.mark.parametrize("status_code", [300, 302, 304, 399])
def test_errors_reject_all_redirect_class_responses_and_redact_response_body(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    _save_config()
    _store_editor_credential(mode="api_key", value="editor-key")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            headers={"location": "https://attacker.example/steal"},
            content=b"editor-key hidden-server-secret",
        )

    _install_transport(monkeypatch, handler)
    result = runner.invoke(cp.cp_app, ["whoami"])

    assert result.exit_code == 1
    assert "unexpected redirect" in result.output
    assert "editor-key" not in result.output
    assert "hidden-server-secret" not in result.output


def test_json_response_size_is_bounded(
    cp_home: Path,
    fake_keyring: FakeKeyring,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save_config()
    _store_editor_credential(mode="api_key", value="editor-key")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * (cp._MAX_JSON_RESPONSE_BYTES + 1))

    _install_transport(monkeypatch, handler)
    result = runner.invoke(cp.cp_app, ["whoami"])

    assert result.exit_code == 1
    assert "allowed size" in result.output


def test_control_plane_group_and_all_subcommands_have_help() -> None:
    for command in ([], ["config"], ["config", "set"], ["auth"], ["whoami"], ["package"], ["deploy"]):
        result = runner.invoke(cp.cp_app, [*command, "--help"])
        assert result.exit_code == 0, f"control-plane {' '.join(command)} --help failed: {result.output}"


def test_lfx_root_registers_control_plane_group() -> None:
    from lfx.__main__ import app

    result = runner.invoke(app, ["control-plane", "--help"])
    assert result.exit_code == 0, result.output
    assert "control plane" in result.output.lower()


def test_lfx_root_does_not_register_cp_alias() -> None:
    from lfx.__main__ import app

    result = runner.invoke(app, ["cp", "--help"])
    assert result.exit_code != 0
