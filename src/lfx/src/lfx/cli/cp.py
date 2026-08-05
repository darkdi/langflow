"""Control-plane commands shared by the ``lfx`` and ``langflow`` CLIs."""

# CLI failures are deliberately constructed at their call sites so every
# network/keyring boundary emits a specific redacted message.
# ruff: noqa: BLE001, EM101, EM102, TC003, TRY003

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
import re
import secrets
import stat
import tempfile
import time
import webbrowser
from dataclasses import replace
from functools import wraps
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit
from uuid import UUID

import httpx
import typer

if TYPE_CHECKING:
    from typing import BinaryIO

from lfx.cli.cp_config import (
    CpConfig,
    CpConfigError,
    CpCredentialError,
    editor_auth_headers,
    load_cp_config,
    save_cp_config,
    store_credential,
    validate_base_url,
    validate_credential_value,
)

_REQUEST_TIMEOUT_SECONDS = 30.0
_BROWSER_AUTH_TIMEOUT_SECONDS = 120.0
_ARTIFACT_CONTENT_TYPE = "application/vnd.langflow.lfpkg+zip"
_MAX_JSON_RESPONSE_BYTES = 1024 * 1024
_MAX_ARTIFACT_BYTES = 100 * 1024 * 1024
_ARTIFACT_COPY_CHUNK_BYTES = 1024 * 1024
_HTTP_REDIRECT_MIN = 300
_HTTP_REDIRECT_MAX_EXCLUSIVE = 400
_ENVIRONMENT_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


class CpCliError(RuntimeError):
    """A safe, user-facing control-plane CLI failure."""


cp_app = typer.Typer(
    name="control-plane",
    help="Authenticate and deploy through a Langflow control plane.",
    no_args_is_help=True,
    add_completion=False,
)
config_app = typer.Typer(name="config", help="Configure control-plane targets.", no_args_is_help=True)
cp_app.add_typer(config_app, name="config")


def register(app: typer.Typer) -> None:
    """Register the control-plane command group on a parent Typer app."""
    app.add_typer(cp_app, name="control-plane")


def _handle_cli_errors(command):
    @wraps(command)
    def guarded(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except (CpCliError, CpConfigError, CpCredentialError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from None

    return guarded


def _require_editor_url(config: CpConfig) -> str:
    if config.editor_url is None:
        raise CpConfigError("Editor URL is not configured. Run `control-plane config set editor-url URL`.")
    return config.editor_url


def _require_control_plane_url(config: CpConfig) -> str:
    if config.control_plane_url is None:
        raise CpConfigError(
            "Control-plane URL is not configured. "
            "Run `control-plane config set control-plane-url URL` for artifact deploys."
        )
    return config.control_plane_url


def _make_http_client(base_url: str, *, trust_env: bool) -> httpx.Client:
    return httpx.Client(
        base_url=base_url,
        timeout=_REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        headers={"Accept": "application/json"},
        trust_env=trust_env,
    )


def _is_loopback_origin(base_url: str) -> bool:
    hostname = urlsplit(base_url).hostname
    if not hostname:
        return False
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _request(
    *,
    resource: Literal["Editor", "Control plane"],
    base_url: str,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    data: dict[str, str] | None = None,
    files: dict[str, Any] | None = None,
    max_response_bytes: int = _MAX_JSON_RESPONSE_BYTES,
) -> httpx.Response:
    try:
        # CP bearer tokens must not be forwarded through a proxy inherited from
        # the caller's environment. Editor calls retain normal enterprise proxy
        # behavior because the Editor is the configured authentication origin.
        with (
            _make_http_client(
                base_url,
                trust_env=resource == "Editor" and not _is_loopback_origin(base_url),
            ) as client,
            client.stream(
                method,
                path,
                headers=headers,
                json=json_body,
                data=data,
                files=files,
            ) as response,
        ):
            if _HTTP_REDIRECT_MIN <= response.status_code < _HTTP_REDIRECT_MAX_EXCLUSIVE:
                raise CpCliError(f"{resource} rejected the request with an unexpected redirect.")
            if not response.is_success:
                raise CpCliError(f"{resource} request failed (HTTP {response.status_code}).")
            content_length = response.headers.get("content-length")
            if content_length is not None:
                try:
                    parsed_content_length = int(content_length)
                    if parsed_content_length < 0:
                        raise ValueError
                    if parsed_content_length > max_response_bytes:
                        raise CpCliError(f"{resource} response exceeded the allowed size.")
                except ValueError:
                    raise CpCliError(f"{resource} returned an invalid Content-Length header.") from None

            content = bytearray()
            for chunk in response.iter_bytes():
                if len(content) + len(chunk) > max_response_bytes:
                    raise CpCliError(f"{resource} response exceeded the allowed size.")
                content.extend(chunk)
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                content=bytes(content),
                request=response.request,
            )
    except httpx.HTTPError:
        raise CpCliError(f"Could not reach the {resource.lower()}.") from None


def _response_object(response: httpx.Response, resource: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        raise CpCliError(f"{resource} returned an invalid JSON response.") from None
    if not isinstance(payload, dict):
        raise CpCliError(f"{resource} returned an invalid JSON response.")
    return payload


def _required_access_token(payload: dict[str, Any], resource: str) -> str:
    token = payload.get("access_token")
    if not isinstance(token, str) or not token:
        raise CpCliError(f"{resource} response did not contain an access token.")
    try:
        validate_credential_value(token)
    except CpCredentialError:
        raise CpCliError(f"{resource} returned an invalid access token.") from None
    return token


def _pkce_verifier() -> str:
    return secrets.token_urlsafe(64)


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _authorization_url(editor_url: str, *, redirect_uri: str, state: str, challenge: str) -> str:
    parsed = urlsplit(editor_url)
    path = f"{parsed.path.rstrip('/')}/api/v1/auth/cli-login"
    query = urlencode(
        {
            "redirect_uri": redirect_uri,
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
    )
    return urlunsplit((parsed.scheme, parsed.netloc, path, query, ""))


def _send_callback_response(handler: BaseHTTPRequestHandler, status_code: int, message: str) -> None:
    body = message.encode("utf-8")
    handler.send_response(status_code)
    handler.send_header("Content-Type", "text/plain; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _receive_browser_code(
    editor_url: str,
    *,
    state: str,
    challenge: str,
    timeout_seconds: float = _BROWSER_AUTH_TIMEOUT_SECONDS,
) -> tuple[str, str]:
    callback: dict[str, str] = {}

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path != "/callback":
                _send_callback_response(self, 404, "Not found.")
                return
            values = parse_qs(parsed.query, keep_blank_values=True)
            callback["state"] = values.get("state", [""])[0]
            callback["code"] = values.get("code", [""])[0]
            callback["error"] = values.get("error", [""])[0]
            _send_callback_response(self, 200, "Authentication received. You may close this window.")

        def log_message(self, _format: str, *_args: object) -> None:
            return

    try:
        server = HTTPServer(("127.0.0.1", 0), CallbackHandler)
    except OSError:
        raise CpCliError("Could not start the local authentication callback listener.") from None

    try:
        port = server.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}/callback"
        login_url = _authorization_url(editor_url, redirect_uri=redirect_uri, state=state, challenge=challenge)
        try:
            browser_opened = webbrowser.open(login_url, new=1, autoraise=True)
        except Exception:
            raise CpCliError("Could not open a browser for authentication.") from None
        if not browser_opened:
            raise CpCliError("Could not open a browser for authentication.")

        deadline = time.monotonic() + timeout_seconds
        while "state" not in callback and time.monotonic() < deadline:
            server.timeout = max(0.0, min(1.0, deadline - time.monotonic()))
            server.handle_request()
    finally:
        server.server_close()

    if "state" not in callback:
        raise CpCliError("Browser authentication timed out.")
    if callback.get("error"):
        raise CpCliError("Browser authentication was not completed.")
    if not secrets.compare_digest(callback.get("state", ""), state):
        raise CpCliError("Browser authentication returned an invalid state.")
    code = callback.get("code", "")
    if not code:
        raise CpCliError("Browser authentication did not return an authorization code.")
    return code, redirect_uri


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    if not content:
        raise CpCliError("Editor returned an empty deployment artifact.")
    destination = path.expanduser()
    temporary_path: Path | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as temp:
            temporary_path = Path(temp.name)
            temp.write(content)
            temp.flush()
            os.fsync(temp.fileno())
        temporary_path.chmod(0o600)
        temporary_path.replace(destination)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise CpCliError("Could not write the deployment artifact.") from None


def _snapshot_artifact_file(path: Path) -> BinaryIO:
    """Open and copy one stable, regular artifact before minting a CP token."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = None
    snapshot = None
    try:
        descriptor = os.open(path, flags)
        source = os.fdopen(descriptor, "rb")
    except OSError:
        if descriptor is not None:
            os.close(descriptor)
        raise CpCliError("Deployment artifact is not a safe regular file.") from None

    try:
        with source:
            source_metadata = os.fstat(source.fileno())
            path_metadata = path.lstat()
            if (
                not stat.S_ISREG(source_metadata.st_mode)
                or not stat.S_ISREG(path_metadata.st_mode)
                or (path_metadata.st_dev, path_metadata.st_ino) != (source_metadata.st_dev, source_metadata.st_ino)
            ):
                raise CpCliError("Deployment artifact is not a safe regular file.")
            if os.name == "posix" and (
                source_metadata.st_uid != os.getuid() or source_metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                raise CpCliError("Deployment artifact ownership or permissions are unsafe.")
            if source_metadata.st_size <= 0:
                raise CpCliError("Deployment artifact is empty.")
            if source_metadata.st_size > _MAX_ARTIFACT_BYTES:
                raise CpCliError("Deployment artifact exceeds the allowed size.")

            snapshot = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115 - caller owns and closes snapshot
            if os.name == "posix":
                os.fchmod(snapshot.fileno(), 0o600)
            copied = 0
            while chunk := source.read(_ARTIFACT_COPY_CHUNK_BYTES):
                copied += len(chunk)
                if copied > _MAX_ARTIFACT_BYTES:
                    raise CpCliError("Deployment artifact exceeds the allowed size.")
                snapshot.write(chunk)
            snapshot.flush()
            snapshot.seek(0)
            return snapshot
    except CpCliError:
        if snapshot is not None:
            snapshot.close()
        raise
    except OSError:
        if snapshot is not None:
            snapshot.close()
        raise CpCliError("Could not safely snapshot the deployment artifact.") from None


def _print_operation_result(payload: dict[str, Any], action: str) -> None:
    safe_keys = ("operation_id", "deployment_id", "revision", "status", "id")
    safe_payload = {key: payload[key] for key in safe_keys if key in payload}
    if safe_payload:
        typer.echo(json.dumps(safe_payload, sort_keys=True))
    else:
        typer.echo(f"{action} accepted.")


@config_app.command(name="set", help="Set non-secret target metadata or a keyring-backed Editor API key.")
@_handle_cli_errors
def config_set_command(
    setting: Literal["editor-url", "control-plane-url", "api-key"] = typer.Argument(...),
    value: str | None = typer.Argument(None),
) -> None:
    """Set one control-plane CLI configuration value."""
    config = load_cp_config()
    if setting == "editor-url":
        if value is None:
            raise CpConfigError("Editor URL value is required.")
        editor_url = validate_base_url(value)
        auth_mode = config.auth_mode if editor_url == config.editor_url else None
        save_cp_config(replace(config, editor_url=editor_url, auth_mode=auth_mode))
        typer.echo("Editor URL configured.")
        return
    if setting == "control-plane-url":
        if value is None:
            raise CpConfigError("Control-plane URL value is required.")
        save_cp_config(replace(config, control_plane_url=validate_base_url(value)))
        typer.echo("Control-plane URL configured.")
        return

    editor_url = _require_editor_url(config)
    if value is not None:
        raise CpConfigError("Editor API keys must be entered at the hidden prompt, not as a command argument.")
    api_key = typer.prompt("Editor API key", hide_input=True)
    store_credential(editor_url, "api-key", api_key)
    save_cp_config(replace(config, auth_mode="api_key"))
    typer.echo("Editor API key stored in the OS keyring.")


@cp_app.command(name="auth", help="Authenticate to the Editor through a browser and cache an Editor access token.")
@_handle_cli_errors
def auth_command() -> None:
    """Run loopback authorization-code + PKCE authentication against the Editor."""
    config = load_cp_config()
    editor_url = _require_editor_url(config)
    state = secrets.token_urlsafe(32)
    verifier = _pkce_verifier()
    challenge = _pkce_challenge(verifier)
    code, redirect_uri = _receive_browser_code(editor_url, state=state, challenge=challenge)

    response = _request(
        resource="Editor",
        base_url=editor_url,
        method="POST",
        path="/api/v1/auth/cli-login/token",
        json_body={
            "code": code,
            "state": state,
            "redirect_uri": redirect_uri,
            "code_verifier": verifier,
        },
    )
    access_token = _required_access_token(_response_object(response, "Editor"), "Editor")
    store_credential(editor_url, "editor-access-token", access_token)
    save_cp_config(replace(config, auth_mode="bearer"))
    typer.echo("Editor authentication complete.")


@cp_app.command(name="whoami", help="Show the Editor identity for the configured credential.")
@_handle_cli_errors
def whoami_command() -> None:
    """Validate the configured Editor credential without contacting the control plane."""
    config = load_cp_config()
    editor_url = _require_editor_url(config)
    response = _request(
        resource="Editor",
        base_url=editor_url,
        method="GET",
        path="/api/v1/users/whoami",
        headers=editor_auth_headers(config),
    )
    payload = _response_object(response, "Editor")
    username = payload.get("username")
    user_id = payload.get("id")
    if isinstance(username, str) and isinstance(user_id, str):
        typer.echo(f"{username} ({user_id})")
    elif isinstance(username, str):
        typer.echo(username)
    else:
        typer.echo("Editor credential is valid.")


@cp_app.command(name="package", help="Build a deployment artifact from an Editor project.")
@_handle_cli_errors
def package_command(
    project: UUID = typer.Option(..., "--project", help="Editor project UUID."),
    out: Path = typer.Option(..., "--out", help="Path to write the deployment artifact."),
) -> None:
    """Request an immutable artifact from the Editor and write it atomically."""
    config = load_cp_config()
    editor_url = _require_editor_url(config)
    response = _request(
        resource="Editor",
        base_url=editor_url,
        method="POST",
        path="/api/v1/control-plane/artifacts",
        headers=editor_auth_headers(config),
        json_body={"project_id": str(project)},
        max_response_bytes=_MAX_ARTIFACT_BYTES,
    )
    _atomic_write_bytes(out, response.content)
    typer.echo(f"Deployment artifact written to {out.expanduser()}.")


@cp_app.command(name="deploy", help="Deploy a project through the Editor or upload an existing artifact directly.")
@_handle_cli_errors
def deploy_command(
    environment: str = typer.Option(..., "--environment", "-e", help="Control-plane environment name."),
    project: UUID | None = typer.Option(None, "--project", help="Editor project UUID for Editor orchestration."),
    artifact: Path | None = typer.Option(None, "--artifact", help="Artifact path for direct control-plane upload."),
) -> None:
    """Run exactly one of the Editor-orchestrated or direct-artifact deployment modes."""
    if (project is None) == (artifact is None):
        raise typer.BadParameter("Exactly one of --project or --artifact is required.")
    if _ENVIRONMENT_PATTERN.fullmatch(environment) is None:
        raise typer.BadParameter(
            "--environment must be 1-128 ASCII letters, digits, dots, underscores, or hyphens.",
            param_hint="--environment",
        )

    config = load_cp_config()
    editor_url = _require_editor_url(config)
    auth_headers = editor_auth_headers(config)
    if project is not None:
        response = _request(
            resource="Editor",
            base_url=editor_url,
            method="POST",
            path="/api/v1/control-plane/deployments",
            headers=auth_headers,
            json_body={"project_id": str(project), "environment": environment},
        )
        _print_operation_result(_response_object(response, "Editor"), "Deployment")
        return

    assert artifact is not None  # noqa: S101 - narrowed by the mutually-exclusive option check
    artifact_path = artifact.expanduser()
    control_plane_url = _require_control_plane_url(config)
    artifact_file = _snapshot_artifact_file(artifact_path)
    control_plane_token = ""
    try:
        token_response = _request(
            resource="Editor",
            base_url=editor_url,
            method="POST",
            path="/api/v1/control-plane/token",
            headers=auth_headers,
        )
        control_plane_token = _required_access_token(_response_object(token_response, "Editor"), "Editor")

        try:
            deploy_response = _request(
                resource="Control plane",
                base_url=control_plane_url,
                method="POST",
                path="/api/v1/deployments",
                headers={"Authorization": f"Bearer {control_plane_token}"},
                data={"environment": environment},
                files={"artifact": (artifact_path.name, artifact_file, _ARTIFACT_CONTENT_TYPE)},
            )
        except OSError:
            raise CpCliError("Could not read the deployment artifact.") from None
    finally:
        control_plane_token = ""
        artifact_file.close()

    _print_operation_result(_response_object(deploy_response, "Control plane"), "Deployment")
