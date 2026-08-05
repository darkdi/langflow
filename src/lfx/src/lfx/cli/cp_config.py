"""Configuration and credential storage for the control-plane CLI."""

# Keyring backends are third-party plugins and do not share a stable exception
# hierarchy; this boundary catches them all and emits fixed, redacted errors.
# ruff: noqa: BLE001, EM101, EM102, TRY003

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import stat
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from platformdirs import user_config_dir

_CONFIG_DIR_ENV = "LANGFLOW_CP_CONFIG_DIR"
_CONFIG_FILENAME = "config.json"
_CONFIG_VERSION = 1
_KEYRING_SERVICE = "langflow-cp"
_MAX_CREDENTIAL_LENGTH = 16 * 1024
_SECURE_KEYRING_BACKEND_MODULES = (
    "keyring.backends.SecretService",
    "keyring.backends.Windows",
    "keyring.backends.kwallet",
    "keyring.backends.libsecret",
    "keyring.backends.macOS",
)

AuthMode = Literal["api_key", "bearer"]
CredentialKind = Literal["api-key", "editor-access-token"]


class CpConfigError(ValueError):
    """Raised when control-plane CLI configuration is missing or invalid."""


class CpCredentialError(RuntimeError):
    """Raised when secure credential storage cannot be used."""


@dataclass(frozen=True)
class CpConfig:
    """Non-secret control-plane CLI configuration."""

    version: int = _CONFIG_VERSION
    editor_url: str | None = None
    control_plane_url: str | None = None
    auth_mode: AuthMode | None = None


def config_dir() -> Path:
    """Return the directory containing control-plane CLI metadata."""
    override = os.environ.get(_CONFIG_DIR_ENV)
    if override:
        if os.name == "nt":
            raise CpConfigError(
                "LANGFLOW_CP_CONFIG_DIR is not supported on Windows; use the user-protected AppData location."
            )
        return Path(override).expanduser()
    return Path(user_config_dir("langflow", "langflow")) / "control-plane"


def config_path() -> Path:
    """Return the control-plane metadata file path."""
    return config_dir() / _CONFIG_FILENAME


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise CpConfigError("Control-plane configuration path is unreadable.") from exc


def _validate_parent_integrity(path: Path) -> None:
    """Reject symlink/reparse ancestors and writable POSIX directories."""
    uid = os.getuid() if os.name == "posix" else None
    absolute = path.absolute()
    for component in [*reversed(absolute.parents), absolute]:
        metadata = _lstat(component)
        if metadata is None:
            continue
        windows_reparse = bool(
            getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )
        if stat.S_ISLNK(metadata.st_mode) or windows_reparse or not stat.S_ISDIR(metadata.st_mode):
            raise CpConfigError("Control-plane configuration path is not a secure directory.")
        if os.name == "posix":
            writable = metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
            sticky_owner_directory = bool(metadata.st_mode & stat.S_ISVTX) and metadata.st_uid in {0, uid}
            if writable and not sticky_owner_directory:
                raise CpConfigError("Control-plane configuration path is group- or world-writable.")


def _validate_owned_config_node(path: Path, *, directory: bool) -> bool:
    """Validate one existing user-owned config directory or regular file."""
    metadata = _lstat(path)
    if metadata is None:
        return False
    expected_kind = stat.S_ISDIR if directory else stat.S_ISREG
    windows_reparse = bool(
        getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )
    if stat.S_ISLNK(metadata.st_mode) or windows_reparse or not expected_kind(metadata.st_mode):
        raise CpConfigError("Control-plane configuration path has an unsafe file type.")
    if os.name == "posix":
        if metadata.st_uid != os.getuid():
            raise CpConfigError("Control-plane configuration path is not owned by the current user.")
        if metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise CpConfigError("Control-plane configuration path is group- or world-writable.")
    return True


def _is_explicit_loopback(hostname: str) -> bool:
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def validate_base_url(value: str) -> str:
    """Validate and normalize an Editor or control-plane origin."""
    candidate = value.strip()
    if not candidate:
        raise CpConfigError("URL must not be empty.")

    try:
        parsed = urlsplit(candidate)
        _ = parsed.port
    except ValueError as exc:
        raise CpConfigError("URL has an invalid port.") from exc

    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise CpConfigError("URL must be an absolute HTTP(S) URL.")
    if parsed.username is not None or parsed.password is not None:
        raise CpConfigError("URL must not contain credentials.")
    if parsed.query or parsed.fragment:
        raise CpConfigError("URL must not contain a query or fragment.")
    if parsed.path not in {"", "/"}:
        raise CpConfigError("URL must be an origin without a path.")
    if parsed.scheme != "https" and not _is_explicit_loopback(parsed.hostname):
        raise CpConfigError("URL must use HTTPS; HTTP is allowed only for an explicit loopback host.")

    return urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


def load_cp_config() -> CpConfig:
    """Load non-secret CLI metadata, returning an empty config when absent."""
    path = config_path()
    directory = path.parent
    _validate_parent_integrity(directory.parent)
    if not _validate_owned_config_node(directory, directory=True):
        return CpConfig()
    if not _validate_owned_config_node(path, directory=False):
        return CpConfig()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CpConfigError("Control-plane configuration is unreadable.") from exc
    if not isinstance(payload, dict):
        raise CpConfigError("Control-plane configuration must be a JSON object.")

    version = payload.get("version", _CONFIG_VERSION)
    if version != _CONFIG_VERSION:
        raise CpConfigError(f"Unsupported control-plane configuration version: {version!r}.")

    editor_url = payload.get("editor_url")
    control_plane_url = payload.get("control_plane_url")
    auth_mode = payload.get("auth_mode")
    if editor_url is not None and not isinstance(editor_url, str):
        raise CpConfigError("Configured Editor URL is invalid.")
    if control_plane_url is not None and not isinstance(control_plane_url, str):
        raise CpConfigError("Configured control-plane URL is invalid.")
    if auth_mode not in {None, "api_key", "bearer"}:
        raise CpConfigError("Configured authentication mode is invalid.")

    return CpConfig(
        editor_url=validate_base_url(editor_url) if editor_url else None,
        control_plane_url=validate_base_url(control_plane_url) if control_plane_url else None,
        auth_mode=auth_mode,
    )


def save_cp_config(config: CpConfig) -> None:
    """Atomically persist non-secret CLI metadata."""
    directory = config_dir()
    try:
        _validate_parent_integrity(directory.parent)
        if not _validate_owned_config_node(directory, directory=True):
            directory.mkdir(parents=True, exist_ok=False, mode=0o700)
            directory.chmod(0o700)
            _validate_owned_config_node(directory, directory=True)
    except OSError as exc:
        raise CpConfigError("Cannot create the control-plane configuration directory.") from exc

    target = config_path()
    _validate_owned_config_node(target, directory=False)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=".config-",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(asdict(config), temporary, indent=2, sort_keys=True)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        temporary_path.chmod(0o600)
        temporary_path.replace(target)
        target.chmod(0o600)
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise CpConfigError("Cannot write control-plane configuration.") from exc


def _credential_username(editor_url: str, kind: CredentialKind) -> str:
    digest = hashlib.sha256(editor_url.encode("utf-8")).hexdigest()
    return f"{kind}:{digest}"


def _keyring_module():
    try:
        import keyring

        backend = keyring.get_keyring()
        priority = backend.priority
        backend_module = type(backend).__module__
        if float(priority) <= 0 or not any(
            backend_module == allowed or backend_module.startswith(f"{allowed}.")
            for allowed in _SECURE_KEYRING_BACKEND_MODULES
        ):
            raise CpCredentialError("No secure OS keyring is available.")
    except CpCredentialError:
        raise
    except Exception:
        raise CpCredentialError("No secure OS keyring is available.") from None
    return keyring


def validate_credential_value(value: str) -> None:
    """Reject values that are unsafe or unreasonable to place in an authentication header."""
    if not value:
        raise CpCredentialError("Credential must not be empty.")
    if len(value) > _MAX_CREDENTIAL_LENGTH:
        raise CpCredentialError("Credential exceeds the allowed size.")
    if any(character in value for character in ("\r", "\n", "\0")):
        raise CpCredentialError("Credential contains invalid characters.")


def store_credential(editor_url: str, kind: CredentialKind, value: str) -> None:
    """Store one Editor credential in the operating system keyring."""
    validate_credential_value(value)
    keyring = _keyring_module()
    try:
        keyring.set_password(_KEYRING_SERVICE, _credential_username(editor_url, kind), value)
    except Exception:
        raise CpCredentialError("Could not store the credential in the OS keyring.") from None


def load_credential(editor_url: str, kind: CredentialKind) -> str | None:
    """Load one Editor credential from the operating system keyring."""
    keyring = _keyring_module()
    try:
        value = keyring.get_password(_KEYRING_SERVICE, _credential_username(editor_url, kind))
    except Exception:
        raise CpCredentialError("Could not read credentials from the OS keyring.") from None
    if value is not None:
        try:
            validate_credential_value(value)
        except (CpCredentialError, TypeError):
            raise CpCredentialError("Stored credential is invalid.") from None
    return value


def editor_auth_headers(config: CpConfig) -> dict[str, str]:
    """Return exactly one configured Editor authentication header."""
    if config.editor_url is None:
        raise CpConfigError("Editor URL is not configured. Run `control-plane config set editor-url URL`.")
    if config.auth_mode == "api_key":
        api_key = load_credential(config.editor_url, "api-key")
        if not api_key:
            raise CpCredentialError("Editor API key is not available in the OS keyring.")
        return {"x-api-key": api_key}
    if config.auth_mode == "bearer":
        token = load_credential(config.editor_url, "editor-access-token")
        if not token:
            raise CpCredentialError("Editor access token is not available in the OS keyring. Run `control-plane auth`.")
        return {"Authorization": f"Bearer {token}"}
    raise CpCredentialError("Editor authentication is not configured. Run `control-plane auth` or set an API key.")
