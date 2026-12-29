from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from istots import cli, gemini_auth
from istots.gemini_auth import GeminiAuthConfigError


class _FakeKeyringBackend:
    priority = 1


def _install_fake_keyring(monkeypatch, *, stored_value: str | None = None):
    state = {"value": stored_value}

    fake_keyring = SimpleNamespace(
        get_keyring=lambda: _FakeKeyringBackend(),
        get_password=lambda service, username: state["value"],
        set_password=lambda service, username, value: state.__setitem__("value", value),
        delete_password=lambda service, username: state.__setitem__("value", None),
    )
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)
    return state


def test_configured_gemini_env_file_round_trip(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "auth.json"
    env_path = tmp_path / ".env"
    monkeypatch.setenv("ISTOTS_AUTH_CONFIG_PATH", str(config_path))

    resolved = gemini_auth.set_configured_gemini_env_file(env_path)

    assert resolved == env_path.resolve()
    assert gemini_auth.get_configured_gemini_env_file() == env_path.resolve()

    gemini_auth.clear_configured_gemini_env_file()

    assert gemini_auth.get_configured_gemini_env_file() is None


def test_set_gemini_api_key_uses_keyring(monkeypatch) -> None:
    state = _install_fake_keyring(monkeypatch)

    backend_name = gemini_auth.set_gemini_api_key("  secret-key  ")
    resolved_key, resolved_backend = gemini_auth.get_stored_gemini_api_key()

    assert backend_name.endswith("_FakeKeyringBackend")
    assert resolved_backend == backend_name
    assert resolved_key == "secret-key"
    assert state["value"] == "secret-key"


def test_delete_gemini_api_key_verifies_removal_and_reports_repeated_delete(monkeypatch, capsys) -> None:
    state = _install_fake_keyring(monkeypatch, stored_value="keyring-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "environment-secret")
    keyring = sys.modules["keyring"]
    get_password = Mock(wraps=keyring.get_password)
    delete_password = Mock(wraps=keyring.delete_password)
    monkeypatch.setattr(keyring, "get_password", get_password)
    monkeypatch.setattr(keyring, "delete_password", delete_password)

    assert cli.run(["auth", "gemini", "delete"]) == 0
    message = capsys.readouterr().out
    assert "deleted from keyring backend" in message
    assert "_FakeKeyringBackend" in message
    assert "secret" not in message
    assert state["value"] is None
    assert get_password.call_count == 2

    assert cli.run(["auth", "gemini", "delete"]) == 0
    message = capsys.readouterr().out
    assert "No Gemini API key" in message
    assert "deleted" not in message
    assert "secret" not in message
    delete_password.assert_called_once_with(
        gemini_auth.GEMINI_KEYRING_SERVICE, gemini_auth.GEMINI_KEYRING_USERNAME
    )


def test_delete_gemini_api_key_requires_keyring_access(monkeypatch, capsys, caplog) -> None:
    unavailable = Mock(side_effect=RuntimeError("backend exposed keyring-secret"))
    monkeypatch.setitem(sys.modules, "keyring", SimpleNamespace(get_keyring=unavailable))

    assert cli.run(["auth", "gemini", "delete"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usable keyring backend is not available" in caplog.text
    assert "keyring-secret" not in caplog.text + captured.err


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        ("lookup", "Could not check"),
        ("delete", "Could not delete"),
        ("verify", "Could not verify"),
        ("no-op", "still present"),
    ],
)
def test_delete_gemini_api_key_reports_keyring_failure_without_secrets(
    monkeypatch, capsys, caplog, failure: str, expected_error: str
) -> None:
    _install_fake_keyring(monkeypatch, stored_value="keyring-secret")
    keyring = sys.modules["keyring"]
    error = RuntimeError("backend exposed keyring-secret")
    reads = [
        error if failure == "lookup" else "keyring-secret",
        error if failure == "verify" else "keyring-secret",
    ]
    monkeypatch.setattr(keyring, "get_password", Mock(side_effect=reads))
    delete_password = Mock(side_effect=error if failure == "delete" else None)
    monkeypatch.setattr(keyring, "delete_password", delete_password)

    assert cli.run(["auth", "gemini", "delete"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_error in caplog.text
    assert "keyring-secret" not in caplog.text + captured.err
    assert delete_password.call_count == (0 if failure == "lookup" else 1)


def test_resolve_gemini_api_key_prefers_keyring_over_env_file_and_environment(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _install_fake_keyring(monkeypatch, stored_value="keyring-secret")
    config_path = tmp_path / "auth.json"
    env_path = tmp_path / ".env"
    env_path.write_text("GEMINI_API_KEY=env-file-secret\n", encoding="utf-8")
    monkeypatch.setenv("ISTOTS_AUTH_CONFIG_PATH", str(config_path))
    gemini_auth.set_configured_gemini_env_file(env_path)
    monkeypatch.setenv("GEMINI_API_KEY", "environment-secret")

    api_key, source = gemini_auth.resolve_gemini_api_key()

    assert api_key == "keyring-secret"
    assert source == "keyring"


def test_resolve_gemini_api_key_uses_env_file_before_environment(monkeypatch, tmp_path: Path) -> None:
    _install_fake_keyring(monkeypatch, stored_value=None)
    config_path = tmp_path / "auth.json"
    env_path = tmp_path / ".env"
    env_path.write_text("export GOOGLE_API_KEY='env-file-secret'\n", encoding="utf-8")
    monkeypatch.setenv("ISTOTS_AUTH_CONFIG_PATH", str(config_path))
    gemini_auth.set_configured_gemini_env_file(env_path)
    monkeypatch.setenv("GEMINI_API_KEY", "environment-secret")

    api_key, source = gemini_auth.resolve_gemini_api_key()

    assert api_key == "env-file-secret"
    assert source == f"env-file:{env_path.resolve()}"


def test_get_gemini_auth_status_reports_effective_source(monkeypatch, tmp_path: Path) -> None:
    _install_fake_keyring(monkeypatch, stored_value=None)
    config_path = tmp_path / "auth.json"
    env_path = tmp_path / ".env"
    env_path.write_text("GEMINI_API_KEY=env-file-secret\n", encoding="utf-8")
    monkeypatch.setenv("ISTOTS_AUTH_CONFIG_PATH", str(config_path))
    gemini_auth.set_configured_gemini_env_file(env_path)

    status = gemini_auth.get_gemini_auth_status()

    assert status.keyring_configured is False
    assert status.env_file_configured is True
    assert status.env_file_contains_key is True
    assert status.process_env_configured is False
    assert status.effective_source == f"env-file:{env_path.resolve()}"


def test_set_gemini_api_key_raises_without_usable_keyring(monkeypatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_keyring=lambda: SimpleNamespace(priority=0)),
    )

    with pytest.raises(RuntimeError, match="usable keyring backend is not available"):
        gemini_auth.set_gemini_api_key("secret-key")


def test_get_configured_gemini_env_file_rejects_malformed_auth_config(
    monkeypatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "auth.json"
    config_path.write_text("{bad json", encoding="utf-8")
    monkeypatch.setenv("ISTOTS_AUTH_CONFIG_PATH", str(config_path))

    with pytest.raises(GeminiAuthConfigError) as excinfo:
        gemini_auth.get_configured_gemini_env_file()

    message = str(excinfo.value)
    assert "invalid Gemini auth config" in message
    assert str(config_path) in message
    assert "Expecting property name enclosed in double quotes" not in message


def test_get_configured_gemini_env_file_rejects_non_object_auth_config(
    monkeypatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "auth.json"
    config_path.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("ISTOTS_AUTH_CONFIG_PATH", str(config_path))

    with pytest.raises(GeminiAuthConfigError, match="invalid Gemini auth config"):
        gemini_auth.get_configured_gemini_env_file()
