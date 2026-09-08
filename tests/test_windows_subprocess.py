from __future__ import annotations

import os

import pytest

from istots import windows_subprocess


@pytest.mark.skipif(os.name != "nt", reason="Windows subprocess API required")
def test_hidden_windows_subprocess_kwargs_include_no_window_flags_on_windows() -> None:
    kwargs = windows_subprocess.hidden_windows_subprocess_kwargs(new_process_group=True)

    assert kwargs["creationflags"] & getattr(windows_subprocess.subprocess, "CREATE_NO_WINDOW", 0)
    assert kwargs["creationflags"] & getattr(
        windows_subprocess.subprocess,
        "CREATE_NEW_PROCESS_GROUP",
        0,
    )
    assert kwargs["startupinfo"].dwFlags & getattr(
        windows_subprocess.subprocess,
        "STARTF_USESHOWWINDOW",
        0,
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows subprocess API required")
def test_hidden_windows_subprocess_kwargs_omit_new_process_group_when_not_requested() -> None:
    kwargs = windows_subprocess.hidden_windows_subprocess_kwargs()

    assert kwargs["creationflags"] & getattr(windows_subprocess.subprocess, "CREATE_NO_WINDOW", 0)
    assert not (
        kwargs["creationflags"]
        & getattr(windows_subprocess.subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )


@pytest.mark.skipif(os.name == "nt", reason="Non-Windows behavior")
def test_hidden_windows_subprocess_kwargs_are_empty_on_other_platforms() -> None:
    assert windows_subprocess.hidden_windows_subprocess_kwargs() == {}
    assert windows_subprocess.hidden_windows_subprocess_kwargs(new_process_group=True) == {}
