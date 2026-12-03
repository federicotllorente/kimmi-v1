"""Offline tests for ROADMAP_3 phase E: platform layer for launch/focus/clipboard.

Nothing is launched or focused; subprocess calls are mocked. Run from engine/:
    proj-env/bin/python -m unittest tests.test_platform_support -v
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

import platform_support  # noqa: E402
from platform_support import macos, other, windows  # noqa: E402
from tools import app_allowlist, launch_app as launch_mod  # noqa: E402


class MacLaunchTests(unittest.TestCase):
    def test_open_a_with_folder_or_url(self):
        self.assertEqual(
            macos.launch_argv(["open", "-a", "Visual Studio Code"], [], "/tmp/x"),
            ["open", "-a", "Visual Studio Code", "/tmp/x"],
        )
        self.assertEqual(macos.launch_argv(["open", "-a", "Cursor"], [], ""), ["open", "-a", "Cursor"])

    def test_chrome_profile_goes_after_args(self):
        argv = macos.launch_argv(
            ["open", "-a", "Google Chrome"], ["--profile-directory=Profile 1"], "https://example.com"
        )
        self.assertEqual(
            argv,
            ["open", "-na", "Google Chrome", "--args", "--profile-directory=Profile 1",
             "https://example.com"],
        )

    def test_profile_flags_dropped_for_safari(self):
        argv = macos.launch_argv(["open", "-a", "Safari"], ["--profile-directory=Profile 1"], "https://a.b")
        self.assertEqual(argv, ["open", "-a", "Safari", "https://a.b"])

    def test_plain_executable_override(self):
        self.assertEqual(macos.launch_argv(["/usr/local/bin/code"], [], "/tmp"), ["/usr/local/bin/code", "/tmp"])

    def test_first_installed_app_wins(self):
        installed = {"Firefox", "Safari"}
        with mock.patch.object(macos, "_app_installed", side_effect=lambda n: n in installed):
            self.assertEqual(macos.launch_command("browser"), ["open", "-a", "Firefox"])
            self.assertIsNone(macos.launch_command("vscode"))

    def test_override_app_name_or_bundle(self):
        with mock.patch.object(macos, "_app_installed", return_value=False):
            self.assertEqual(macos.launch_command("browser", "Arc"), ["open", "-a", "Arc"])
            self.assertEqual(
                macos.launch_command("vscode", "/Applications/VSCodium.app"),
                ["open", "-a", "/Applications/VSCodium.app"],
            )

    def test_every_app_has_mac_entries(self):
        self.assertEqual(set(macos.MAC_APPS), set(app_allowlist.APP_CATALOG))


class WindowsLaunchTests(unittest.TestCase):
    """The Windows lookup kept its order: override, PATH, install paths."""

    def test_override_then_path(self):
        self.assertEqual(windows.launch_command("vscode", r"C:\x\Code.exe"), [r"C:\x\Code.exe"])
        with mock.patch("shutil.which", side_effect=lambda n: r"C:\bin\chrome.exe" if n == "chrome" else None):
            self.assertEqual(windows.launch_command("browser"), [r"C:\bin\chrome.exe"])

    def test_terminal_falls_back_to_powershell(self):
        with mock.patch("shutil.which", return_value=None), mock.patch("os.path.isfile", return_value=False):
            self.assertEqual(windows.launch_command("terminal"), ["powershell"])

    def test_argv_is_base_flags_target(self):
        self.assertEqual(
            windows.launch_argv([r"C:\chrome.exe"], ["--profile-directory=Profile 1"], "https://a.b"),
            [r"C:\chrome.exe", "--profile-directory=Profile 1", "https://a.b"],
        )


class LaunchAppTests(unittest.TestCase):
    def test_env_override_reaches_the_platform_layer(self):
        seen = {}

        def fake_launch_command(app_id, custom=None):
            seen[app_id] = custom
            return ["fake"]

        with mock.patch.dict(os.environ, {"KIMMI_CURSOR_PATH": "/opt/cursor"}), \
                mock.patch.object(platform_support, "launch_command", fake_launch_command):
            app_allowlist.resolve_launch_command("cursor")
            app_allowlist.resolve_launch_command("vscode")
        self.assertEqual(seen["cursor"], "/opt/cursor")
        self.assertIsNone(seen.get("vscode"))

    def test_launch_builds_argv_through_the_layer(self):
        with mock.patch.object(launch_mod, "resolve_launch_command", return_value=["open", "-a", "Google Chrome"]), \
                mock.patch.object(platform_support, "launch_argv", wraps=macos.launch_argv) as argv_fn, \
                mock.patch.object(launch_mod.subprocess, "Popen") as popen:
            msg = launch_mod.launch_app("browser", "https://example.com", focus_after=False, profile="work")
        self.assertTrue(msg.startswith("Abriendo"))
        argv = popen.call_args.args[0]
        self.assertEqual(argv[:4], ["open", "-na", "Google Chrome", "--args"])
        self.assertEqual(argv[-1], "https://example.com")
        argv_fn.assert_called_once()


class MacFocusTests(unittest.TestCase):
    def setUp(self):
        self.app = SimpleNamespace(id="terminal", display_name="Terminal")

    def test_activates_the_first_running_app(self):
        calls = []

        def fake(script, *args):
            calls.append(args or (script,))
            if "is running" in script:
                return 0, "true" if args[0] == "com.apple.Terminal" else "false", ""
            return 0, "", ""

        with mock.patch.object(macos, "_osascript", side_effect=fake):
            self.assertEqual(macos.focus_window(self.app, ""), "Ventana enfocada: Terminal")
        self.assertIn('tell application id "com.apple.Terminal" to activate', calls[-1][0])

    def test_nothing_running(self):
        with mock.patch.object(macos, "_osascript", return_value=(0, "false", "")):
            self.assertTrue(macos.focus_window(self.app, "").startswith("No hay ventana"))

    def test_title_needs_accessibility(self):
        err = "execution error: osascript is not allowed assistive access. (-25211)"
        with mock.patch.object(macos, "_osascript", return_value=(1, "", err)):
            self.assertIn("Accesibilidad", macos.focus_window(self.app, "kimmi"))

    def test_title_is_passed_as_an_argument(self):
        with mock.patch.object(macos, "_osascript", return_value=(0, "kimmi — zsh", "")) as run:
            self.assertEqual(macos.focus_window(None, 'x" & quit & "'), "Ventana enfocada: kimmi — zsh")
        args = run.call_args.args
        self.assertEqual(args[1], 'x" & quit & "')  # never spliced into the script
        self.assertIn("com.google.Chrome", args[2:])


class RegistryTests(unittest.TestCase):
    def _names(self):
        from tools.registry import build_tools

        schema, handlers = build_tools(ENGINE_DIR, ENGINE_DIR, "m")
        return {e["function"]["name"] for e in schema}, set(handlers)

    def test_unsupported_tools_are_hidden(self):
        with mock.patch.object(platform_support, "UNSUPPORTED_TOOLS", other.UNSUPPORTED_TOOLS):
            names, handlers = self._names()
        self.assertNotIn("focus_window", names)
        self.assertNotIn("focus_window", handlers)
        self.assertIn("launch_app", names)

    def test_this_platform_keeps_the_desktop_tools(self):
        names, _ = self._names()
        expected = {"launch_app", "manage_clipboard", "focus_window"} - platform_support.UNSUPPORTED_TOOLS
        self.assertTrue(expected <= names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
