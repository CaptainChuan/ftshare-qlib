"""Adversarial self-tests for the release gate (all fixtures are synthetic)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile


SPEC = importlib.util.spec_from_file_location("public_release_gate", Path(__file__).with_name("public_release_gate.py"))
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


class GateTests(unittest.TestCase):
    def findings_for(self, name: str, text: str):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            findings, _, _ = GATE.audit_tree(Path(tmp))
            return {finding["kind"] for finding in findings}

    def test_arbitrary_windows_and_unc_paths_fail(self):
        path = "X" + ":/" + "/".join(("private", "workspace", "result.txt"))
        self.assertIn("absolute-windows-path", self.findings_for("case.txt", path))
        self.assertIn("absolute-unc-path", self.findings_for("case.txt", "\\" * 2 + "host" + "\\" + "private" + "\\" + "result.txt"))

    def test_arbitrary_posix_home_path_fails(self):
        self.assertIn("absolute-posix-path", self.findings_for("case.py", "value = '/" + "home/private/value.json'"))

    def test_internal_directory_fails(self):
        self.assertIn("internal-path-or-endpoint", self.findings_for("case.txt", "".join(("项目", "管理"))))

    def test_common_tokens_do_not_depend_on_ftshare_environment(self):
        token = "ghp_" + "A1" * 18
        self.assertIn("github-token", self.findings_for("case.txt", token))
        other = "npm_" + "B2" * 18
        self.assertIn("other-common-token", self.findings_for("case.txt", other))

    def test_bare_secret_assignment_fails(self):
        self.assertIn("generic-secret", self.findings_for("example.txt", "api_key=" + "Z9" * 20))

    def test_invite_location_and_disclosure_both_fail(self):
        url = "https://ftai.chat/" + "invite?" + "referral=" + "SYNTHETICONLY"
        self.assertIn("personal-invite-location", self.findings_for("docs/other.md", url))
        self.assertIn("personal-invite-disclosure", self.findings_for("README.md", url))

    def test_existing_document_disclosure_shape_passes(self):
        url = "https://ftai.chat/" + "invite?" + "referral=" + "SYNTHETICONLY"
        text = f"CaptainChuan's personal invitation link: {url} — unofficial; benefits follow FTShare official rules in effect at the time."
        self.assertFalse(self.findings_for("README.md", text))

    def test_synthetic_placeholder_does_not_hide_arbitrary_secrets(self):
        self.assertFalse(self.findings_for("test_placeholder.py", "password = 'super-secret-token'"))
        self.assertIn("generic-secret", self.findings_for("test_real.py", "password = '" + "Q8" * 20 + "'"))

    def test_generated_market_data_fails(self):
        self.assertIn("forbidden-data-artifact", self.findings_for("observations.parquet", "not binary data"))

    def test_private_environment_is_not_a_public_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / ".venv-private" / "lib.py"
            target.parent.mkdir(parents=True)
            target.write_text("X" + ":/private/path", encoding="utf-8")
            findings, scanned, _ = GATE.audit_tree(Path(tmp))
            self.assertFalse(findings)
            self.assertEqual(scanned, 0)

    def test_workflow_requires_sha_and_forbids_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            workflow = Path(tmp) / ".github" / "workflows" / "test.yml"
            workflow.parent.mkdir(parents=True)
            workflow.write_text("permissions:\n  contents: write\nsteps:\n  - uses: owner/action@v1\n", encoding="utf-8")
            kinds = {entry["kind"] for entry in GATE.workflow_checks(Path(tmp))}
            self.assertEqual(kinds, {"workflow-minimal-permissions", "workflow-unpinned-action"})

    def test_short_named_environment_and_pyvenv_are_not_packaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "tools" / "m" / "pyvenv.cfg"
            module = config.parent / "Lib" / "local.py"
            module.parent.mkdir(parents=True)
            config.write_text("home = interpreter", encoding="utf-8")
            module.write_text("X" + ":/private/path", encoding="utf-8")
            wheel = Path(tmp) / "out" / "example.whl"
            wheel.parent.mkdir()
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("tools/m/pyvenv.cfg", "home = interpreter")
            findings, _, _ = GATE.audit_tree(Path(tmp))
            artifact_findings, _ = GATE.artifact_outputs(Path(tmp), wheel.parent)
            self.assertFalse(findings)
            self.assertIn("wheel-local-runtime", {entry["kind"] for entry in artifact_findings})


if __name__ == "__main__":
    unittest.main(verbosity=2)
