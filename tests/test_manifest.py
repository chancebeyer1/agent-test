"""The files a marketplace and a reader see: the plugin and marketplace manifests agree with each other
and with the code's own version, the license is there, and the README installs the plugin by the names
the marketplace uses."""

from __future__ import annotations

import json
import re
import unittest

from helpers import PLUGIN

from agenttest import version

MANIFEST = PLUGIN / ".claude-plugin" / "plugin.json"
MARKETPLACE = PLUGIN / ".claude-plugin" / "marketplace.json"
# Names Claude Code keeps for Anthropic's own marketplaces.
RESERVED = {"claude-code-marketplace", "claude-code-plugins", "claude-plugins-official", "anthropic-marketplace",
            "anthropic-plugins", "agent-skills", "life-sciences", "healthcare", "knowledge-work-plugins"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Manifests(unittest.TestCase):
    def setUp(self):
        self.plugin = load(MANIFEST)
        self.market = load(MARKETPLACE)

    def test_the_plugin_names_its_author_license_and_repository(self):
        p = self.plugin
        self.assertEqual(p["name"], "agent-test")
        self.assertRegex(p["version"], r"^\d+\.\d+\.\d+$")
        self.assertTrue(p["author"]["name"].strip())
        self.assertEqual(p["license"], "MIT")
        for key in ("homepage", "repository"):
            self.assertRegex(p[key], r"^https://github\.com/[\w.-]+/[\w.-]+$")
        self.assertRegex(p["author"]["url"], r"^https://")

    def test_the_code_reports_the_manifest_version(self):
        self.assertEqual(version.VERSION, self.plugin["version"])
        self.assertEqual(version.NAME, self.plugin["name"])

    def test_the_license_file_is_the_one_named(self):
        text = (PLUGIN / "LICENSE").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("MIT License"))
        self.assertIn(self.plugin["author"]["name"], text)

    def test_the_marketplace_lists_this_folder_as_the_plugin(self):
        m = self.market
        name = m["name"]
        self.assertRegex(name, r"^[a-z0-9][a-z0-9._-]*$")
        self.assertNotIn("..", name)
        self.assertNotIn(name, RESERVED)
        self.assertFalse(name.startswith(("anthropic-", "claudeai-")))
        self.assertTrue(m["owner"]["name"].strip())
        self.assertEqual(len(m["plugins"]), 1)
        entry = m["plugins"][0]
        self.assertEqual(entry["source"], "./")
        self.assertEqual(entry["name"], self.plugin["name"])
        self.assertEqual(entry["description"], self.plugin["description"])
        self.assertNotIn("version", entry, "plugin.json carries the version; two copies drift")

    def test_the_readme_installs_it_by_those_names(self):
        readme = (PLUGIN / "README.md").read_text(encoding="utf-8")
        repo = re.sub(r"^https://github\.com/", "", self.plugin["repository"])
        for line in (f"/plugin marketplace add {repo}",
                     f"/plugin install {self.plugin['name']}@{self.market['name']}",
                     f"/plugin install {self.plugin['name']} --marketplace {repo}",
                     f"git clone https://github.com/{repo}"):
            self.assertTrue(line in readme, f"the README has no {line!r}")


if __name__ == "__main__":
    unittest.main()
