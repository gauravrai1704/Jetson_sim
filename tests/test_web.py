"""The interactive calculator page loads and computes without JavaScript errors."""
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_web_ui_renders_without_errors():
    script = r"""
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage(); const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.goto('file://' + process.argv[1] + '/web/index.html#sizing');
  await p.waitForTimeout(300);
  const n = await p.locator('#tiers .card').count();
  await p.fill('#vs', '40'); await p.dispatchEvent('#vs', 'input');
  const v = await p.locator('#tiers .status').allInnerTexts();
  console.log(JSON.stringify({errs, n, v})); await b.close();
})();"""
    try:
        out = subprocess.check_output(["node", "-e", script, ROOT], cwd=ROOT, timeout=60, stderr=subprocess.STDOUT).decode()
    except subprocess.CalledProcessError as e:
        if b"Cannot find module" in e.output:
            pytest.skip("playwright not available")
        raise
    import json
    r = json.loads(out.strip().splitlines()[-1])
    assert r["errs"] == [] and r["n"] == 3 and len(r["v"]) == 3
