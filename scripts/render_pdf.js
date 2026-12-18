// Render report/report.html -> report.pdf and slides/slides.html -> slides.pdf (+ PNG previews).
// Usage: python3 scripts/build_docs.py && node scripts/render_pdf.js
const { chromium } = require('playwright');
const path = require('path');
const root = path.resolve(__dirname, '..');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://' + root + '/report/report.html'); await p.waitForTimeout(300);
  await p.pdf({ path: root + '/report/report.pdf', preferCSSPageSize: true, printBackground: true });
  const s = await b.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 2 });
  await s.goto('file://' + root + '/slides/slides.html'); await s.waitForTimeout(300);
  await s.pdf({ path: root + '/slides/slides.pdf', preferCSSPageSize: true, printBackground: true });
  const n = await s.locator('.s').count();
  for (let i = 0; i < n; i++) await s.locator('.s').nth(i).screenshot({ path: `${root}/slides/slide_${i + 1}.png` });
  console.log(`report.pdf + slides.pdf (${n} slides) written`);
  await b.close();
})();
