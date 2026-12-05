// Usage: node test_viewer.cjs /absolute/path/to/playwright /path/to/viewer.html /output
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const [dependency, file, output] = process.argv.slice(2);
const { chromium } = require(dependency);

(async () => {
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1410, height: 1040 } });
    const errors = [];
    const network = [];
    page.on("pageerror", e => errors.push(String(e)));
    page.on("request", r => { if (/^https?:/i.test(r.url())) network.push(r.url()); });
    await page.goto(pathToFileURL(file).href);
    assert.equal(await page.locator("canvas").count(), 1, "a 2GPU trace should draw");
    const id = await page.locator("#request option").nth(1).getAttribute("value");
    await page.locator("#request").selectOption(id);
    await page.locator("#width").selectOption("5");
    await page.locator("#deadline").selectOption("120");
    assert.ok((await page.locator("#views").innerText()).includes("verified ≤120 s"));
    await page.locator("#deadline").selectOption("30");
    assert.ok((await page.locator("#views").innerText()).includes("verified ≤30 s"));
    assert.equal(await page.locator("#details article").count(), 1);
    assert.ok((await page.locator("#position").innerText()).includes("Shared window"));
    await page.screenshot({ path: path.join(output, "browser_two.png"), fullPage: true });
    await page.locator("[data-mode=asis]").click();
    const first = await page.locator("#trace option").first().innerText();
    if (first.includes("no qualified example")) {
      assert.equal(await page.locator("canvas").count(), 0);
      assert.ok((await page.locator("#views").innerText()).includes("No matched"));
    } else {
      assert.equal(await page.locator("canvas").count(), 2);
    }
    if (process.env.PDV_EXPECT_PD_AND_PV) {
      assert.ok(!first.includes("no qualified example"), "PD/V needs the qualifying matched trace");
      await page.locator("#trace").selectOption("pv/d");
      assert.equal(await page.locator("canvas").count(), 2, "PV/D needs the qualifying matched trace");
      await page.locator("#trace").selectOption("p/dv");
      assert.equal(await page.locator("canvas").count(), 0, "P/DV should retain the no-evidence panel");
    }
    await page.locator("[data-mode=three]").click();
    const threeCount = await page.locator("#trace option").count();
    if (process.env.PDV_REQUIRE_THREE) assert.ok(threeCount, "a matched 3GPU trace is required");
    if (threeCount) {
      assert.equal(await page.locator("canvas").count(), 2);
      assert.equal(await page.locator("#layoutLabel").isVisible(), false);
      await page.screenshot({ path: path.join(output, "browser_three.png"), fullPage: true });
    }
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    console.log("Viewer controls passed with no page errors or external HTTP requests.");
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
