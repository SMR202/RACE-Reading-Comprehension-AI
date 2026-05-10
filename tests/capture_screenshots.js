const { chromium } = require("playwright");
const fs = require("fs");

const outDir = "report/screenshots";
fs.mkdirSync(outDir, { recursive: true });

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });
  await page.goto("http://localhost:8501", { waitUntil: "domcontentloaded" });
  await page.getByRole("heading", { name: "Article Input" }).waitFor({ timeout: 30000 });

  await page.getByRole("button", { name: "Load Random RACE Sample" }).click();
  await page.locator("textarea[aria-label='Reading Passage']").waitFor({ timeout: 30000 });
  await page.screenshot({ path: `${outDir}/01_article_input_loaded.png`, fullPage: true });

  await page.getByRole("button", { name: "Submit and Run Models" }).click();
  await page.getByText("Model Outputs").waitFor({ timeout: 120000 });
  await page.screenshot({ path: `${outDir}/02_article_input_outputs.png`, fullPage: true });

  await page.getByRole("tab", { name: "Quiz View" }).click();
  await page.getByText("Showing the original RACE answer choices.").waitFor({ timeout: 30000 });
  await page.screenshot({ path: `${outDir}/03_quiz_original_choices.png`, fullPage: true });

  await page.getByText("AI-generated distractors", { exact: true }).click();
  await page.getByText("Showing one correct answer plus Model B generated distractors.").waitFor({ timeout: 30000 });
  await page.screenshot({ path: `${outDir}/04_quiz_ai_distractors.png`, fullPage: true });

  await page.getByRole("button", { name: "Check Answer" }).click();
  await page.getByText(/Correct\.|Incorrect\./).waitFor({ timeout: 30000 });

  await page.getByRole("tab", { name: "Hints" }).click();
  for (let i = 0; i < 3; i += 1) {
    await page.getByRole("button", { name: "Reveal Hint" }).click();
    await page.getByText(`${i + 1} of 3 hints revealed`).waitFor({ timeout: 30000 });
  }
  await page.getByRole("button", { name: "Reveal Answer" }).waitFor({ timeout: 30000 });
  await page.getByRole("button", { name: "Reveal Answer" }).click();
  await page.screenshot({ path: `${outDir}/05_hint_panel_revealed.png`, fullPage: true });

  await page.getByRole("tab", { name: "Analytics" }).click();
  await page.getByRole("heading", { name: "Analytics Dashboard" }).waitFor({ timeout: 30000 });
  await page.screenshot({ path: `${outDir}/06_analytics_dashboard.png`, fullPage: true });

  await browser.close();
})();
