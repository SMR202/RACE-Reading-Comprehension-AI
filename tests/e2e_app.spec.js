const { test, expect } = require("@playwright/test");

test.setTimeout(180000);

test("full Streamlit app flow works", async ({ page }) => {
  await page.goto("http://localhost:8501", { waitUntil: "domcontentloaded" });

  await expect(page.getByRole("heading", { name: "Article Input" })).toBeVisible({ timeout: 30000 });

  await page.getByRole("button", { name: "Load Random RACE Sample" }).click();
  await expect(page.locator("textarea[aria-label='Reading Passage']")).not.toHaveValue("", { timeout: 30000 });
  await expect(page.getByLabel("Question")).not.toHaveValue("");
  await expect(page.getByLabel("Correct Answer")).not.toHaveValue("");

  await page.getByRole("button", { name: "Submit and Run Models" }).click();
  await expect(page.getByText("Model Outputs")).toBeVisible({ timeout: 90000 });
  await expect(page.getByText("available").first()).toBeVisible();
  await expect(page.getByText("trained").first()).toBeVisible();
  await expect(page.getByText("Model A option scores")).toBeVisible();
  await expect(page.getByText("Model A generated questions")).toBeVisible();

  await page.getByRole("tab", { name: "Quiz View" }).click();
  await expect(page.getByRole("heading", { name: "Quiz View" })).toBeVisible();
  await expect(page.getByText("Showing the original RACE answer choices.")).toBeVisible();
  await page.getByRole("radio").first().check();
  await page.getByRole("button", { name: "Check Answer" }).click();
  await expect(page.getByText(/Correct\.|Incorrect\./)).toBeVisible({ timeout: 30000 });

  await page.getByRole("tab", { name: "Hints" }).click();
  await expect(page.getByRole("heading", { name: "Hint Panel" })).toBeVisible();
  for (let i = 0; i < 3; i += 1) {
    await page.getByRole("button", { name: "Reveal Hint" }).click();
    await expect(page.getByText(`${i + 1} of 3 hints revealed`)).toBeVisible({ timeout: 30000 });
  }
  await expect(page.getByRole("button", { name: "Reveal Answer" })).toBeVisible({ timeout: 30000 });
  await page.getByRole("button", { name: "Reveal Answer" }).click();
  await expect(page.getByText("The correct answer is:")).toBeVisible();

  await page.getByRole("tab", { name: "Analytics" }).click();
  await expect(page.getByRole("heading", { name: "Analytics Dashboard" })).toBeVisible();
  await expect(page.getByText("Attempts", { exact: true })).toBeVisible();
  await expect(page.getByText("Inference Latency")).toBeVisible();
  await expect(page.getByRole("button", { name: "Export Session Log" })).toBeVisible();
});
