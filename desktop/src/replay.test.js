import test from "node:test";
import assert from "node:assert/strict";
import { analyzeRows, parseCsv } from "./replay.js";

test("parses quoted commas and CRLF records", () => {
  const parsed = parseCsv('Timestamp,"Chiller, west"\r\n2025-01-01T00:00:00Z,21.4\r\n');
  assert.equal(parsed.sensorColumns[0], "Chiller, west");
  assert.equal(parsed.rows[0]["Chiller, west"], "21.4");
});

test("rejects inconsistent rows and nonnumeric-only datasets", () => {
  assert.throws(() => parseCsv("time,value\nnow"), /expected 2/);
  assert.throws(() => parseCsv("time,note\nnow,ok"), /numeric sensor column/);
  assert.throws(() => parseCsv("value\n21"), /timestamp column/);
});

test("reports measurable anomalies without fabricating ground-truth metrics", () => {
  const rows = Array.from({ length: 21 }, (_, index) => ({
    supply_temp: String(index === 20 ? 33 : 21 + (index % 3) * 0.1),
  }));
  const result = analyzeRows(rows, ["supply_temp"]);
  assert.equal(result.flagged[20].anomalous, true);
  assert.ok(result.anomalyRows > 0);
  assert.equal(result.falseAlarmRate, null);
  assert.equal(result.energySaved, null);
});

test("ignores missing sensor readings instead of treating them as zero", () => {
  const rows = [{ supply_temp: "10" }, { supply_temp: "10" }, { supply_temp: "10" }, { supply_temp: "" }];
  const result = analyzeRows(rows, ["supply_temp"]);
  assert.equal(result.flagged[3].anomalous, false);
  assert.equal(result.anomalyRows, 0);
});
