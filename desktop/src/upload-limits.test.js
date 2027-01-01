import test from "node:test";
import assert from "node:assert/strict";
import { MAX_CSV_BYTES, MAX_IFC_BYTES, MAX_TTL_BYTES } from "./upload-limits.js";

test("upload limits are 100 MiB for IFC and 200 MiB for CSV", () => {
  assert.equal(MAX_IFC_BYTES, 100 * 1024 * 1024);
  assert.equal(MAX_CSV_BYTES, 200 * 1024 * 1024);
  assert.equal(MAX_TTL_BYTES, 10 * 1024 * 1024);
});
