import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { openIfcModel } from "./ifc.js";

test("opens a real IFC4 file and streams its geometry", async () => {
  const fixture = await readFile(new URL("../test/fixtures/minimal-building.ifc", import.meta.url));
  const { api, modelId } = await openIfcModel(fixture);
  try {
    const projects = api.GetLineIDsWithType(modelId, api.GetTypeCodeFromName("IFCPROJECT"));
    let meshes = 0;
    api.StreamAllMeshes(modelId, (mesh) => {
      meshes += mesh.geometries.size();
    });
    assert.equal(projects.size(), 1);
    assert.equal(meshes, 1);
  } finally {
    api.CloseModel(modelId);
  }
});

test("rejects non-IFC input before opening a model", async () => {
  await assert.rejects(() => openIfcModel(new TextEncoder().encode("not an IFC file")), /complete IFC STEP model/);
});
