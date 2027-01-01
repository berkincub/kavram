import { IfcAPI } from "web-ifc";

export async function openIfcModel(buffer, wasmPath) {
  const api = new IfcAPI();
  if (wasmPath) api.SetWasmPath(wasmPath, true);
  await api.Init();

  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const header = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 4096)));
  const footer = new TextDecoder().decode(bytes.subarray(Math.max(0, bytes.length - 1024)));
  if (!header.trimStart().startsWith("ISO-10303-21;") || !header.includes("FILE_SCHEMA") || !footer.includes("END-ISO-10303-21;")) {
    throw new Error("This file is not a complete IFC STEP model.");
  }

  const modelId = api.OpenModel(bytes);
  if (modelId < 0) throw new Error("The IFC parser could not open this model.");
  try {
    const projects = api.GetLineIDsWithType(modelId, api.GetTypeCodeFromName("IFCPROJECT"));
    if (projects.size() === 0) throw new Error("The IFC file does not contain an IfcProject.");
    return { api, modelId };
  } catch (error) {
    api.CloseModel(modelId);
    throw error;
  }
}
