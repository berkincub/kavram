export function parseCsv(text) {
  const records = [];
  let row = [];
  let cell = "";
  let quoted = false;

  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted && character === '"' && text[index + 1] === '"') {
      cell += '"';
      index += 1;
    } else if (character === '"') {
      quoted = !quoted;
    } else if (!quoted && character === ",") {
      row.push(cell.trim());
      cell = "";
    } else if (!quoted && (character === "\n" || character === "\r")) {
      if (character === "\r" && text[index + 1] === "\n") index += 1;
      row.push(cell.trim());
      if (row.some((value) => value !== "")) records.push(row);
      row = [];
      cell = "";
    } else {
      cell += character;
    }
  }

  if (quoted) throw new Error("CSV contains an unclosed quoted field.");
  row.push(cell.trim());
  if (row.some((value) => value !== "")) records.push(row);
  if (records.length < 2) throw new Error("CSV needs a header and at least one data row.");

  const headers = records[0].map((header) => header.replace(/^\uFEFF/, ""));
  if (headers.some((header) => !header)) throw new Error("CSV has an empty column name.");
  if (new Set(headers).size !== headers.length) throw new Error("CSV column names must be unique.");

  const rows = records.slice(1).map((values, rowIndex) => {
    if (values.length !== headers.length) {
      throw new Error(`CSV row ${rowIndex + 2} has ${values.length} fields; expected ${headers.length}.`);
    }
    return Object.fromEntries(headers.map((header, index) => [header, values[index]]));
  });

  const timeColumn = headers.find((header) => /^(time|timestamp|date|datetime)$/i.test(header));
  if (!timeColumn) throw new Error("CSV must include a timestamp column.");
  const sensorColumns = headers.filter((header) => {
    if (header === timeColumn) return false;
    const values = rows.map((record) => record[header]).filter((value) => value !== "");
    return values.length > 0 && values.every((value) => Number.isFinite(Number(value)));
  });
  if (sensorColumns.length === 0) {
    throw new Error("CSV must include at least one numeric sensor column.");
  }

  return { headers, rows, timeColumn, sensorColumns };
}

export function analyzeRows(rows, sensorColumns) {
  const medians = new Map();
  const deviations = new Map();
  for (const column of sensorColumns) {
    const values = rows
      .map((row) => row[column])
      .filter((value) => value !== null && value !== undefined && String(value).trim() !== "")
      .map(Number)
      .filter(Number.isFinite);
    const sorted = [...values].sort((left, right) => left - right);
    const median = quantileMedian(sorted);
    const absoluteDeviations = values.map((value) => Math.abs(value - median)).sort((a, b) => a - b);
    medians.set(column, median);
    deviations.set(column, quantileMedian(absoluteDeviations));
  }

  const flagged = rows.map((row) => {
    const sensors = sensorColumns.filter((column) => {
      const rawValue = row[column];
      if (rawValue === null || rawValue === undefined || String(rawValue).trim() === "") return false;
      const value = Number(rawValue);
      const median = medians.get(column);
      const mad = deviations.get(column);
      const threshold = mad === 0 ? 0 : mad * 4.5;
      return Number.isFinite(value) && Math.abs(value - median) > threshold;
    });
    return { sensors, anomalous: sensors.length > 0 };
  });
  const anomalyRows = flagged.filter((result) => result.anomalous).length;

  return {
    flagged,
    anomalyRows,
    anomalyRate: rows.length ? (anomalyRows / rows.length) * 100 : 0,
    sensorCount: sensorColumns.length,
    falseAlarmRate: null,
    energySaved: null,
  };
}

function quantileMedian(sorted) {
  if (!sorted.length) return 0;
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}
