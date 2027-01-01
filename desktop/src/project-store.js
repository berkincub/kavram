const DATABASE = "kavram-projects";
const STORE = "projects";

function openDatabase() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(new Error(`Could not open local project storage: ${request.error?.message}`));
  });
}

export async function saveProject(project) {
  const database = await openDatabase();
  try {
    await new Promise((resolve, reject) => {
      const transaction = database.transaction(STORE, "readwrite");
      transaction.objectStore(STORE).put(project);
      transaction.oncomplete = resolve;
      transaction.onerror = () => reject(new Error(`Could not save project locally: ${transaction.error?.message}`));
      transaction.onabort = () => reject(new Error(`Project save was aborted: ${transaction.error?.message}`));
    });
  } finally {
    database.close();
  }
}

export async function getProject(id) {
  const database = await openDatabase();
  try {
    return await new Promise((resolve, reject) => {
      const request = database.transaction(STORE, "readonly").objectStore(STORE).get(id);
      request.onsuccess = () => resolve(request.result || null);
      request.onerror = () => reject(new Error(`Could not reopen local project: ${request.error?.message}`));
    });
  } finally {
    database.close();
  }
}
