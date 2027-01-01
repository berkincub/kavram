import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { invoke } from "@tauri-apps/api/core";
import { getProject, saveProject } from "./project-store.js";
import { analyzeRows, parseCsv } from "./replay.js";
import { MAX_CSV_BYTES, MAX_IFC_BYTES, MAX_TTL_BYTES } from "./upload-limits.js";
import brandLogo from "./brand.svg";
import "./style.css";

const $ = (selector) => document.querySelector(selector);
const translations = {
  en: {
    tagline: "Building data, presented clearly.",
    hero: "Review building models and fault data.",
    intro: "Load an IFC model and an FDD dataset. Kavram processes the recorded time series and presents statistical findings.",
    demo: "Open sample project",
    labDemo: "Start lab simulation",
    demoHint: "A sample building model and synthetic fault time series.",
    own: "Use your own files",
    ownHint: "IFC model + telemetry CSV. Brick TTL is optional.",
    ifc: "Building model (.ifc)",
    csv: "Fault dataset (.csv)",
    ttl: "Brick semantics (.ttl, optional)",
    start: "Create project",
    recent: "Recent projects",
    none: "No recent projects.",
    project: "PROJECT",
    match: "Equipment mapping",
    auto: "Suggest matches",
    manual: "Manual mapping",
    simulate: "Process dataset",
    back: "Home",
    step: "STEP",
    running: "Processing the dataset",
    projectLabel: "LOCAL BUILDING ANALYSIS",
    localProject: "LOCAL PROJECT",
    fileLimits: "IFC 100 MB · CSV 200 MB · TTL 10 MB",
    chooseFile: "Choose file",
    browse: "Browse",
    modelView: "MODEL VIEW",
    orbitHint: "DRAG TO ORBIT · SCROLL TO ZOOM",
    equipment: "Equipment",
    faultFocus: "Fault focus",
    buildingModel: "Building model",
    modelStats: "{spaces} spaces · {parts} rendered parts",
    ifcRenderFailed: "IFC could not be rendered",
    mappingIntro: "Review suggested sensor-to-equipment links before replay.",
    brickLoaded: "Brick labels loaded. Review suggested sensor-to-equipment links before replay.",
    matched: "MATCHED",
    unmapped: "UNMAPPED",
    selectEquipment: "Select equipment",
    doneEditing: "Done editing",
    safeReplay: "LOCAL · OFFLINE · FINITE PROCESSING",
    simulationTitle: "Processing in progress",
    simulationNote: "Processing stops at the final row. No looping or generated readings.",
    dataset: "DATASET",
    currentRow: "CURRENT ROW",
    readingCount: "READINGS",
    waiting: "Waiting…",
    waitingPlayback: "WAITING FOR PLAYBACK",
    nominal: "NOMINAL READING",
    faultSignal: "FAULT SIGNAL",
    finishReplay: "Finish replay now",
    startLabel: "START",
    datasetEnd: "DATASET END",
    finiteNoActuation: "FINITE PROCESSING · NO ACTUATION",
    datasetComplete: "DATASET PROCESSING COMPLETE",
    processedReadings: "readings processed",
    resultScope: "WHAT THE DATA SUPPORTS",
    evidence: "Evidence, not guesses.",
    anomalyFinding: "rows contain outlier readings",
    anomalyMethod: "Robust median/MAD screening flags unusual values for operator review. This is a screening signal, not a diagnosis.",
    rowsOfDataset: "of {count} dataset rows",
    anomalyRateDetail: "rows with at least one anomaly signal",
    timeSpanDetail: "first to last recorded timestamp",
    groundTruthNote: "No labeled ground truth was supplied, so precision and false alarms cannot be calculated.",
    energyNote: "Energy avoided requires a validated counterfactual and is not inferred from these readings.",
    localNarrator: "OPTIONAL LOCAL SUMMARY",
    narratorTitle: "Summary",
    narratorText: "Generate a concise summary with a local Ollama installation. No hosted model is contacted.",
    narratorInstall: "Ollama and the model must be installed separately.",
    openProject: "Open project",
    replayComplete: "COMPUTED LOCALLY · NO PHYSICAL CONTROL",
    results: "Analysis results",
    detected: "Anomalous readings",
    rate: "Anomaly rate",
    sensors: "Sensors monitored",
    duration: "Dataset span",
    unknown: "Not measured",
    falseAlarm: "False alarm rate",
    savings: "Energy saved",
    recap: "Generate local summary",
    restart: "Run again",
    newProject: "New project",
    loading: "Loading IFC geometry…",
    demoModel: "Kavram sample building",
    demoDataset: "Synthetic dataset · 10-hour time series",
    labTitle: "Live laboratory simulation",
    labDescription: "Simulated MQTT telemetry is analyzed by Kavram's inference engine.",
    labSafe: "SIMULATION ONLY · SAFE MODE ON · NO PHYSICAL CONTROL",
    labConnecting: "Starting local runtime…",
    labStop: "Stop simulation",
    labStatus: "RUNTIME STATUS",
    labBroker: "MQTT broker",
    labInference: "Inference engine",
    labSimulator: "Scenario simulator",
    labReadings: "READINGS RECEIVED",
    labAlerts: "ENGINEERING ALERTS",
    labNoAlerts: "Waiting for an alert.",
    labNode: "Node",
    labScore: "Anomaly score",
    labSeverity: "Severity",
    labExplain: "Explain with Ollama",
    labExplainLoading: "Preparing local explanation…",
    labExplanation: "Operator explanation",
    labUnavailable: "Local runtime is unavailable. Check the lab-service log.",
    labConnectionLost: "Connection to the local runtime was lost.",
    demoStats: "6 rooms · 2 floors · 4 equipment points",
    modeDemo: "DEMO DATA",
    modeFiles: "YOUR FILES",
    offline: "Your files remain on this computer.",
    localMode: "LOCAL SIMULATION",
    speed: "Replay speed",
    language: "Language",
    theme: "Toggle color theme",
    themeLight: "Light",
    themeDark: "Dark",
    allRights: "All rights reserved",
    loadErrorModel: "Select an IFC model and a telemetry CSV.",
    invalidModel: "The building model must be an .ifc file.",
    invalidDataset: "The telemetry dataset must be a .csv file.",
    modelTooLarge: "The IFC model exceeds the 100 MB limit.",
    datasetTooLarge: "The telemetry CSV exceeds the 200 MB limit.",
    semanticsTooLarge: "The Brick TTL file exceeds the 10 MB limit.",
    readingsTooLarge: "CSV is limited to 1,000,000 sensor readings. Select a smaller time range or fewer sensors.",
    fileError: "Could not read the selected files.",
    localModelCheck: "Checking local Ollama…",
    summaryError: "Local Ollama is unavailable.",
    installModel: "Install Ollama and the qwen2.5:7b model separately, then retry. Nothing was sent to a hosted service.",
  },
  tr: {
    tagline: "Bina verilerini anlaşılır biçimde sunar.",
    hero: "Bina modelini ve arıza verisini inceleyin.",
    intro: "IFC modelini ve FDD veri setini yükleyin. Kavram, zaman serisi kayıtlarını işler ve istatistiksel bulguları sunar.",
    demo: "Örnek projeyi aç",
    labDemo: "Laboratuvar simülasyonunu başlat",
    demoHint: "Örnek bina modeli ve sentetik arıza zaman serisi.",
    own: "Kendi dosyalarınızı kullanın",
    ownHint: "IFC modeli + telemetri CSV. Brick TTL isteğe bağlıdır.",
    ifc: "Bina modeli (.ifc)",
    csv: "Arıza veri seti (.csv)",
    ttl: "Brick semantiği (.ttl, isteğe bağlı)",
    start: "Proje oluştur",
    recent: "Son projeler",
    none: "Son kullanılan proje yok.",
    project: "PROJE",
    match: "Ekipman eşleştirme",
    auto: "Eşleştirme öner",
    manual: "Elle eşleştir",
    simulate: "Veri setini işle",
    back: "Ana sayfa",
    step: "ADIM",
    running: "Veri seti işleniyor",
    projectLabel: "YEREL BİNA ANALİZİ",
    localProject: "YEREL PROJE",
    fileLimits: "IFC 100 MB · CSV 200 MB · TTL 10 MB",
    chooseFile: "Dosya seçin",
    browse: "Göz at",
    modelView: "MODEL GÖRÜNÜMÜ",
    orbitHint: "DÖNDÜRMEK İÇİN SÜRÜKLEYİN · YAKINLAŞTIRMAK İÇİN KAYDIRIN",
    equipment: "Ekipman",
    faultFocus: "Arıza odağı",
    buildingModel: "Bina modeli",
    modelStats: "{spaces} mekân · {parts} görüntülenen parça",
    ifcRenderFailed: "IFC görüntülenemedi",
    mappingIntro: "Oynatmadan önce sensör-ekipman eşleştirmelerini gözden geçirin.",
    brickLoaded: "Brick etiketleri yüklendi. Sensör-ekipman eşleştirmelerini gözden geçirin.",
    matched: "EŞLEŞTİ",
    unmapped: "EŞLEŞMEDİ",
    selectEquipment: "Ekipman seçin",
    doneEditing: "Düzenlemeyi bitir",
    safeReplay: "YEREL · ÇEVRİMDIŞI · SONLU İŞLEME",
    simulationTitle: "İşlem sürüyor",
    simulationNote: "İşlem son satırda durur. Döngü veya üretilmiş okuma yoktur.",
    dataset: "VERİ SETİ",
    currentRow: "GEÇERLİ SATIR",
    readingCount: "OKUMALAR",
    waiting: "Bekliyor…",
    waitingPlayback: "OYNATIM BEKLENİYOR",
    nominal: "NORMAL OKUMA",
    faultSignal: "ARIZA SİNYALİ",
    finishReplay: "Oynatımı şimdi bitir",
    startLabel: "BAŞLANGIÇ",
    datasetEnd: "VERİ SETİ SONU",
    finiteNoActuation: "SONLU İŞLEME · AKTÜASYON YOK",
    datasetComplete: "VERİ SETİ İŞLEME TAMAMLANDI",
    processedReadings: "okuma işlendi",
    resultScope: "VERİNİN DESTEKLEDİĞİ BULGULAR",
    evidence: "Tahmin değil, kanıt.",
    anomalyFinding: "satırda aykırı okumalar var",
    anomalyMethod: "Medyan/MAD taraması, inceleme için olağandışı değerleri işaretler. Bu bir tarama sinyalidir, arıza teşhisi değildir.",
    rowsOfDataset: "{count} veri seti satırının",
    anomalyRateDetail: "en az bir anomali sinyali olan satırlar",
    timeSpanDetail: "ilk ve son kayıtlı zaman damgası",
    groundTruthNote: "Etiketli referans veri olmadığından kesinlik ve yanlış alarm oranı hesaplanamaz.",
    energyNote: "Önlenen enerji, doğrulanmış karşı-olgusal model gerektirir; bu okumalardan çıkarılamaz.",
    localNarrator: "İSTEĞE BAĞLI YEREL ÖZET",
    narratorTitle: "Özet",
    narratorText: "Yerel Ollama kurulumu ile kısa bir sonuç özeti oluşturun. Sunucu tabanlı modele bağlanılmaz.",
    narratorInstall: "Ollama ve model ayrıca kurulmalıdır.",
    openProject: "Projeyi aç",
    replayComplete: "YEREL HESAPLAMA · FİZİKSEL KONTROL YOK",
    results: "Analiz sonuçları",
    detected: "Anormal okumalar",
    rate: "Anomali oranı",
    sensors: "İzlenen sensörler",
    duration: "Veri aralığı",
    unknown: "Ölçülmedi",
    falseAlarm: "Yanlış alarm oranı",
    savings: "Enerji tasarrufu",
    recap: "Yerel özet oluştur",
    restart: "Yeniden çalıştır",
    newProject: "Yeni proje",
    loading: "IFC geometrisi yükleniyor…",
    demoModel: "Kavram örnek binası",
    demoDataset: "Sentetik veri seti · 10 saatlik zaman serisi",
    labTitle: "Canlı laboratuvar simülasyonu",
    labDescription: "Simüle edilmiş MQTT telemetrisi Kavram çıkarım motorunda analiz edilir.",
    labSafe: "YALNIZCA SİMÜLASYON · GÜVENLİ MOD AÇIK · FİZİKSEL KONTROL YOK",
    labConnecting: "Yerel çalışma zamanı başlatılıyor…",
    labStop: "Simülasyonu durdur",
    labStatus: "ÇALIŞMA DURUMU",
    labBroker: "MQTT aracısı",
    labInference: "Çıkarım motoru",
    labSimulator: "Senaryo simülatörü",
    labReadings: "ALINAN OKUMA",
    labAlerts: "MÜHENDİSLİK UYARILARI",
    labNoAlerts: "Uyarı bekleniyor.",
    labNode: "Düğüm",
    labScore: "Anomali skoru",
    labSeverity: "Önem derecesi",
    labExplain: "Ollama ile açıkla",
    labExplainLoading: "Yerel açıklama hazırlanıyor…",
    labExplanation: "Operatör açıklaması",
    labUnavailable: "Yerel çalışma zamanı kullanılamıyor. Lab hizmeti günlüğünü inceleyin.",
    labConnectionLost: "Yerel çalışma zamanı bağlantısı kesildi.",
    demoStats: "6 oda · 2 kat · 4 ekipman noktası",
    modeDemo: "DEMO VERİSİ",
    modeFiles: "KENDİ DOSYALARINIZ",
    offline: "Dosyalarınız bu bilgisayarda kalır.",
    localMode: "YEREL SİMÜLASYON",
    speed: "İşleme hızı",
    language: "Dil",
    theme: "Renk temasını değiştir",
    themeLight: "Açık",
    themeDark: "Koyu",
    allRights: "Tüm hakları saklıdır",
    loadErrorModel: "Bir IFC modeli ve telemetri CSV dosyası seçin.",
    invalidModel: "Bina modeli .ifc biçiminde olmalıdır.",
    invalidDataset: "Telemetri veri seti .csv biçiminde olmalıdır.",
    modelTooLarge: "IFC modeli 100 MB sınırını aşıyor.",
    datasetTooLarge: "Telemetri CSV dosyası 200 MB sınırını aşıyor.",
    semanticsTooLarge: "Brick TTL dosyası 10 MB sınırını aşıyor.",
    readingsTooLarge: "CSV en fazla 1.000.000 sensör okuması içerebilir. Daha kısa zaman aralığı veya daha az sensör seçin.",
    fileError: "Seçilen dosyalar okunamadı.",
    localModelCheck: "Yerel Ollama denetleniyor…",
    summaryError: "Yerel Ollama kullanılamıyor.",
    installModel: "Ollama ve qwen2.5:7b modelini ayrıca kurup yeniden deneyin. Veriler barındırılan bir hizmete gönderilmedi.",
  },
  de: {
    tagline: "Gebäudedaten klar dargestellt.",
    hero: "Gebäudemodelle und Fehlerdaten prüfen.",
    intro: "IFC-Modell und FDD-Datensatz laden. Kavram verarbeitet die Zeitreihendaten und zeigt statistische Ergebnisse.",
    demo: "Beispielprojekt öffnen",
    labDemo: "Laborsimulation starten",
    demoHint: "Beispielmodell und synthetische Fehlerzeitreihe.",
    own: "Eigene Dateien verwenden",
    ownHint: "IFC-Modell + Telemetrie-CSV. Brick-TTL optional.",
    ifc: "Gebäudemodell (.ifc)",
    csv: "Fehlerdatensatz (.csv)",
    ttl: "Brick-Semantik (.ttl, optional)",
    start: "Projekt erstellen",
    recent: "Zuletzt verwendete Projekte",
    none: "Keine zuletzt verwendeten Projekte.",
    project: "PROJEKT",
    match: "Anlagenzuordnung",
    auto: "Zuordnung vorschlagen",
    manual: "Manuelle Zuordnung",
    simulate: "Datensatz verarbeiten",
    back: "Startseite",
    step: "SCHRITT",
    running: "Datensatz wird verarbeitet",
    projectLabel: "LOKALE GEBÄUDEANALYSE",
    localProject: "LOKALES PROJEKT",
    fileLimits: "IFC 100 MB · CSV 200 MB · TTL 10 MB",
    chooseFile: "Datei auswählen",
    browse: "Durchsuchen",
    modelView: "MODELLANSICHT",
    orbitHint: "ZIEHEN ZUM DREHEN · SCROLLEN ZUM ZOOMEN",
    equipment: "Anlage",
    faultFocus: "Fehlerfokus",
    buildingModel: "Gebäudemodell",
    modelStats: "{spaces} Räume · {parts} dargestellte Bauteile",
    ifcRenderFailed: "IFC konnte nicht dargestellt werden",
    mappingIntro: "Vorgeschlagene Sensor-Anlagen-Zuordnungen vor der Verarbeitung prüfen.",
    brickLoaded: "Brick-Bezeichnungen geladen. Sensor-Anlagen-Zuordnungen prüfen.",
    matched: "ZUGEORDNET",
    unmapped: "NICHT ZUGEORDNET",
    selectEquipment: "Anlage auswählen",
    doneEditing: "Bearbeitung abschließen",
    safeReplay: "LOKAL · OFFLINE · BEGRENZTE VERARBEITUNG",
    simulationTitle: "Verarbeitung läuft",
    simulationNote: "Die Verarbeitung endet beim letzten Datensatz. Keine Schleife, keine erzeugten Messwerte.",
    dataset: "DATENSATZ",
    currentRow: "AKTUELLER DATENSATZ",
    readingCount: "MESSWERTE",
    waiting: "Warten…",
    waitingPlayback: "WARTET AUF VERARBEITUNG",
    nominal: "UNAUFFÄLLIGER MESSWERT",
    faultSignal: "AUFFÄLLIGER MESSWERT",
    finishReplay: "Verarbeitung jetzt beenden",
    startLabel: "START",
    datasetEnd: "DATENSATZENDE",
    finiteNoActuation: "BEGRENZTE VERARBEITUNG · KEINE STEUERUNG",
    datasetComplete: "DATENSATZVERARBEITUNG ABGESCHLOSSEN",
    processedReadings: "Messwerte verarbeitet",
    resultScope: "DURCH DATEN BELEGTE ERGEBNISSE",
    evidence: "Messwerte statt Vermutungen.",
    anomalyFinding: "Zeilen mit auffälligen Messwerten",
    anomalyMethod: "Die Median/MAD-Auswertung markiert ungewöhnliche Werte zur Prüfung. Sie ist ein Prüfsignal, keine Diagnose.",
    rowsOfDataset: "von {count} Datensatzzeilen",
    anomalyRateDetail: "Zeilen mit mindestens einem Anomaliesignal",
    timeSpanDetail: "erster bis letzter Zeitstempel",
    groundTruthNote: "Ohne gelabelte Referenzdaten lassen sich Präzision und Fehlalarmrate nicht berechnen.",
    energyNote: "Energieeinsparungen erfordern ein validiertes Gegenfaktum und werden aus diesen Messwerten nicht abgeleitet.",
    localNarrator: "OPTIONALE LOKALE ZUSAMMENFASSUNG",
    narratorTitle: "Zusammenfassung",
    narratorText: "Mit einer lokalen Ollama-Installation eine kurze Zusammenfassung erstellen. Es wird kein gehostetes Modell kontaktiert.",
    narratorInstall: "Ollama und das Modell müssen separat installiert werden.",
    openProject: "Projekt öffnen",
    replayComplete: "LOKAL BERECHNET · KEINE ANLAGENSTEUERUNG",
    results: "Analyseergebnisse",
    detected: "Auffällige Messwerte",
    rate: "Anomalierate",
    sensors: "Überwachte Sensoren",
    duration: "Datensatzzeitraum",
    unknown: "Nicht gemessen",
    falseAlarm: "Fehlalarmrate",
    savings: "Energieeinsparung",
    recap: "Lokale Zusammenfassung erstellen",
    restart: "Erneut ausführen",
    newProject: "Neues Projekt",
    loading: "IFC-Geometrie wird geladen…",
    demoModel: "Kavram-Beispielgebäude",
    demoDataset: "Synthetischer Datensatz · 10-Stunden-Zeitreihe",
    labTitle: "Live-Laborsimulation",
    labDescription: "Simulierte MQTT-Telemetrie wird von Kavrams Inferenzmodul analysiert.",
    labSafe: "NUR SIMULATION · SICHERER MODUS AKTIV · KEINE ANLAGENSTEUERUNG",
    labConnecting: "Lokale Laufzeit wird gestartet…",
    labStop: "Simulation beenden",
    labStatus: "LAUFZEITSTATUS",
    labBroker: "MQTT-Broker",
    labInference: "Inferenzmodul",
    labSimulator: "Szenariosimulator",
    labReadings: "EMPFANGENE MESSWERTE",
    labAlerts: "TECHNISCHE MELDUNGEN",
    labNoAlerts: "Warten auf eine Meldung.",
    labNode: "Knoten",
    labScore: "Anomaliewert",
    labSeverity: "Schweregrad",
    labExplain: "Mit Ollama erklären",
    labExplainLoading: "Lokale Erklärung wird erstellt…",
    labExplanation: "Erläuterung für den Betrieb",
    labUnavailable: "Lokale Laufzeit nicht verfügbar. Lab-Serviceprotokoll prüfen.",
    labConnectionLost: "Verbindung zur lokalen Laufzeit unterbrochen.",
    demoStats: "6 Räume · 2 Etagen · 4 Anlagenpunkte",
    modeDemo: "BEISPIELDATEN",
    modeFiles: "EIGENE DATEIEN",
    offline: "Dateien bleiben auf diesem Computer.",
    localMode: "LOKALE ANALYSE",
    speed: "Verarbeitungsgeschwindigkeit",
    language: "Sprache",
    theme: "Farbschema wechseln",
    themeLight: "Hell",
    themeDark: "Dunkel",
    allRights: "Alle Rechte vorbehalten",
    loadErrorModel: "IFC-Modell und Telemetrie-CSV auswählen.",
    invalidModel: "Das Gebäudemodell muss eine .ifc-Datei sein.",
    invalidDataset: "Der Telemetrie-Datensatz muss eine .csv-Datei sein.",
    modelTooLarge: "Das IFC-Modell überschreitet die Grenze von 100 MB.",
    datasetTooLarge: "Die Telemetrie-CSV überschreitet die Grenze von 200 MB.",
    semanticsTooLarge: "Die Brick-TTL-Datei überschreitet die Grenze von 10 MB.",
    readingsTooLarge: "CSV ist auf 1.000.000 Sensormesswerte begrenzt. Kleineren Zeitraum oder weniger Sensoren auswählen.",
    fileError: "Die ausgewählten Dateien konnten nicht gelesen werden.",
    localModelCheck: "Lokales Ollama wird geprüft…",
    summaryError: "Lokales Ollama ist nicht verfügbar.",
    installModel: "Ollama und das Modell qwen2.5:7b separat installieren und erneut versuchen. Es wurden keine Daten an einen gehosteten Dienst gesendet.",
  },
};

let language = ["en", "tr", "de"].includes(localStorage.getItem("kavram-language"))
  ? localStorage.getItem("kavram-language")
  : "en";
let theme = ["light", "dark"].includes(localStorage.getItem("kavram-theme"))
  ? localStorage.getItem("kavram-theme")
  : "light";
let project = null;
let viewer = null;
let replayTimer = null;
let currentSpeed = 4;
let currentView = "home";
let labState = null;

document.documentElement.dataset.theme = theme;

function t(key) {
  return translations[language][key] || translations.en[key] || key;
}

function projectDisplayName() {
  return project.mode === "demo" ? t("demoModel") : project.name;
}

function datasetDisplayName() {
  return project.mode === "demo" ? t("demoDataset") : project.datasetName;
}

function renderHome() {
  currentView = "home";
  document.documentElement.lang = language;
  stopReplay();
  disposeViewer();
  project = null;
  $("#app").innerHTML = `
    <div class="shell home-shell">
      <header class="topbar">
        <a class="brand" href="#" aria-label="Kavram"><img src="${brandLogo}" alt="" /><span>KAVRAM</span></a>
        ${headerPreferences()}
      </header>
      <main class="home-main">
        <div class="start-grid">
          <button class="start-card demo-card" id="demo-start">
            <span class="card-title">${t("labDemo")}</span><span class="card-arrow">→</span>
          </button>
          <button class="start-card upload-card" id="open-upload">
            <span class="card-title">${t("own")}</span><span class="card-arrow">→</span>
          </button>
        </div>
        <section class="upload-panel hidden" id="upload-panel">
          <div class="panel-heading"><div><span class="eyebrow">${t("localProject")}</span><h2>${t("own")}</h2></div><button class="icon-button" id="close-upload" aria-label="Close">×</button></div>
          <div class="file-grid">
            ${filePicker("ifc", t("ifc"), ".ifc", "model")}
            ${filePicker("csv", t("csv"), ".csv,text/csv", "dataset")}
            ${filePicker("ttl", t("ttl"), ".ttl,text/plain", "semantics")}
          </div>
          <div class="form-footer"><span class="file-note">${t("offline")} · ${t("fileLimits")}</span><button class="primary-button" id="create-project">${t("start")} <span>→</span></button></div>
          <p class="error-message hidden" id="upload-error" role="alert"></p>
        </section>
        <section class="recent-section"><div class="section-label">${t("recent")}</div><div class="recent-empty"><span class="recent-mark">K</span><span>${t("none")}</span></div></section>
      </main>
      <footer class="home-footer"><span>© 2027 berkincub · ${t("allRights")}</span><span>IFC · FDD</span></footer>
    </div>`;
  bindHeaderPreferences(renderHome);
  $("#demo-start").onclick = startDemo;
  $("#open-upload").onclick = () => $("#upload-panel").classList.remove("hidden");
  $("#close-upload").onclick = () => $("#upload-panel").classList.add("hidden");
  $("#create-project").onclick = loadLocalProject;
  restoreRecentProjects();
}

function headerPreferences(onLanguageChange) {
  return `<div class="topbar-right"><label class="visually-hidden" for="language">${t("language")}</label><select class="preference-select" id="language" aria-label="${t("language")}"><option value="en" ${language === "en" ? "selected" : ""}>EN</option><option value="tr" ${language === "tr" ? "selected" : ""}>TR</option><option value="de" ${language === "de" ? "selected" : ""}>DE</option></select><button class="theme-toggle" id="theme-toggle" type="button" aria-label="${t("theme")}" title="${t("theme")}">${theme === "light" ? "◐" : "◑"}</button></div>`;
}

function bindHeaderPreferences(onLanguageChange) {
  $("#language").onchange = (event) => {
    language = event.target.value;
    localStorage.setItem("kavram-language", language);
    onLanguageChange();
  };
  $("#theme-toggle").onclick = () => {
    theme = theme === "light" ? "dark" : "light";
    localStorage.setItem("kavram-theme", theme);
    document.documentElement.dataset.theme = theme;
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.content = theme === "light" ? "#F5F5F7" : "#0D0D0F";
    onLanguageChange();
  };
}

function filePicker(id, label, accept, key) {
  const required = id !== "ttl";
  return `<label class="file-picker" for="file-${id}"><span class="file-label">${label}${required ? ' <b>*</b>' : ""}</span><span class="file-control"><span class="file-name" id="name-${id}">${t("chooseFile")}</span><span class="browse">${t("browse")}</span></span><input id="file-${id}" type="file" accept="${accept}" ${required ? "required" : ""} data-file="${key}" /></label>`;
}

async function loadLocalProject() {
  const ifc = $("#file-ifc").files[0];
  const csv = $("#file-csv").files[0];
  const ttl = $("#file-ttl").files[0];
  const error = $("#upload-error");
  error.classList.add("hidden");
  try {
    if (!ifc || !csv) throw new Error(t("loadErrorModel"));
    if (!ifc.name.toLowerCase().endsWith(".ifc")) throw new Error(t("invalidModel"));
    if (!csv.name.toLowerCase().endsWith(".csv")) throw new Error(t("invalidDataset"));
    if (ifc.size > MAX_IFC_BYTES) throw new Error(t("modelTooLarge"));
    if (csv.size > MAX_CSV_BYTES) throw new Error(t("datasetTooLarge"));
    if (ttl?.size > MAX_TTL_BYTES) throw new Error(t("semanticsTooLarge"));
    const [ifcBuffer, csvText] = await Promise.all([ifc.arrayBuffer(), csv.text()]);
    const dataset = parseCsv(csvText);
    if (dataset.rows.length * dataset.sensorColumns.length > 1000000) {
      throw new Error(t("readingsTooLarge"));
    }
    const ttlText = ttl ? await ttl.text() : null;
    project = {
      id: crypto.randomUUID(),
      name: ifc.name.replace(/\.ifc$/i, ""),
      modelName: ifc.name,
      datasetName: csv.name,
      ttlName: ttl?.name || null,
      ifcBuffer,
      dataset,
      mode: "files",
      startedAt: new Date().toISOString(),
      mappings: [],
      modelReady: false,
      semanticLabels: ttlText ? extractTtlLabels(ttlText) : [],
    };
    renderProject();
    if (await loadIfcGeometry(ifcBuffer)) {
      await saveProject(project);
      rememberProject(project);
    }
  } catch (exception) {
    error.textContent = exception.message;
    error.classList.remove("hidden");
  }
}

async function makeDemo() {
  const rows = [];
  const start = Date.UTC(2025, 0, 1, 8);
  for (let index = 0; index < 120; index += 1) {
    const fault = index >= 96;
    rows.push({
      timestamp: new Date(start + index * 5 * 60 * 1000).toISOString(),
      "CHW-01 Supply Temperature": (6.3 + Math.sin(index) * 0.16 + (fault ? 4.8 : 0)).toFixed(2),
      "AHU-01 Static Pressure": (410 + Math.cos(index / 3) * 6 + (fault ? -85 : 0)).toFixed(1),
      "ZONE-01 CO2": (620 + Math.sin(index / 2) * 25 + (fault && index % 2 ? 460 : 0)).toFixed(0),
      "Building Energy kWh": (42 + Math.cos(index / 5) * 2 + (fault ? 9 : 0)).toFixed(1),
    });
  }
  const dataset = {
    headers: Object.keys(rows[0]),
    rows,
    timeColumn: "timestamp",
    sensorColumns: Object.keys(rows[0]).slice(1),
  };
  project = {
    id: crypto.randomUUID(),
    name: t("demoModel"),
    modelName: t("demoModel"),
    datasetName: t("demoDataset"),
    ttlName: null,
    dataset,
    mode: "demo",
    startedAt: new Date().toISOString(),
    mappings: [],
    modelReady: true,
  };
  project.metrics = analyzeRows(dataset.rows, dataset.sensorColumns);
  await saveProject(project);
  rememberProject(project);
  renderProject();
  drawDemoBuilding();
  renderMappings();
}

async function startDemo() {
  try {
    const baseUrl = await invoke("start_lab");
    labState = {
      baseUrl,
      source: null,
      healthTimer: null,
      health: null,
      readings: 0,
      latestReadings: [],
      alerts: [],
      healthError: t("labConnecting"),
      streamError: "",
    };
    renderLab();
    connectLabEvents();
  } catch (exception) {
    showToast(exception.message, true);
  }
}

function renderLab() {
  currentView = "lab";
  document.documentElement.lang = language;
  disposeViewer();
  const health = labState?.health || {};
  $("#app").innerHTML = `
    <div class="shell lab-shell">
      <header class="topbar">
        <a class="brand" href="#" id="lab-home"><img src="${brandLogo}" alt="" /><span>KAVRAM</span></a>
        <span class="step-badge">${t("labStatus")}</span>
        ${headerPreferences(() => refreshCurrentView())}
      </header>
      <main class="lab-main">
        <div class="lab-heading">
          <div><span class="eyebrow">${t("labSafe")}</span><h1>${t("labTitle")}</h1><p>${t("labDescription")}</p></div>
          <button class="secondary-button" id="stop-lab">${t("labStop")}</button>
        </div>
        <div class="lab-status-grid">
          ${labStatusCard("labBroker", t("labBroker"), health.mqtt)}
          ${labStatusCard("labInference", t("labInference"), health.inference)}
          ${labStatusCard("labSimulator", t("labSimulator"), health.simulator)}
          <article class="lab-status-card"><span class="eyebrow">${t("labReadings")}</span><strong id="lab-reading-count">${(labState?.readings || 0).toLocaleString()}</strong><small>MQTT</small></article>
        </div>
        <p class="lab-notice" id="lab-notice" role="status">${escapeHtml(labState?.healthError || labState?.streamError || "")}</p>
        <div class="lab-content-grid">
          <section class="lab-panel">
            <div class="panel-heading"><div><span class="eyebrow">${t("labReadings")}</span><h2>${t("dataset")}</h2></div></div>
            <div class="lab-telemetry" id="lab-telemetry"></div>
          </section>
          <section class="lab-panel">
            <div class="panel-heading"><div><span class="eyebrow">${t("labAlerts")}</span><h2>${t("labAlerts")}</h2></div><span class="match-count" id="lab-alert-count">${(labState?.alerts || []).length}</span></div>
            <div class="lab-alert-list" id="lab-alert-list"></div>
          </section>
        </div>
      </main>
      <footer class="home-footer"><span>© 2027 berkincub · ${t("allRights")}</span><span>${t("labSafe")}</span></footer>
    </div>`;
  bindHeaderPreferences(() => refreshCurrentView());
  $("#lab-home").onclick = (event) => { event.preventDefault(); stopLabDemo(); };
  $("#stop-lab").onclick = stopLabDemo;
  renderLabStatus();
  renderLabReadings();
  renderLabAlerts();
  if (!labState.source) connectLabEvents();
  if (!labState.healthTimer) {
    refreshLabHealth();
    labState.healthTimer = window.setInterval(refreshLabHealth, 3000);
  }
}

function labStatusCard(id, label, status) {
  const value = status || "—";
  const healthy = value === "running" || value === "connected";
  return `<article class="lab-status-card"><span class="eyebrow">${label}</span><strong id="${id}">${escapeHtml(value)}</strong><small id="${id}-signal">${healthy ? "●" : "○"}</small></article>`;
}

function connectLabEvents() {
  if (!labState || labState.source) return;
  const source = new EventSource(`${labState.baseUrl}/api/lab/events`);
  labState.source = source;
  source.onopen = () => {
    if (labState) {
      labState.streamError = "";
      renderLabStatus();
    }
  };
  for (const type of ["sensor_update", "alert", "heartbeat", "runtime_error"]) {
    source.addEventListener(type, (message) => {
      try {
        const event = JSON.parse(message.data);
        if (event.type === "sensor_update") {
          labState.readings += 1;
          labState.latestReadings.unshift(event);
          labState.latestReadings = labState.latestReadings.slice(0, 8);
          renderLabReadings();
        } else if (event.type === "alert") {
          labState.alerts.unshift(event);
          labState.alerts = labState.alerts.slice(0, 30);
          renderLabAlerts();
        } else if (event.type === "runtime_error") {
          labState.streamError = event.payload?.message || t("labConnectionLost");
          renderLabStatus();
        }
      } catch (exception) {
        labState.streamError = exception.message;
        renderLabStatus();
      }
    });
  }
  source.onerror = () => {
    if (labState) {
      labState.streamError = t("labConnectionLost");
      renderLabStatus();
    }
  };
}

async function refreshLabHealth() {
  if (!labState) return;
  try {
    const response = await fetch(`${labState.baseUrl}/api/lab/health`);
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    labState.health = await response.json();
    labState.healthError = "";
    renderLabStatus();
  } catch (exception) {
    labState.healthError = `${t("labUnavailable")} ${exception.message}`;
    renderLabStatus();
  }
}

function renderLabStatus() {
  const health = labState?.health || {};
  for (const [id, value] of [
    ["labBroker", health.mqtt],
    ["labInference", health.inference],
    ["labSimulator", health.simulator],
  ]) {
    const element = $(`#${id}`);
    if (element) {
      const status = value || "—";
      element.textContent = status;
      const signal = $(`#${id}-signal`);
      if (signal) signal.textContent = status === "running" || status === "connected" ? "●" : "○";
    }
  }
  const notice = $("#lab-notice");
  if (notice) notice.textContent = labState?.healthError || labState?.streamError || "";
  const count = $("#lab-reading-count");
  if (count) count.textContent = (labState?.readings || 0).toLocaleString();
}

function renderLabReadings() {
  const container = $("#lab-telemetry");
  if (!container) return;
  if (!labState.latestReadings.length) {
    container.innerHTML = `<p class="lab-empty">${escapeHtml(t("labConnecting"))}</p>`;
    return;
  }
  container.innerHTML = labState.latestReadings.map(({ payload }) => {
    const reading = payload.reading || {};
    const values = Object.entries(reading)
      .map(([key, value]) => `<span><b>${escapeHtml(key)}</b> ${escapeHtml(value)}</span>`)
      .join("");
    return `<article class="lab-reading"><strong>${escapeHtml(payload.node_id || "—")}</strong><div>${values}</div></article>`;
  }).join("");
}

function renderLabAlerts() {
  const container = $("#lab-alert-list");
  if (!container) return;
  const count = $("#lab-alert-count");
  if (count) count.textContent = String(labState.alerts.length);
  if (!labState.alerts.length) {
    container.innerHTML = `<p class="lab-empty">${escapeHtml(t("labNoAlerts"))}</p>`;
    return;
  }
  container.innerHTML = labState.alerts.map(({ id, payload }) => `
    <article class="lab-alert">
      <div class="lab-alert-heading"><strong>${escapeHtml(payload.node_id || "—")}</strong><span>${escapeHtml(payload.severity || "—")}</span></div>
      <p>${escapeHtml(payload.threat_vector || "—")} · ${t("labScore")}: ${Number(payload.anomaly_score || 0).toFixed(3)}</p>
      <p>${escapeHtml(payload.mitigation_action || t("labSafe"))}</p>
      <button class="text-button" data-explain="${id}">${t("labExplain")}</button>
      <p class="lab-explanation hidden" id="lab-explanation-${id}" aria-live="polite"></p>
    </article>`).join("");
  container.querySelectorAll("[data-explain]").forEach((button) => {
    button.onclick = () => explainLabAlert(Number(button.dataset.explain));
  });
}

async function explainLabAlert(eventId) {
  const output = $(`#lab-explanation-${eventId}`);
  output.classList.remove("hidden");
  output.textContent = t("labExplainLoading");
  try {
    const response = await fetch(`${labState.baseUrl}/api/lab/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ event_id: eventId }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || response.statusText);
    output.textContent = result.explanation;
  } catch (exception) {
    output.textContent = `${t("summaryError")} ${exception.message}`;
  }
}

async function stopLabDemo() {
  if (!labState) return renderHome();
  try {
    await invoke("stop_lab");
  } catch (exception) {
    showToast(exception.message, true);
    return;
  }
  labState.source?.close();
  if (labState.healthTimer) window.clearInterval(labState.healthTimer);
  labState = null;
  renderHome();
}

function renderProject() {
  currentView = "project";
  document.documentElement.lang = language;
  project.modelReady = project.mode === "demo";
  $("#app").innerHTML = `
    <div class="shell project-shell">
      <header class="topbar"><a class="brand" href="#" id="home-link"><img src="${brandLogo}" alt="" /><span>KAVRAM</span></a>
        <div class="project-name">${escapeHtml(projectDisplayName())}</div><div class="topbar-right"><span class="step-badge">${t("step")} 01 / 03</span>${headerPreferences(() => refreshCurrentView())}</div>
      </header>
      <main class="project-main">
        <div class="project-heading"><div><span class="eyebrow">${t("project")}</span><h1>${escapeHtml(projectDisplayName())}</h1><p>${escapeHtml(projectDisplayName())} <span class="file-separator">/</span> ${escapeHtml(datasetDisplayName())}${project.ttlName ? ` <span class="file-separator">/</span> ${escapeHtml(project.ttlName)}` : ""}</p></div><button class="text-button" id="back-home">← ${t("back")}</button></div>
        <div class="project-layout">
          <section class="viewer-card"><div class="viewer-toolbar"><div><span class="eyebrow">${t("modelView")}</span><span class="model-status" id="model-status">${project.mode === "demo" ? t("demoModel") : t("loading")}</span></div><span class="viewer-hint">${t("orbitHint")}</span></div><div id="viewer" class="viewer-canvas"><div class="viewer-grid"></div><div class="viewer-watermark">K</div></div><div class="viewer-caption"><span><i class="legend-dot lime"></i>${t("equipment")}</span><span><i class="legend-dot orange"></i>${t("faultFocus")}</span><span id="viewer-count">${t("buildingModel")}</span></div></section>
          <aside class="mapping-card"><div class="panel-heading"><div><span class="eyebrow">${t("match")}</span><h2>FDD <span class="muted">↔</span> IFC</h2></div><span class="match-count" id="match-count">0 / ${project.dataset.sensorColumns.length}</span></div><p class="mapping-intro">${project.semanticLabels?.length ? `${project.semanticLabels.length} ${t("brickLoaded")}` : t("mappingIntro")}</p><div class="mapping-list" id="mapping-list"></div><div class="mapping-actions"><button class="secondary-button" id="auto-match">${t("auto")}</button><button class="text-button" id="manual-toggle">${t("manual")}</button></div><button class="primary-button full-button" id="simulate" ${project.modelReady ? "" : "disabled"}>${t("simulate")} <span>→</span></button></aside>
        </div>
      </main>
      <footer class="home-footer"><span>© 2027 berkincub · ${t("allRights")}</span><span>${t("safeReplay")}</span></footer>
    </div>`;
  bindHeaderPreferences(() => refreshCurrentView());
  $("#home-link").onclick = (event) => { event.preventDefault(); renderHome(); };
  $("#back-home").onclick = renderHome;
  $("#auto-match").onclick = autoMatch;
  $("#manual-toggle").onclick = () => {
    project.manualMode = !project.manualMode;
    $("#manual-toggle").textContent = project.manualMode ? t("doneEditing") : t("manual");
    renderMappings();
  };
  $("#simulate").onclick = startSimulation;
  renderMappings();
}

function renderMappings() {
  if (!$("#mapping-list")) return;
  const equipment = project.equipment || project.dataset.sensorColumns.map((sensor, index) => ({
    id: `eq-${index}`,
    name: sensor.replace(/[_-]/g, " "),
    type: guessEquipment(sensor),
  }));
  project.equipment = equipment;
  $("#mapping-list").innerHTML = project.dataset.sensorColumns.map((sensor, index) => {
    const mapping = project.mappings[index];
    return `<div class="mapping-row"><span class="sensor-glyph">${sensorInitial(sensor)}</span><div class="sensor-label"><strong title="${escapeHtml(sensor)}">${escapeHtml(sensor)}</strong><small>${mapping ? t("matched") : t("unmapped")}</small></div><span class="mapping-arrow">→</span><select aria-label="${t("manual")} ${escapeHtml(sensor)}" data-map="${index}" ${project.manualMode ? "" : "disabled"}><option value="">${t("selectEquipment")}</option>${equipment.map((item) => `<option value="${escapeHtml(item.id)}" ${mapping === item.id ? "selected" : ""}>${escapeHtml(item.name)}</option>`).join("")}</select></div>`;
  }).join("");
  $("#mapping-list").querySelectorAll("select").forEach((select) => {
    select.onchange = () => {
      project.mappings[Number(select.dataset.map)] = select.value || null;
      renderMappings();
      saveProject(project).catch((exception) => showToast(exception.message, true));
    };
  });
  updateMatchCount();
}

function autoMatch() {
  const equipment = project.equipment || [];
  project.mappings = project.dataset.sensorColumns.map((sensor) => {
    const source = normalize(sensor);
    const match = equipment.find((item) => {
      const target = normalize(`${item.name} ${item.type}`);
      const words = source.split(" ").filter((word) => word.length > 2);
      const labelMatch = (project.semanticLabels || []).some((label) => {
        const semantic = normalize(label);
        return words.some((word) => semantic.includes(word)) && semantic.split(" ").some((word) => word.length > 2 && target.includes(word));
      });
      return words.some((word) => target.includes(word)) || source.includes(normalize(item.type)) || labelMatch;
    });
    return match?.id || null;
  });
  renderMappings();
  saveProject(project).catch((exception) => showToast(exception.message, true));
}

function updateMatchCount() {
  const count = project.mappings.filter(Boolean).length;
  $("#match-count").textContent = `${count} / ${project.dataset.sensorColumns.length}`;
}

function startSimulation() {
  stopReplay();
  const metrics = analyzeRows(project.dataset.rows, project.dataset.sensorColumns);
  project.metrics = metrics;
  project.replayIndex = 0;
  project.completed = false;
  currentSpeed = 4;
  renderSimulation();
  replayTimer = window.setInterval(replayTick, Math.max(1, 40 / currentSpeed));
  $("#speed-select").onchange = (event) => {
    currentSpeed = Number(event.target.value);
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = window.setInterval(replayTick, Math.max(1, 40 / currentSpeed));
    }
  };
}

function replayTick() {
  if (!project || project.replayIndex >= project.dataset.rows.length) {
    finishSimulation();
    return;
  }
  const metrics = project.metrics;
  const rowIndex = project.replayIndex++;
  const row = project.dataset.rows[rowIndex];
  const anomaly = metrics.flagged[rowIndex].anomalous;
  $("#replay-progress").style.width = `${(project.replayIndex / project.dataset.rows.length) * 100}%`;
  $("#replay-current").textContent = row[project.dataset.timeColumn] || `Reading ${project.replayIndex}`;
  $("#replay-count").textContent = `${project.replayIndex.toLocaleString()} / ${project.dataset.rows.length.toLocaleString()}`;
  $("#replay-state").textContent = anomaly ? `${t("faultSignal")} · ${metrics.flagged[rowIndex].sensors.join(", ")}` : t("nominal");
  $("#replay-state").classList.toggle("fault-state", anomaly);
  if (viewer?.mark) viewer.mark(anomaly);
}

function renderSimulation() {
  currentView = "simulation";
  document.documentElement.lang = language;
  disposeViewer();
  $("#app").innerHTML = `
    <div class="shell simulation-shell"><header class="topbar"><a class="brand" href="#" id="home-link"><img src="${brandLogo}" alt="" /><span>KAVRAM</span></a><div class="project-name">${escapeHtml(projectDisplayName())}</div><div class="topbar-right"><span class="step-badge">${t("step")} 02 / 03</span>${headerPreferences(() => refreshCurrentView())}</div></header>
      <main class="simulation-main"><div class="simulation-top"><span class="eyebrow">${t("running")}</span><h1>${t("simulationTitle")}<span class="blink-dot">.</span></h1><p>${t("simulationNote")}</p></div>
        <div class="simulation-stage"><div id="viewer" class="viewer-canvas simulation-viewer"><div class="viewer-grid"></div></div><div class="replay-panel"><div class="replay-metric"><span class="eyebrow">${t("dataset")}</span><strong>${escapeHtml(datasetDisplayName())}</strong></div><div class="replay-metric"><span class="eyebrow">${t("currentRow")}</span><strong id="replay-current">${t("waiting")}</strong></div><div class="replay-metric"><span class="eyebrow">${t("readingCount")}</span><strong id="replay-count">0 / ${project.dataset.rows.length.toLocaleString()}</strong></div><div class="replay-state" id="replay-state">${t("waitingPlayback")}</div><label class="speed-control">${t("speed")} <select id="speed-select"><option value="1">1×</option><option value="4" selected>4×</option><option value="12">12×</option><option value="30">30×</option></select></label><button class="secondary-button full-button" id="stop-simulation">${t("finishReplay")}</button></div></div>
        <div class="progress-shell"><div class="progress-track"><span id="replay-progress"></span></div><div class="progress-label"><span>${t("startLabel")}</span><span>${t("datasetEnd")}</span></div></div>
      </main><footer class="home-footer"><span>© 2027 berkincub · ${t("allRights")}</span><span>${t("finiteNoActuation")}</span></footer></div>`;
  bindHeaderPreferences(() => refreshCurrentView());
  $("#home-link").onclick = (event) => { event.preventDefault(); renderHome(); };
  $("#stop-simulation").onclick = () => {
    project.replayIndex = project.dataset.rows.length;
    $("#replay-progress").style.width = "100%";
    $("#replay-current").textContent = t("datasetEnd");
    $("#replay-count").textContent = `${project.replayIndex.toLocaleString()} / ${project.dataset.rows.length.toLocaleString()}`;
    finishSimulation();
  };
  if (project.mode === "demo") drawDemoBuilding(); else if (project.ifcBuffer) loadIfcGeometry(project.ifcBuffer);
}

function finishSimulation() {
  stopReplay();
  project.completed = true;
  renderResults();
}

function stopReplay() {
  if (replayTimer) clearInterval(replayTimer);
  replayTimer = null;
}

function renderResults() {
  currentView = "results";
  document.documentElement.lang = language;
  disposeViewer();
  const metrics = project.metrics || analyzeRows(project.dataset.rows, project.dataset.sensorColumns);
  const timestamps = project.dataset.rows
    .map((row) => row[project.dataset.timeColumn])
    .filter(Boolean);
  const span = timestamps.length > 1 ? `${formatDate(timestamps[0])} — ${formatDate(timestamps.at(-1))}` : t("unknown");
  $("#app").innerHTML = `
    <div class="shell results-shell"><header class="topbar"><a class="brand" href="#" id="home-link"><img src="${brandLogo}" alt="" /><span>KAVRAM</span></a><div class="project-name">${escapeHtml(projectDisplayName())}</div><div class="topbar-right"><span class="step-badge">${t("step")} 03 / 03</span>${headerPreferences(() => refreshCurrentView())}</div></header>
      <main class="results-main"><div class="results-heading"><div><span class="eyebrow">${t("datasetComplete")}</span><h1>${t("results")}</h1><p>${escapeHtml(datasetDisplayName())} · ${project.dataset.rows.length.toLocaleString()} ${t("processedReadings")}</p></div><div class="result-mark">K</div></div>
        <section class="results-metrics">
          ${metricCard("01", t("detected"), `${metrics.anomalyRows.toLocaleString()}`, t("rowsOfDataset").replace("{count}", project.dataset.rows.length.toLocaleString()), "lime")}
          ${metricCard("02", t("rate"), `${metrics.anomalyRate.toFixed(1)}%`, t("anomalyRateDetail"), "orange")}
          ${metricCard("03", t("sensors"), `${metrics.sensorCount}`, project.dataset.sensorColumns.slice(0, 2).map(escapeHtml).join(" · "), "blue")}
          ${metricCard("04", t("duration"), escapeHtml(span), t("timeSpanDetail"), "neutral")}
        </section>
        <div class="results-lower"><section class="findings-card"><span class="eyebrow">${t("resultScope")}</span><h2>${t("evidence")}</h2><div class="finding-row"><span class="finding-icon">!</span><div><strong>${metrics.anomalyRows.toLocaleString()} ${t("anomalyFinding")}</strong><p>${t("anomalyMethod")}</p></div></div><div class="finding-row muted-finding"><span class="finding-icon">—</span><div><strong>${t("falseAlarm")}: ${t("unknown")}</strong><p>${t("groundTruthNote")}</p></div></div><div class="finding-row muted-finding"><span class="finding-icon">—</span><div><strong>${t("savings")}: ${t("unknown")}</strong><p>${t("energyNote")}</p></div></div></section>
          <aside class="recap-card"><span class="eyebrow">${t("localNarrator")}</span><h2>${t("narratorTitle")}</h2><p>${t("narratorText")}</p><button class="secondary-button full-button" id="qwen-recap">${t("recap")} ↗</button><p class="recap-output hidden" id="recap-output" aria-live="polite"></p><small>${t("narratorInstall")}</small></aside></div>
        <div class="results-actions"><button class="text-button" id="new-project">← ${t("newProject")}</button><div><button class="secondary-button" id="replay-again">${t("restart")}</button><button class="primary-button" id="back-project">${t("openProject")} <span>→</span></button></div></div>
      </main><footer class="home-footer"><span>© 2027 berkincub · ${t("allRights")}</span><span>${t("replayComplete")}</span></footer></div>`;
  bindHeaderPreferences(() => refreshCurrentView());
  $("#home-link").onclick = (event) => { event.preventDefault(); renderHome(); };
  $("#new-project").onclick = renderHome;
  $("#replay-again").onclick = startSimulation;
  $("#back-project").onclick = () => { renderProject(); if (project.mode === "demo") drawDemoBuilding(); else if (project.ifcBuffer) loadIfcGeometry(project.ifcBuffer); };
  $("#qwen-recap").onclick = requestLocalRecap;
}

function metricCard(number, label, value, detail, color) {
  return `<article class="metric-card"><div class="metric-top"><span class="metric-number">${number}</span><span class="metric-indicator ${color}"></span></div><span class="metric-label">${label}</span><strong class="metric-value">${value}</strong><span class="metric-detail">${detail}</span></article>`;
}

async function requestLocalRecap() {
  const output = $("#recap-output");
  output.classList.remove("hidden");
  output.textContent = t("localModelCheck");
  const metrics = project.metrics;
  const languageInstruction = { en: "Write in English.", tr: "Write in Turkish.", de: "Write in German." }[language];
  const prompt = `Write a concise, formal three-sentence summary of these dataset screening results. ${languageInstruction} Use only these facts: ${metrics.anomalyRows} of ${project.dataset.rows.length} rows were flagged (${metrics.anomalyRate.toFixed(1)}%); ${metrics.sensorCount} numeric channels were screened. Ground truth, false alarm rate, and energy savings are unknown. Do not claim a diagnosis or physical intervention.`;
  try {
    output.textContent = await invoke("ollama_recap", { prompt });
  } catch (exception) {
    output.textContent = `${exception.message || t("summaryError")} ${t("installModel")}`;
  }
}

function drawDemoBuilding() {
  const host = $("#viewer");
  if (!host) return;
  disposeViewer();
  const renderState = createScene(host);
  const scene = renderState.scene;
  if (project) project.modelReady = true;
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const roomMaterial = new THREE.MeshStandardMaterial({ color: 0x9b9b9e, roughness: 0.8, transparent: true, opacity: 0.55 });
  const outlineMaterial = new THREE.MeshStandardMaterial({ color: 0x555559, wireframe: true, transparent: true, opacity: 0.5 });
  const rooms = [];
  for (let floor = 0; floor < 2; floor += 1) {
    for (let row = 0; row < 2; row += 1) {
      for (let column = 0; column < 3; column += 1) {
        const room = new THREE.Mesh(geometry, roomMaterial.clone());
        room.scale.set(2.6, 1.7, 2.5);
        room.position.set((column - 1) * 2.8, floor * 1.9 + 0.9, (row - 0.5) * 2.7);
        room.material.color.setHex(0x7d7d81);
        scene.add(room);
        const outline = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2.6, 1.7, 2.5)), outlineMaterial);
        outline.position.copy(room.position);
        scene.add(outline);
        rooms.push(room);
      }
    }
  }
  const equipment = [
    [-2.6, 2.0, -1.3, 0x3d3d41],
    [0.3, 2.0, 1.3, 0x77777c],
    [2.6, 0.95, 1.3, 0x9a9a9e],
    [-2.6, 0.95, 1.3, 0x555559],
  ].map(([x, y, z, color]) => {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.15, 18, 12), new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.16 }));
    mesh.position.set(x, y, z);
    scene.add(mesh);
    return mesh;
  });
  viewer = {
    ...renderState,
    mark(anomaly) {
      equipment[1].material.color.setHex(anomaly ? 0x9b3d37 : 0x77777c);
      equipment[1].material.emissive.setHex(anomaly ? 0x32100d : 0x111111);
    },
  };
  host.dataset.model = "demo";
  const count = $("#viewer-count");
  if (count) count.textContent = t("demoStats");
}

async function loadIfcGeometry(buffer) {
  const host = $("#viewer");
  if (!host) return;
  const status = $("#model-status");
  if (status) status.textContent = t("loading");
  disposeViewer();
  let openedModel;
  try {
    const { openIfcModel } = await import("./ifc.js");
    openedModel = await openIfcModel(buffer, new URL("web-ifc/", window.location.href).href);
    const { api, modelId } = openedModel;
    const renderState = createScene(host);
    viewer = { ...renderState, api, modelId };
    const scene = renderState.scene;
    const modelRoot = new THREE.Group();
    scene.add(modelRoot);
    const spaces = api.GetLineIDsWithType(modelId, api.GetTypeCodeFromName("IFCSPACE"));
    const elementTypes = [
      "IFCCHILLER", "IFCAIRHANDLINGUNIT", "IFCFLOWTERMINAL", "IFCSENSOR",
      "IFCWALL", "IFCSLAB", "IFCFURNISHINGELEMENT", "IFCBUILDINGELEMENTPROXY",
      "IFCSPACE", "IFCBUILDINGSTOREY", "IFCBUILDING",
    ];
    const elements = [];
    for (const typeName of elementTypes) {
      const ids = api.GetLineIDsWithType(modelId, api.GetTypeCodeFromName(typeName));
      for (let index = 0; index < ids.size(); index += 1) {
        const id = ids.get(index);
        const line = api.GetLine(modelId, id);
        if (line) elements.push({ id: `ifc-${id}`, name: line.Name?.value || `${typeName} ${id}`, type: typeName });
      }
    }
    const meshCount = { value: 0 };
    api.StreamAllMeshes(modelId, (flatMesh) => {
      if (meshCount.value > 15000) return;
      for (let index = 0; index < flatMesh.geometries.size() && meshCount.value < 15000; index += 1) {
        const placed = flatMesh.geometries.get(index);
        const ifcGeometry = api.GetGeometry(modelId, placed.geometryExpressID);
        const vertices = api.GetVertexArray(ifcGeometry.GetVertexData(), ifcGeometry.GetVertexDataSize());
        const indices = api.GetIndexArray(ifcGeometry.GetIndexData(), ifcGeometry.GetIndexDataSize());
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(vertices), 3));
        geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(indices), 1));
        geometry.computeVertexNormals();
        const color = placed.color;
        const material = new THREE.MeshStandardMaterial({
          color: new THREE.Color(color.x, color.y, color.z),
          opacity: color.w,
          transparent: color.w < 1,
          side: THREE.DoubleSide,
          roughness: 0.8,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.matrix.fromArray(placed.flatTransformation);
        mesh.matrixAutoUpdate = false;
        modelRoot.add(mesh);
        meshCount.value += 1;
      }
    });
    if (meshCount.value === 0) throw new Error("The IFC model contains no renderable 3D geometry.");
    const bounds = new THREE.Box3().setFromObject(modelRoot);
    if (!bounds.isEmpty()) {
      const center = bounds.getCenter(new THREE.Vector3());
      const size = bounds.getSize(new THREE.Vector3());
      renderState.controls.target.copy(center);
      renderState.camera.position.copy(center).add(new THREE.Vector3(size.length() * 0.7, size.length() * 0.55, size.length() * 0.8));
      renderState.camera.near = Math.max(size.length() / 1000, 0.01);
      renderState.camera.far = Math.max(size.length() * 10, 100);
      renderState.camera.updateProjectionMatrix();
      renderState.controls.update();
    }
    project.equipment = elements.slice(0, 60);
    $("#model-status").textContent = project.modelName;
    const count = $("#viewer-count");
    if (count) {
      count.textContent = t("modelStats")
        .replace("{spaces}", spaces.size().toLocaleString())
        .replace("{parts}", meshCount.value.toLocaleString());
    }
    renderMappings();
    viewer = { ...renderState, api, modelId };
    project.modelReady = true;
    const simulateButton = $("#simulate");
    if (simulateButton) simulateButton.disabled = false;
    host.dataset.model = "ifc";
    return true;
  } catch (exception) {
    if (viewer?.api === openedModel?.api) disposeViewer();
    else if (openedModel) openedModel.api.CloseModel(openedModel.modelId);
    if (status) status.textContent = t("ifcRenderFailed");
    const count = $("#viewer-count");
    if (count) count.textContent = exception.message;
    showToast(`IFC viewer error: ${exception.message}`, true);
    if (project) project.modelReady = false;
    return false;
  }
}

function createScene(host) {
  const scene = new THREE.Scene();
  const canvasColor = getComputedStyle(document.documentElement).getPropertyValue("--viewer-bg").trim();
  scene.background = new THREE.Color(canvasColor || (theme === "light" ? "#ececef" : "#111114"));
  const camera = new THREE.PerspectiveCamera(40, host.clientWidth / Math.max(host.clientHeight, 1), 0.1, 1000);
  camera.position.set(10, 10, 13);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(host.clientWidth, host.clientHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  host.appendChild(renderer.domElement);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x77777c, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 2.6);
  sun.position.set(8, 14, 10);
  scene.add(sun);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  const gridColor = theme === "light" ? 0xb5b5ba : 0x48484e;
  const grid = new THREE.GridHelper(30, 30, gridColor, theme === "light" ? 0xd4d4d8 : 0x29292d);
  grid.material.transparent = true;
  grid.material.opacity = 0.42;
  grid.position.y = -0.05;
  scene.add(grid);
  let animationFrame;
  let disposed = false;
  const render = () => {
    if (disposed) return;
    controls.update();
    renderer.render(scene, camera);
    animationFrame = requestAnimationFrame(render);
  };
  render();
  const resize = () => {
    if (!host.isConnected) return;
    camera.aspect = host.clientWidth / Math.max(host.clientHeight, 1);
    camera.updateProjectionMatrix();
    renderer.setSize(host.clientWidth, host.clientHeight);
  };
  window.addEventListener("resize", resize);
  return {
    scene, camera, controls, renderer, animationFrame, resize,
    dispose() {
      disposed = true;
      cancelAnimationFrame(animationFrame);
      window.removeEventListener("resize", resize);
    },
  };
}

function disposeViewer() {
  if (!viewer) return;
  viewer.dispose();
  viewer.scene.traverse((object) => {
    object.geometry?.dispose?.();
    if (Array.isArray(object.material)) object.material.forEach((material) => material.dispose());
    else object.material?.dispose?.();
  });
  viewer.renderer.dispose();
  viewer.renderer.domElement.remove();
  if (viewer.api && viewer.modelId !== undefined) viewer.api.CloseModel(viewer.modelId);
  viewer = null;
}

function guessEquipment(sensor) {
  const value = sensor.toLowerCase();
  if (/chw|chiller|cool|supply/.test(value)) return "Chiller";
  if (/ahu|air|pressure/.test(value)) return "Air handling unit";
  if (/co2|zone|room|occup/.test(value)) return "Zone sensor";
  if (/energy|kwh|power/.test(value)) return "Energy meter";
  return "Building sensor";
}

function sensorInitial(sensor) {
  return sensor.split(/[\s_-]+/).filter(Boolean).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
}

function normalize(value) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function formatDate(value) {
  const date = new Date(value);
  const locale = { en: "en-US", tr: "tr-TR", de: "de-DE" }[language];
  return Number.isNaN(date.getTime()) ? value : new Intl.DateTimeFormat(locale, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function refreshCurrentView() {
  if (currentView === "home") return renderHome();
  if (currentView === "lab") return renderLab();
  if (currentView === "project") {
    renderProject();
    if (project.mode === "demo") drawDemoBuilding();
    else if (project.ifcBuffer) loadIfcGeometry(project.ifcBuffer);
    return;
  }
  if (currentView === "simulation") {
    renderSimulation();
    const index = Math.min(project.replayIndex || 0, project.dataset.rows.length);
    $("#replay-progress").style.width = `${(index / project.dataset.rows.length) * 100}%`;
    $("#replay-count").textContent = `${index.toLocaleString()} / ${project.dataset.rows.length.toLocaleString()}`;
    if (index > 0) {
      const row = project.dataset.rows[index - 1];
      $("#replay-current").textContent = row[project.dataset.timeColumn] || `Reading ${index}`;
      const anomaly = project.metrics.flagged[index - 1].anomalous;
      $("#replay-state").textContent = anomaly ? `${t("faultSignal")} · ${project.metrics.flagged[index - 1].sensors.join(", ")}` : t("nominal");
      $("#replay-state").classList.toggle("fault-state", anomaly);
    }
    return;
  }
  renderResults();
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function extractTtlLabels(text) {
  return [...text.matchAll(/(?:rdfs:label|<[^>]*#label>)\s+"((?:[^"\\]|\\.)*)"/g)]
    .map((match) => match[1].replace(/\\"/g, '"').replace(/\\\\/g, "\\"))
    .filter((label) => label.length > 1)
    .slice(0, 5000);
}

function rememberProject(item) {
  const recent = JSON.parse(localStorage.getItem("kavram-recent") || "[]");
  const remaining = recent.filter((entry) => entry.id !== item.id && !(item.mode === "demo" && entry.mode === "demo"));
  remaining.unshift({ id: item.id, name: item.name, mode: item.mode, startedAt: item.startedAt });
  localStorage.setItem("kavram-recent", JSON.stringify(remaining.slice(0, 4)));
}

function restoreRecentProjects() {
  const recent = JSON.parse(localStorage.getItem("kavram-recent") || "[]");
  const container = $(".recent-empty");
  if (recent.length && container) {
    container.innerHTML = recent.slice(0, 3).map((item) => `<button class="recent-item recent-button" data-project="${escapeHtml(item.id)}"><span class="recent-mark">K</span><span>${escapeHtml(item.mode === "demo" ? t("demoModel") : item.name)}</span><small>${item.mode === "demo" ? t("modeDemo") : t("modeFiles")}</small></button>`).join("");
    container.querySelectorAll("[data-project]").forEach((button) => {
      button.onclick = () => openSavedProject(button.dataset.project);
    });
  }
  document.querySelectorAll("input[type=file]").forEach((input) => {
    input.onchange = () => {
      const selected = input.files[0];
      $(`#name-${input.id.replace("file-", "")}`).textContent = selected?.name || t("chooseFile");
    };
  });
}

async function openSavedProject(id) {
  try {
    project = await getProject(id);
    if (!project) throw new Error("This saved project is no longer available on this device.");
    renderProject();
    if (project.mode === "demo") {
      drawDemoBuilding();
    } else if (project.ifcBuffer) {
      await loadIfcGeometry(project.ifcBuffer);
    }
  } catch (exception) {
    showToast(exception.message, true);
  }
}

function showToast(message, isError = false) {
  const previous = $(".toast");
  previous?.remove();
  const toast = document.createElement("div");
  toast.className = `toast${isError ? " error-toast" : ""}`;
  toast.textContent = message;
  document.body.appendChild(toast);
  window.setTimeout(() => toast.remove(), 6500);
}

renderHome();
