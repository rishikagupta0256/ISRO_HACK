// Change this if your Flask backend runs somewhere else
const API_URL = "https://isro-hack-backend.onrender.com";

const fileInput = document.getElementById("file-input");
const fileNameEl = document.getElementById("file-name");
const processBtn = document.getElementById("process-btn");
const dropzoneBody = document.getElementById("dropzone-body");

const heroImg = document.getElementById("hero-img");
const heroPlaceholder = document.getElementById("hero-placeholder");
const heroScanline = document.getElementById("hero-scanline");
const readoutRes = document.getElementById("readout-res");
const readoutStatus = document.getElementById("readout-status");

const loadingSection = document.getElementById("loading-section");
const loadingText = document.getElementById("loading-text");
const resultsSection = document.getElementById("results-section");
const errorMsg = document.getElementById("error-msg");

let selectedFile = null;

// ---- Nav CTAs ----
document.getElementById("cta-upload").addEventListener("click", () => {
  document.getElementById("upload-section").scrollIntoView({ behavior: "smooth" });
});
document.getElementById("cta-how").addEventListener("click", () => {
  document.getElementById("how-it-works").scrollIntoView({ behavior: "smooth" });
});

// ---- File selection (input + drag/drop) ----
function handleFile(file) {
  if (!file) return;
  selectedFile = file;
  fileNameEl.textContent = file.name;
  processBtn.disabled = false;
  readoutStatus.textContent = "READY";

  if (file.type.startsWith("image/") && file.type !== "image/tiff") {
    const reader = new FileReader();
    reader.onload = (evt) => {
      heroImg.src = evt.target.result;
      heroImg.classList.remove("hidden");
      heroPlaceholder.classList.add("hidden");
      heroScanline.classList.add("sweeping");

      const tmp = new Image();
      tmp.onload = () => {
        readoutRes.textContent = `${tmp.width}×${tmp.height}`;
      };
      tmp.src = evt.target.result;
    };
    reader.readAsDataURL(file);
  } else {
    // .tif can't be natively previewed in-browser
    heroPlaceholder.classList.remove("hidden");
    heroImg.classList.add("hidden");
    heroScanline.classList.remove("sweeping");
    readoutRes.textContent = "TIFF";
  }
}

fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

["dragenter", "dragover"].forEach((evt) => {
  dropzoneBody.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzoneBody.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach((evt) => {
  dropzoneBody.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzoneBody.classList.remove("drag-over");
  });
});

dropzoneBody.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

// ---- Fake staged loading text (purely cosmetic, matches pipeline stages) ----
const LOADING_STAGES = ["PREPROCESSING…", "ENHANCING RESOLUTION…", "RECONSTRUCTING RGB…"];
let stageInterval = null;

function startLoadingStages() {
  let i = 0;
  loadingText.textContent = LOADING_STAGES[0];
  stageInterval = setInterval(() => {
    i = (i + 1) % LOADING_STAGES.length;
    loadingText.textContent = LOADING_STAGES[i];
  }, 900);
}

function stopLoadingStages() {
  clearInterval(stageInterval);
}

// ---- Process ----
processBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  resultsSection.classList.add("hidden");
  errorMsg.classList.add("hidden");
  loadingSection.classList.remove("hidden");
  processBtn.disabled = true;
  readoutStatus.textContent = "PROCESSING";
  startLoadingStages();

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch(API_URL, { method: "POST", body: formData });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Something went wrong");
    }

    const BASE_URL = "http://127.0.0.1:5000";

    document.getElementById("result-original").src =
        BASE_URL + data.original;

    document.getElementById("result-enhanced").src =
        BASE_URL + data.enhanced;

    const rgbImg = document.getElementById("result-rgb");
    const rgbMono = document.getElementById("result-rgb-mono");

    rgbImg.src = BASE_URL + data.rgb;
    rgbMono.src = BASE_URL + data.rgb;
    rgbMono.classList.remove("revealed");

    resultsSection.classList.remove("hidden");
    readoutStatus.textContent = "DONE";

    // trigger the mono -> color scanline wipe once the image is in the DOM
    requestAnimationFrame(() => {
      requestAnimationFrame(() => rgbMono.classList.add("revealed"));
    });

    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    errorMsg.textContent = `ERROR — ${err.message}`;
    errorMsg.classList.remove("hidden");
    resultsSection.classList.remove("hidden");
    readoutStatus.textContent = "ERROR";
  } finally {
    stopLoadingStages();
    loadingSection.classList.add("hidden");
    processBtn.disabled = false;
  }
});
