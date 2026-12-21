const accuracyElement = document.querySelector("#accuracy");
const f1Element = document.querySelector("#f1-score");
const totalElement = document.querySelector("#total-reviews");
const classCountsElement = document.querySelector("#class-counts");
const previewElement = document.querySelector("#dataset-preview");
const reviewInput = document.querySelector("#review-input");
const analyzeButton = document.querySelector("#analyze-button");
const resultElement = document.querySelector("#prediction-result");
const uploadForm = document.querySelector("#upload-form");
const fileInput = document.querySelector("#dataset-file");
const fileNameElement = document.querySelector("#file-name");
const uploadButton = document.querySelector("#upload-button");
const uploadMessage = document.querySelector("#upload-message");

function showError(element, message, errorClass) {
  element.textContent = message;
  element.classList.toggle("error", Boolean(errorClass));
  element.hidden = false;
}

async function loadDataset() {
  const response = await fetch("/api/dataset");
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Could not load the dataset.");

  accuracyElement.textContent = `${Math.round(data.metrics.accuracy * 100)}%`;
  f1Element.textContent = `${Math.round(data.metrics.f1 * 100)}%`;
  totalElement.textContent = data.total.toLocaleString();
  classCountsElement.textContent = `${data.positive} positive · ${data.negative} negative`;
  document.querySelector("#preview-count").textContent = `${data.examples.length} examples`;

  previewElement.replaceChildren();
  for (const row of data.examples) {
    const tableRow = document.createElement("tr");
    const reviewCell = document.createElement("td");
    const sentimentCell = document.createElement("td");
    const badge = document.createElement("span");
    reviewCell.textContent = row.review;
    badge.className = `sentiment-pill ${row.sentiment}`;
    badge.textContent = row.sentiment;
    sentimentCell.append(badge);
    tableRow.append(reviewCell, sentimentCell);
    previewElement.append(tableRow);
  }
}

document.querySelector("#char-count").textContent = `0 / ${reviewInput.maxLength.toLocaleString()}`;
reviewInput.addEventListener("input", () => {
  document.querySelector("#char-count").textContent =
    `${reviewInput.value.length.toLocaleString()} / ${reviewInput.maxLength.toLocaleString()}`;
});

for (const chip of document.querySelectorAll(".sample-chip")) {
  chip.addEventListener("click", () => {
    reviewInput.value = chip.dataset.review;
    reviewInput.dispatchEvent(new Event("input"));
    reviewInput.focus();
  });
}

analyzeButton.addEventListener("click", async () => {
  analyzeButton.disabled = true;
  analyzeButton.textContent = "Analyzing…";
  resultElement.hidden = true;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review: reviewInput.value }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Analysis failed.");
    const percentage = Math.round(data.confidence * 100);
    resultElement.className = `prediction-result ${data.sentiment}`;
    resultElement.textContent =
      `Prediction: ${data.sentiment} · ${percentage}% model confidence`;
    resultElement.hidden = false;
  } catch (error) {
    resultElement.className = "prediction-result error";
    resultElement.textContent = error.message || "Could not reach the model.";
    resultElement.hidden = false;
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.innerHTML = 'Analyze sentiment <span aria-hidden="true">→</span>';
  }
});

fileInput.addEventListener("change", () => {
  fileNameElement.textContent = fileInput.files[0]?.name || "or drag it here · max 2 MB";
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!fileInput.files.length) {
    showError(uploadMessage, "Choose a CSV file first.", true);
    return;
  }

  uploadButton.disabled = true;
  uploadButton.textContent = "Training model…";
  uploadMessage.hidden = true;
  try {
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    const response = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Dataset upload failed.");
    await loadDataset();
    showError(uploadMessage, `Model trained on ${data.total} reviews.`, false);
  } catch (error) {
    showError(uploadMessage, error.message || "Could not upload the dataset.", true);
  } finally {
    uploadButton.disabled = false;
    uploadButton.textContent = "Upload & train model";
  }
});

const uploadZone = document.querySelector(".upload-zone");
for (const eventName of ["dragenter", "dragover"]) {
  uploadZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadZone.classList.add("drag-over");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  uploadZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadZone.classList.remove("drag-over");
  });
}
uploadZone.addEventListener("drop", (event) => {
  const files = event.dataTransfer.files;
  if (files.length) {
    fileInput.files = files;
    fileInput.dispatchEvent(new Event("change"));
  }
});

loadDataset().catch((error) => {
  previewElement.innerHTML = "";
  const row = document.createElement("tr");
  const cell = document.createElement("td");
  cell.colSpan = 2;
  cell.className = "empty-row";
  cell.textContent = error.message;
  row.append(cell);
  previewElement.append(row);
});
