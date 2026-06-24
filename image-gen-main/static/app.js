const generateForm = document.querySelector("#generateForm");
const modifyForm = document.querySelector("#modifyForm");
const imageInput = document.querySelector("#imageInput");
const promptInput = document.querySelector("#promptInput");
const modifyPrompt = document.querySelector("#modifyPrompt");
const originalPreview = document.querySelector("#originalPreview");
const generatedImage = document.querySelector("#generatedImage");
const originalPlaceholder = document.querySelector("#originalPlaceholder");
const generatedPlaceholder = document.querySelector("#generatedPlaceholder");
const downloadButton = document.querySelector("#downloadButton");
const statusBadge = document.querySelector("#status");
const errorBox = document.querySelector("#error");
const generateButton = document.querySelector("#generateButton");
const modifyButton = document.querySelector("#modifyButton");

let sessionId = "";

imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) {
    originalPreview.hidden = true;
    originalPlaceholder.hidden = false;
    return;
  }
  originalPreview.src = URL.createObjectURL(file);
  originalPreview.hidden = false;
  originalPlaceholder.hidden = true;
});

generateForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData();
  const file = imageInput.files[0];
  if (file) {
    formData.append("image", file);
  }
  formData.append("prompt", promptInput.value);
  if (sessionId) {
    formData.append("session_id", sessionId);
  }
  await submitGeneration(formData);
});

modifyForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData();
  formData.append("session_id", sessionId);
  formData.append("prompt", modifyPrompt.value);
  await submitGeneration(formData);
  modifyPrompt.value = "";
});

async function submitGeneration(formData) {
  setBusy(true);
  errorBox.hidden = true;
  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!payload.success) {
      throw new Error(payload.error?.message || "The image could not be generated.");
    }

    sessionId = payload.session_id;
    const imageUrl = `${payload.image_url}?t=${Date.now()}`;
    generatedImage.src = imageUrl;
    generatedImage.hidden = false;
    generatedPlaceholder.hidden = true;
    downloadButton.href = imageUrl;
    downloadButton.hidden = false;
    modifyForm.hidden = false;
    statusBadge.textContent = "Generated";
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
    statusBadge.textContent = "Error";
  } finally {
    setBusy(false);
  }
}

function setBusy(isBusy) {
  generateButton.disabled = isBusy;
  modifyButton.disabled = isBusy;
  statusBadge.textContent = isBusy ? "Generating..." : statusBadge.textContent || "Ready";
}
