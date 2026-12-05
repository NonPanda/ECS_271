
const imageInput = document.getElementById("imageInput");
const imagePreview = document.getElementById("imagePreview");
const imageButton = document.getElementById("imageBtn");
const videoInput = document.getElementById("videoInput");
const videoPreview = document.getElementById("videoPreview");
const videoResults = document.getElementById("videoResults");
const videoFrameResults = document.getElementById("videoFrameResults");
const camera = document.getElementById("camera");
const prediction = document.getElementById("prediction");
const handCrop = document.getElementById("handCrop");
const modelPredictions = document.getElementById("modelPredictions");
const handViews = document.getElementById("handViews");
const modelInput = document.getElementById("modelInput");
const uploadButton = document.getElementById("uploadBtn");
const cameraButton = document.getElementById("cameraBtn");
const letterStackDisplay = document.getElementById("letterStack");
const clearLettersButton = document.getElementById("clearLettersBtn");
let cameraStream;
let cameraInterval;
let detectionInProgress = false;
let previewUrl;
let imagePreviewUrl;
const letterStack = [];
const lastStreamLabels = { video: null, webcam: null };

function renderLetterStack() {
    letterStackDisplay.textContent = letterStack.length
        ? letterStack.join("")
        : "No letters yet.";
}

function applyStackLabel(label) {
    if (/^[A-Z]$/.test(label)) {
        letterStack.push(label);
    } else if (label === "SPACE") {
        if (letterStack.length && letterStack[letterStack.length - 1] !== " ") {
            letterStack.push(" ");
        }
    } else if (label === "DELETE") {
        letterStack.pop();
    }

    renderLetterStack();
}

function updateLetterStack(result, sourceType) {
    if (sourceType === "image") {
        if (result.hand_detected && result.classifier) {
            applyStackLabel(result.classifier.prediction);
        }
        return;
    }

    if (!result.hand_detected || !result.classifier) {
        lastStreamLabels[sourceType] = null;
        return;
    }

    const label = result.classifier.prediction;
    if (label === "NOTHING") {
        lastStreamLabels[sourceType] = null;
        return;
    }
    if (lastStreamLabels[sourceType] === label) {
        return;
    }

    lastStreamLabels[sourceType] = label;
    applyStackLabel(label);
}

function showClassifierResult(result) {
    modelPredictions.replaceChildren();

    if (!result.hand_detected || !result.classifier) {
        modelPredictions.style.display = "none";
        return;
    }

    const name = document.createElement("strong");
    name.textContent = "Prediction: ";
    modelPredictions.append(
        name,
        `${result.classifier.prediction} (${Math.round(result.classifier.confidence)}%)`
    );
    modelPredictions.style.display = "block";
}

function showDetection(result) {
    if (result.hand_detected) {
        prediction.textContent = "Hand detected.";
        handCrop.src = result.crop;
        if (result.model_input) {
            modelInput.src = result.model_input;
        } else {
            modelInput.removeAttribute("src");
        }
        handViews.style.display = "flex";
    } else {
        prediction.textContent = "No hand detected.";
        handCrop.removeAttribute("src");
        modelInput.removeAttribute("src");
        handViews.style.display = "none";
    }
    showClassifierResult(result);
}

// Draws an image or video frame onto a canvas and sends it to the backend.
async function detectFrame(source, width, height, sourceType) {
    if (!width || !height) {
        throw new Error("The image is not ready.");
    }

    const frameCanvas = document.createElement("canvas");
    frameCanvas.width = width;
    frameCanvas.height = height;
    const frameContext = frameCanvas.getContext("2d");
    if (!frameContext) {
        throw new Error("Could not prepare the image for detection.");
    }
    frameContext.drawImage(source, 0, 0, width, height);

    const response = await fetch("/api/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: frameCanvas.toDataURL("image/jpeg", 0.8) })
    });
    const result = await response.json();
    console.log("Detection result:", result);

    if (!response.ok) {
        throw new Error(result.error || "Hand detection failed.");
    }

    showDetection(result);
    updateLetterStack(result, sourceType);
    return result;
}

function detectVideoFrame(video, sourceType) {
    return detectFrame(video, video.videoWidth, video.videoHeight, sourceType);
}

function waitForVideoData(video) {
    if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        return Promise.resolve();
    }

    return new Promise((resolve, reject) => {
        video.addEventListener("loadeddata", resolve, { once: true });
        video.addEventListener("error", () => reject(new Error("Could not load the video.")), { once: true });
    });
}

function formatTimestamp(seconds) {
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = Math.floor(seconds % 60);
    return `${minutes}:${String(remainingSeconds).padStart(2, "0")}`;
}

function appendVideoFrameResult(seconds, result) {
    const item = document.createElement("li");
    const resultText = result.hand_detected && result.classifier
        ? `${result.classifier.prediction} (${Math.round(result.classifier.confidence)}%)`
        : "No hand detected";
    item.textContent = `${formatTimestamp(seconds)} — ${resultText}`;
    videoFrameResults.append(item);
}

// Image upload
imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];

    if (file) {
        if (imagePreviewUrl) {
            URL.revokeObjectURL(imagePreviewUrl);
        }
        imagePreviewUrl = URL.createObjectURL(file);
        imagePreview.src = imagePreviewUrl;
        imagePreview.style.display = "block";
        prediction.textContent = "Image ready. Process it to detect a hand.";
    }
});

// Process uploaded image
imageButton.addEventListener("click", async () => {
    if (!imageInput.files[0]) {
        prediction.textContent = "Please upload an image first.";
        return;
    }

    imageButton.disabled = true;
    prediction.textContent = "Checking image...";

    try {
        await imagePreview.decode();
        await detectFrame(
            imagePreview,
            imagePreview.naturalWidth,
            imagePreview.naturalHeight,
            "image"
        );
    } catch (error) {
        prediction.textContent = error.message || "Image processing failed.";
    } finally {
        imageButton.disabled = false;
    }
});

// Video upload
videoInput.addEventListener("change", () => {
    const file = videoInput.files[0];

    if (file) {
        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
        }
        previewUrl = URL.createObjectURL(file);
        videoPreview.src = previewUrl;
        videoPreview.style.display = "block";
        videoResults.hidden = true;
        prediction.textContent = "Video ready. Process it to detect hands.";
    }
});

// Process uploaded video
uploadButton.addEventListener("click", async () => {
    if (!videoInput.files[0]) {
        prediction.textContent = "Please upload a video first.";
        return;
    }

    uploadButton.disabled = true;
    handViews.style.display = "none";
    prediction.textContent = "Preparing video for hand detection...";

    try {
        await waitForVideoData(videoPreview);
        if (!Number.isFinite(videoPreview.duration) || videoPreview.duration <= 0) {
            throw new Error("The uploaded video has no valid duration.");
        }
        const sampleCount = Math.max(1, Math.ceil(videoPreview.duration));
        videoFrameResults.replaceChildren();
        videoResults.hidden = false;
        lastStreamLabels.video = null;
        let samplesWithHands = 0;

        for (let index = 0; index < sampleCount; index += 1) {
            const time = Math.min(index, Math.max(0, videoPreview.duration - 0.01));
            prediction.textContent = `Checking frame ${index + 1} of ${sampleCount} at ${formatTimestamp(time)}...`;
            if (Math.abs(videoPreview.currentTime - time) > 0.01) {
                await new Promise((resolve, reject) => {
                    const onSeeked = () => {
                        cleanup();
                        resolve();
                    };
                    const onError = () => {
                        cleanup();
                        reject(new Error("Could not seek through the video."));
                    };
                    const cleanup = () => {
                        videoPreview.removeEventListener("seeked", onSeeked);
                        videoPreview.removeEventListener("error", onError);
                    };

                    videoPreview.addEventListener("seeked", onSeeked, { once: true });
                    videoPreview.addEventListener("error", onError, { once: true });
                    videoPreview.currentTime = time;
                });
            }

            const result = await detectVideoFrame(videoPreview, "video");
            appendVideoFrameResult(videoPreview.currentTime, result);
            if (result.hand_detected) {
                samplesWithHands += 1;
            }
        }

        prediction.textContent = `Processed ${sampleCount} frames; hand detected in ${samplesWithHands}.`;
    } catch (error) {
        prediction.textContent = error.message || "Video processing failed.";
    } finally {
        uploadButton.disabled = false;
    }
});

// Live camera
cameraButton.addEventListener("click", async () => {
    if (cameraStream) {
        clearInterval(cameraInterval);
        cameraStream.getTracks().forEach((track) => track.stop());
        camera.srcObject = null;
        cameraStream = null;
        lastStreamLabels.webcam = null;
        cameraButton.textContent = "Start Camera";
        prediction.textContent = "Camera stopped.";
        return;
    }

    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
        lastStreamLabels.webcam = null;
        camera.srcObject = cameraStream;
        camera.style.display = "block";
        cameraButton.textContent = "Stop Camera";
        prediction.textContent = "Camera started. Detecting hands...";

        cameraInterval = setInterval(async () => {
            if (detectionInProgress || !camera.videoWidth) {
                return;
            }

            detectionInProgress = true;
            try {
                await detectVideoFrame(camera, "webcam");
            } catch (error) {
                prediction.textContent = error.message || "Hand detection failed.";
                clearInterval(cameraInterval);
            } finally {
                detectionInProgress = false;
            }
        }, 1000);
    } catch (error) {
        cameraStream = null;
        prediction.textContent = error.message || "Unable to access camera.";
    }
});

clearLettersButton.addEventListener("click", () => {
    letterStack.length = 0;
    lastStreamLabels.video = null;
    lastStreamLabels.webcam = null;
    renderLetterStack();
});

window.addEventListener("beforeunload", () => {
    clearInterval(cameraInterval);
    cameraStream?.getTracks().forEach((track) => track.stop());
});
