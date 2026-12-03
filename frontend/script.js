
const videoInput = document.getElementById("videoInput");
const videoPreview = document.getElementById("videoPreview");
const camera = document.getElementById("camera");
const prediction = document.getElementById("prediction");
const handCrop = document.getElementById("handCrop");
const uploadButton = document.getElementById("uploadBtn");
const cameraButton = document.getElementById("cameraBtn");
let cameraStream;
let cameraInterval;
let detectionInProgress = false;
let previewUrl;

function showDetection(result) {
    if (result.hand_detected) {
        prediction.textContent = "Hand detected.";
        handCrop.src = result.crop;
        handCrop.style.display = "block";
    } else {
        prediction.textContent = "No hand detected.";
        handCrop.removeAttribute("src");
        handCrop.style.display = "none";
    }
}

async function detectVideoFrame(video) {
    console.log("Detecting hand in video frame...");
    if (!video.videoWidth || !video.videoHeight) {
        throw new Error("The video frame is not ready.");
    }

    const frameCanvas = document.createElement("canvas");
    frameCanvas.width = video.videoWidth;
    frameCanvas.height = video.videoHeight;
    const frameContext = frameCanvas.getContext("2d");
    if (!frameContext) {
        throw new Error("Could not prepare a video frame for detection.");
    }
    frameContext.drawImage(video, 0, 0, frameCanvas.width, frameCanvas.height);

    const response = await fetch("http://127.0.0.1:5000/api/detect", {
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
    return result.hand_detected;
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
    handCrop.style.display = "none";
    prediction.textContent = "Preparing video for hand detection...";

    try {
        await waitForVideoData(videoPreview);
        if (!Number.isFinite(videoPreview.duration) || videoPreview.duration <= 0) {
            throw new Error("The uploaded video has no valid duration.");
        }
        const sampleCount = Math.min(30, Math.max(1, Math.ceil(videoPreview.duration)));
        const interval = sampleCount === 1 ? 0 : videoPreview.duration / sampleCount;
        let samplesWithHands = 0;

        for (let index = 0; index < sampleCount; index += 1) {
            const time = Math.min(index * interval, Math.max(0, videoPreview.duration - 0.01));
            prediction.textContent = `Checking frame ${index + 1} of ${sampleCount}...`;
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

            if (await detectVideoFrame(videoPreview)) {
                samplesWithHands += 1;
            }
        }

        prediction.textContent = `Hand detected in ${samplesWithHands} of ${sampleCount} sampled frames.`;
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
        cameraButton.textContent = "Start Camera";
        prediction.textContent = "Camera stopped.";
        return;
    }

    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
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
                await detectVideoFrame(camera);
            } catch (error) {
                prediction.textContent = error.message || "Hand detection failed.";
                clearInterval(cameraInterval);
            } finally {
                detectionInProgress = false;
            }
        }, 700);
    } catch (error) {
        cameraStream = null;
        prediction.textContent = error.message || "Unable to access camera.";
    }
});

window.addEventListener("beforeunload", () => {
    clearInterval(cameraInterval);
    cameraStream?.getTracks().forEach((track) => track.stop());
});
