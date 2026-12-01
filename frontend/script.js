
const videoInput = document.getElementById("videoInput");
const videoPreview = document.getElementById("videoPreview");
const camera = document.getElementById("camera");
const prediction = document.getElementById("prediction");

// Video upload
videoInput.addEventListener("change", () => {
    const file = videoInput.files[0];

    if (file) {
        videoPreview.src = URL.createObjectURL(file);
        videoPreview.style.display = "block";
        prediction.textContent = "Video ready to process.";
    }
});

// Process uploaded video
document.getElementById("uploadBtn").addEventListener("click", () => {
    if (!videoInput.files[0]) {
        prediction.textContent = "Please upload a video first.";
        return;
    }

    prediction.textContent = "Video processing will be implemented.";
});

// Live camera
document.getElementById("cameraBtn").addEventListener("click", async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: true
        });

        camera.srcObject = stream;
        camera.style.display = "block";

        prediction.textContent = "Camera started. Waiting for recognition...";
    } catch (error) {
        prediction.textContent = "Unable to access camera.";
    }
});
