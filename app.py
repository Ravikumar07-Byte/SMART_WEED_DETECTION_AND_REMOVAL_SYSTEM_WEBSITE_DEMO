from flask import Flask, render_template, request
import os
from utils.detection import detect_image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    if file:
        input_path = os.path.join(UPLOAD_FOLDER, file.filename)
        output_path = os.path.join(RESULT_FOLDER, file.filename)

        file.save(input_path)

        weed_detected, detections = detect_image(input_path, output_path)

        return render_template(
            "result.html",
            image=file.filename,
            weed_detected=weed_detected,
            detections=detections
        )

    return "No file uploaded"

if __name__ == "__main__":
    app.run(debug=True)