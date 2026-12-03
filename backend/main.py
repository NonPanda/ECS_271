"""
from flask import Flask
from flask_cors import CORS
import os

app=Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return "Hello, World!"

if __name__=="__main__":
    app.run(debug=True)
"""


from flask import Flask, jsonify
from flask_cors import CORS

from CNN_model import load_cnn

app = Flask(__name__)
CORS(app)

# Load trained CNN
model, class_names, device = load_cnn()


@app.route('/')
def index():
    return "ASL Recognition Backend is Running!"


@app.route('/health')
def health():
    return jsonify({
        "status": "running",
        "model_loaded": model is not None,
        "device": str(device),
        "num_classes": len(class_names)
    })


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
