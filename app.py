import os
import time
import tensorflow as tf
import numpy as np
from flask import Flask, render_template, request, jsonify
from dataset_detector import detect_dataset
from predict import load_and_preprocess_image
from gradcam import get_gradcam_heatmap, save_and_overlay_gradcam

app = Flask(__name__)

# Initialize global model variables
model = None
model_loaded = False
model_error_msg = ""

# Resolve paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'saved_models', 'pneumonia_classifier.keras')
UPLOAD_DIR = os.path.join(PROJECT_ROOT, 'static', 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Preload the model on startup if it exists
if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        model_loaded = True
        model_rel_path = os.path.relpath(MODEL_PATH, PROJECT_ROOT)
        print(f"Flask backend: Successfully preloaded classifier model from {model_rel_path}")
    except Exception as e:
        model_loaded = False
        model_error_msg = str(e)
        model_rel_path = os.path.relpath(MODEL_PATH, PROJECT_ROOT)
        print(f"Flask backend: Failed to load model on startup {model_rel_path}: {e}")
else:
    model_error_msg = "Trained model file not found. Please train the model by running 'python train.py'."
    print("Flask backend: Warning: Trained model file not found.")

@app.route('/')
def index():
    # 1. Fetch dataset metadata dynamically using the auto-detection module
    dataset_detected = True
    dataset_metadata = {}
    try:
        dataset_metadata = detect_dataset()
    except Exception as e:
        dataset_detected = False
        print(f"Error auto-detecting dataset for dashboard: {e}")

    # 2. Render frontend template with metadata
    return render_template(
        'index.html',
        dataset_detected=dataset_detected,
        metadata=dataset_metadata,
        model_loaded=model_loaded,
        model_error=model_error_msg
    )

@app.route('/predict', methods=['POST'])
def predict_image():
    global model, model_loaded, model_error_msg
    
    # 1. Verify model is loaded
    if not model_loaded:
        if os.path.exists(MODEL_PATH):
            try:
                model = tf.keras.models.load_model(MODEL_PATH)
                model_loaded = True
                model_error_msg = ""
            except Exception as e:
                return jsonify({'status': 'error', 'message': f"Model found but failed to load: {e}"}), 500
        else:
            return jsonify({'status': 'error', 'message': model_error_msg}), 400

    # 2. Check upload file
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': 'No file part in the request'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No image selected for upload'}), 400

    # 3. Process image and overlay Grad-CAM
    try:
        # Save original file to uploads directory
        original_filepath = os.path.join(UPLOAD_DIR, file.filename)
        file.save(original_filepath)
        
        # Load and scale image tensor
        img_tensor = load_and_preprocess_image(original_filepath, target_size=(224, 224))
        
        # Perform prediction
        start_pred_time = time.time()
        predictions = model.predict(img_tensor, verbose=0)[0]
        pred_time = time.time() - start_pred_time
        pred_index = np.argmax(predictions)
        confidence = float(predictions[pred_index] * 100)
        
        # Label mapping (Index 0 = NORMAL, Index 1 = PNEUMONIA)
        label = "NORMAL" if pred_index == 0 else "PNEUMONIA"
        
        # Define path for Grad-CAM overlay file
        gradcam_filename = "gradcam_" + file.filename
        gradcam_filepath = os.path.join(UPLOAD_DIR, gradcam_filename)
        
        # Generate Grad-CAM Heatmap & Save Overlay
        gradcam_url = ""
        try:
            heatmap = get_gradcam_heatmap(img_tensor, model, last_conv_layer_name="Conv_1", pred_index=pred_index)
            save_and_overlay_gradcam(original_filepath, heatmap, gradcam_filepath, alpha=0.4)
            gradcam_url = f"/static/uploads/{gradcam_filename}"
        except Exception as e:
            print(f"Warning: Grad-CAM generation failed for app.py: {e}")
            
        return jsonify({
            'status': 'success',
            'prediction': label,
            'confidence': round(confidence, 2),
            'probability_normal': round(float(predictions[0]), 4),
            'probability_pneumonia': round(float(predictions[1]), 4),
            'prediction_time': round(pred_time, 4),
            'gradcam_url': gradcam_url,
            'original_url': f"/static/uploads/{file.filename}"
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f"Prediction failed: {str(e)}"}), 500

if __name__ == '__main__':
    # Run server locally on default port 5000
    app.run(debug=True, port=5000)
