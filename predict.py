import os
import argparse
import time
import numpy as np
import tensorflow as tf
from gradcam import get_gradcam_heatmap, save_and_overlay_gradcam

def load_and_preprocess_image(img_path, target_size=(224, 224)):
    """
    Loads and preprocesses a single image file for model prediction.
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found at path: {img_path}")
        
    # Read the image file
    img = tf.io.read_file(img_path)
    # Decode to RGB tensor (3 channels)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    # Resize image
    img = tf.image.resize(img, target_size)
    # Expand dimensions to create batch of size 1 (1, H, W, C)
    img = tf.expand_dims(img, axis=0)
    
    return img

def main():
    parser = argparse.ArgumentParser(description="Pneumonia Detection & Grad-CAM Inference Script")
    parser.add_argument("image_path", type=str, help="Path to the chest X-ray image file")
    parser.add_argument("--model_path", type=str, default="saved_models/pneumonia_classifier.keras", 
                        help="Path to the saved Keras model file")
    parser.add_argument("--output_cam", type=str, default=None, 
                        help="Path to save the Grad-CAM visualization image. Defaults to <image_name>_gradcam.png")
    args = parser.parse_args()

    # 1. Resolve paths
    project_root = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(project_root, args.model_path)
    image_path = os.path.abspath(args.image_path)
    
    # Define default output path for Grad-CAM
    if args.output_cam is None:
        base, ext = os.path.splitext(image_path)
        output_cam_path = f"{base}_gradcam.png"
    else:
        output_cam_path = os.path.abspath(args.output_cam)
    
    # 2. Check if model file exists
    if not os.path.exists(model_path):
        print(f"Error: Trained model file not found at '{args.model_path}'.")
        print("Please train the model first by running: python train.py")
        return
        
    print(f"Loading MobileNetV2 classifier model from: {args.model_path}...")
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # 3. Load and preprocess input image
    print(f"Processing image: {args.image_path}...")
    try:
        img_tensor = load_and_preprocess_image(image_path, target_size=(224, 224))
        
        print(f"\n[DEBUG] Image shape: {img_tensor.shape}")
        print(f"[DEBUG] Pixel value range (before model preprocessing): [{np.min(img_tensor):.2f}, {np.max(img_tensor):.2f}]")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # 4. Perform model prediction
    print("\nRunning classification...")
    start_pred_time = time.time()
    predictions = model.predict(img_tensor, verbose=0)[0]
    pred_time = time.time() - start_pred_time
    pred_index = np.argmax(predictions)
    confidence = predictions[pred_index] * 100
    
    print(f"[DEBUG] Raw predictions: NORMAL={predictions[0]:.4f}, PNEUMONIA={predictions[1]:.4f}")
    print(f"[DEBUG] Predicted index: {pred_index}")
    print(f"[DEBUG] Confidence: {confidence:.2f}%")
    
    # Label mapping (Index 0 = NORMAL, Index 1 = PNEUMONIA)
    label = "NORMAL" if pred_index == 0 else "PNEUMONIA"
    
    # 5. Generate Grad-CAM Heatmap & Save Overlay
    print("Generating Grad-CAM visualization...")
    try:
        heatmap = get_gradcam_heatmap(img_tensor, model, last_conv_layer_name="Conv_1", pred_index=pred_index)
        save_and_overlay_gradcam(image_path, heatmap, output_cam_path, alpha=0.4)
        gradcam_saved = True
    except Exception as e:
        print(f"Warning: Grad-CAM generation failed: {e}")
        gradcam_saved = False

    print("\n" + "=" * 50)
    print("               DIAGNOSTIC INFERENCE RESULT                 ")
    print("=" * 50)
    print(f"Image File:         {os.path.basename(image_path)}")
    print(f"Prediction:         {label}")
    print(f"Confidence Score:   {confidence:.2f}%")
    print(f"Prediction Time:    {pred_time:.4f} seconds")
    print(f"Probability Distribution:")
    print(f"  - NORMAL:         {predictions[0]:.4f}")
    print(f"  - PNEUMONIA:      {predictions[1]:.4f}")
    if gradcam_saved:
        print(f"Grad-CAM Image:     {os.path.relpath(output_cam_path, project_root)}")
    print("=" * 50)

if __name__ == '__main__':
    main()
