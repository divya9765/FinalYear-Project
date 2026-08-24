import os
import time
import numpy as np
import tensorflow as tf
from gradcam import get_gradcam_heatmap, save_and_overlay_gradcam
from dataset_loader import get_datasets
from dataset_detector import detect_dataset

def main():
    print("=" * 60)
    print("Starting Comprehensive Prediction Debugging")
    print("=" * 60)
    
    # Step 1: Verify dataset detection and class mapping
    print("\nStep 1: Verifying Dataset and Class Labels")
    print("-" * 60)
    metadata = detect_dataset()
    print("Dataset metadata:")
    print(f"  Train root: {metadata['splits']['train']['root']}")
    print(f"  Train normal count: {metadata['splits']['train']['normal_count']}")
    print(f"  Train pneumonia count: {metadata['splits']['train']['pneumonia_count']}")
    
    # Load a small portion of the dataset to check class names
    train_ds, val_ds, test_ds, _ = get_datasets(image_size=(224,224), batch_size=1, verbose=False)
    print("\nChecking dataset class names from get_datasets:")
    # Get one batch to inspect
    for images, labels in train_ds.take(1):
        print(f"  Image shape: {images.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Labels (one-hot): {labels.numpy()}")
        break
    
    # Step 2: Load model
    print("\nStep 2: Loading Model")
    print("-" * 60)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved_models', 'pneumonia_classifier.keras')
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        return
    model = tf.keras.models.load_model(model_path)
    model.summary()
    
    # Step 3: Check preprocessing
    print("\nStep 3: Verifying Preprocessing Pipeline")
    print("-" * 60)
    # Check how MobileNetV2 preprocesses inputs
    test_input = tf.random.uniform((1, 224, 224, 3), 0, 255, dtype=tf.float32)
    preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(test_input)
    print(f"  Input range (0-255): [{tf.reduce_min(test_input):.2f}, {tf.reduce_max(test_input):.2f}]")
    print(f"  Preprocessed range: [{tf.reduce_min(preprocessed):.2f}, {tf.reduce_max(preprocessed):.2f}]")
    
    # Step 4: Test model on test images
    print("\nStep 4: Testing Model on Test Dataset")
    print("-" * 60)
    
    # Collect results
    all_true = []
    all_pred = []
    all_pred_probs = []
    
    # Get test dataset file paths (we'll use image_dataset_from_directory to get file paths)
    project_root = metadata['project_root']
    test_info = metadata['splits']['test']
    test_root = os.path.join(project_root, test_info['root'])
    normal_class = os.path.basename(test_info['normal'])
    pneumonia_class = os.path.basename(test_info['pneumonia'])
    class_names = [normal_class, pneumonia_class]
    
    # Load test dataset with file paths (trick to get file paths)
    test_ds_with_paths = tf.keras.utils.image_dataset_from_directory(
        test_root,
        labels='inferred',
        label_mode='categorical',
        class_names=class_names,
        image_size=(224,224),
        batch_size=1,
        shuffle=False,
        seed=42
    )
    
    # Create a list of file paths manually
    file_paths = []
    # First normal, then pneumonia
    normal_dir = os.path.join(test_root, normal_class)
    pneumonia_dir = os.path.join(test_root, pneumonia_class)
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        file_paths.extend([os.path.join(normal_dir, f) for f in os.listdir(normal_dir) if f.lower().endswith(ext)])
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        file_paths.extend([os.path.join(pneumonia_dir, f) for f in os.listdir(pneumonia_dir) if f.lower().endswith(ext)])
    print(f"Found {len(file_paths)} test images")
    
    # Test 10 NORMAL and 10 PNEUMONIA images
    normal_count = 0
    pneumonia_count = 0
    results = []
    misclassified_dir = os.path.join(project_root, 'results', 'misclassified')
    os.makedirs(misclassified_dir, exist_ok=True)
    
    # Load images one by one instead of using dataset for file path matching
    for idx, img_path in enumerate(file_paths):
        # Get true label
        if normal_class in img_path:
            true_idx = 0
        else:
            true_idx =1
        true_label = class_names[true_idx]
        
        # Skip if we already have enough of this class
        if true_label == normal_class and normal_count >= 10:
            continue
        if true_label == pneumonia_class and pneumonia_count >=10:
            continue
        
        # Count
        if true_label == normal_class:
            normal_count +=1
        else:
            pneumonia_count +=1
        
        # Preprocess and predict
        print(f"\nTesting image {idx}: {os.path.basename(img_path)}")
        print(f"  True label: {true_label} (index {true_idx})")
        
        # Load image properly
        img = tf.io.read_file(img_path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (224,224))
        img = tf.expand_dims(img, axis=0)
        
        print(f"  Image shape: {img.shape}")
        print(f"  Pixel range: [{tf.reduce_min(img):.2f}, {tf.reduce_max(img):.2f}]")
        
        # Predict
        start_time = time.time()
        predictions = model.predict(img, verbose=0)[0]
        pred_time = time.time() - start_time
        pred_idx = np.argmax(predictions)
        pred_label = class_names[pred_idx]
        confidence = predictions[pred_idx] *100
        
        print(f"  Raw predictions: NORMAL={predictions[0]:.4f}, PNEUMONIA={predictions[1]:.4f}")
        print(f"  Predicted label: {pred_label} (index {pred_idx})")
        print(f"  Confidence: {confidence:.2f}%")
        print(f"  Prediction time: {pred_time:.4f}s")
        
        all_true.append(true_idx)
        all_pred.append(pred_idx)
        all_pred_probs.append(predictions)
        
        # Save result
        results.append({
            'file_name': os.path.basename(img_path),
            'true_label': true_label,
            'pred_label': pred_label,
            'prob_normal': float(predictions[0]),
            'prob_pneumonia': float(predictions[1]),
            'confidence': float(confidence)
        })
        
        # Save misclassified image
        if true_idx != pred_idx:
            print(f"  MISCLASSIFIED!")
            save_misclassified_path = os.path.join(misclassified_dir, f"misclassified_{os.path.basename(img_path)}")
            try:
                heatmap = get_gradcam_heatmap(images, model, last_conv_layer_name="Conv_1", pred_index=pred_idx)
                save_and_overlay_gradcam(img_path, heatmap, save_misclassified_path, alpha=0.4)
            except Exception as e:
                print(f"  Warning: Grad-CAM save failed: {e}")
        
        if normal_count >=10 and pneumonia_count >=10:
            break
    
    # Step 5: Analyze results
    print("\nStep 5: Analyzing Results")
    print("-" * 60)
    
    # Convert to numpy
    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    all_pred_probs = np.array(all_pred_probs)
    
    # Check bias
    pred_normal_count = np.sum(all_pred == 0)
    pred_pneumonia_count = np.sum(all_pred == 1)
    total_pred = len(all_pred)
    print(f"Total predictions: {total_pred}")
    print(f"Predicted NORMAL: {pred_normal_count} ({pred_normal_count/total_pred*100:.2f}%)")
    print(f"Predicted PNEUMONIA: {pred_pneumonia_count} ({pred_pneumonia_count/total_pred*100:.2f}%)")
    
    if pred_pneumonia_count / total_pred > 0.95:
        print("\n" + "="*60)
        print("WARNING: MODEL IS HEAVILY BIASED TOWARDS PNEUMONIA!")
        print("="*60)
        print("Likely causes:")
        print("  1. Severe class imbalance in training data")
        print("  2. Class weights not applied correctly during training")
        print("  3. Model not trained for enough epochs")
        print("  4. Preprocessing mismatch between training and prediction")
        print("  5. Validation set was too small, leading to poor early stopping")
        print("="*60)
    
    # Calculate accuracy per class
    from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score
    cm = confusion_matrix(all_true, all_pred)
    print("\nConfusion Matrix:")
    print(f"  TN: {cm[0][0]}, FP: {cm[0][1]}")
    print(f"  FN: {cm[1][0]}, TP: {cm[1][1]}")
    
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    print(f"\nFalse Positive Rate (FPR): {fpr:.4f}")
    print(f"False Negative Rate (FNR): {fnr:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(all_true, all_pred, target_names=class_names))
    
    balanced_acc = balanced_accuracy_score(all_true, all_pred)
    print(f"\nBalanced Accuracy: {balanced_acc:.4f}")
    
    # Save report
    report_path = os.path.join(project_root, 'results', 'prediction_report.csv')
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    import csv
    with open(report_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['file_name', 'true_label', 'pred_label', 'prob_normal', 'prob_pneumonia', 'confidence'])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nPrediction report saved to: {report_path}")
    
    print("\n" + "="*60)
    print("Debugging Complete!")
    print("="*60)


if __name__ == "__main__":
    main()

