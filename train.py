import os
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    balanced_accuracy_score, matthews_corrcoef
)
from dataset_loader import get_datasets

def build_mobilenetv2_model(image_size=(224, 224, 3)):
    """
    Builds the transfer learning model using MobileNetV2 as backbone
    and the specified classification head.
    """
    # Load MobileNetV2 base model with pre-trained ImageNet weights
    base_model = tf.keras.applications.MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=image_size
    )
    
    # Freeze the backbone initially
    base_model.trainable = False
    
    # Construct the classification head
    head_model = tf.keras.Sequential([
        tf.keras.layers.GlobalAveragePooling2D(name='global_average_pooling2d'),
        tf.keras.layers.BatchNormalization(name='batch_normalization'),
        tf.keras.layers.Dropout(0.5, name='dropout_1'),
        tf.keras.layers.Dense(128, activation='relu', name='dense_1'),
        tf.keras.layers.Dropout(0.3, name='dropout_2'),
        tf.keras.layers.Dense(2, activation='softmax', name='dense_output')
    ], name='classification_head')
    
    # Assemble the full model
    inputs = tf.keras.Input(shape=image_size)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    backbone_features = base_model(x, training=False)
    outputs = head_model(backbone_features)
    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_pneumonia_classifier")
    return model, base_model

def get_data_augmentation():
    """
    Defines the training data augmentation pipeline.
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomTranslation(height_factor=0.15, width_factor=0.15),
        tf.keras.layers.RandomBrightness(factor=0.2),
        tf.keras.layers.RandomContrast(factor=0.2)
    ], name="data_augmentation")

def calculate_class_weights(train_ds):
    """
    Calculates class weights to handle class imbalance.
    """
    class_counts = np.zeros(2)
    for _, labels in train_ds:
        class_counts += np.sum(labels.numpy(), axis=0)
    total = np.sum(class_counts)
    class_weights = {i: total / (2 * count) for i, count in enumerate(class_counts)}
    print("=" * 60)
    print("Calculated Class Weights:")
    print(f"  Class 0 (NORMAL): {class_weights[0]:.4f}")
    print(f"  Class 1 (PNEUMONIA): {class_weights[1]:.4f}")
    print("=" * 60)
    return class_weights

def save_plots(history_initial, history_finetune, save_dir):
    """
    Generates and saves training progress plots (accuracy and loss).
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Combine histories if fine-tuning was performed
    acc = history_initial.history['accuracy']
    val_acc = history_initial.history['val_accuracy']
    loss = history_initial.history['loss']
    val_loss = history_initial.history['val_loss']
    
    initial_epochs = len(acc)
    
    if history_finetune is not None:
        acc += history_finetune.history['accuracy']
        val_acc += history_finetune.history['val_accuracy']
        loss += history_finetune.history['loss']
        val_loss += history_finetune.history['val_loss']
        
    epochs_range = range(1, len(acc) + 1)
    
    # Save Accuracy Graph
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, acc, label='Training Accuracy', color='#4f46e5', linewidth=2)
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#10b981', linewidth=2)
    if history_finetune is not None:
        plt.axvline(x=initial_epochs, color='#f59e0b', linestyle='--', label='Start Fine-Tuning')
    plt.title('Training & Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'training_accuracy.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save Loss Graph
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, loss, label='Training Loss', color='#4f46e5', linewidth=2)
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='#ef4444', linewidth=2)
    if history_finetune is not None:
        plt.axvline(x=initial_epochs, color='#f59e0b', linestyle='--', label='Start Fine-Tuning')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'training_loss.png'), dpi=300, bbox_inches='tight')
    plt.close()

def save_misclassified_images(test_ds, model, save_dir):
    """
    Saves misclassified images with their true and predicted labels and confidence.
    """
    os.makedirs(save_dir, exist_ok=True)
    class_names = ['NORMAL', 'PNEUMONIA']
    
    idx = 0
    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        pred_indices = np.argmax(predictions, axis=1)
        true_indices = np.argmax(labels.numpy(), axis=1)
        
        for i in range(len(images)):
            if pred_indices[i] != true_indices[i]:
                img = images[i].numpy().astype('uint8')
                true_label = class_names[true_indices[i]]
                pred_label = class_names[pred_indices[i]]
                confidence = predictions[i][pred_indices[i]] * 100
                
                plt.figure(figsize=(8, 6))
                plt.imshow(img)
                plt.title(f"True: {true_label} | Pred: {pred_label}\nConfidence: {confidence:.2f}%")
                plt.axis('off')
                plt.savefig(os.path.join(save_dir, f"misclassified_{idx}.png"), dpi=200, bbox_inches='tight')
                plt.close()
                idx += 1
    print(f"Saved {idx} misclassified images to {save_dir}")

def main():
    parser = argparse.ArgumentParser(description="MobileNetV2 Transfer Learning for Pneumonia Classification")
    parser.add_argument("--epochs", type=int, default=30, help="Epochs for initial training phase")
    parser.add_argument("--ft_epochs", type=int, default=20, help="Epochs for fine-tuning phase")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    args = parser.parse_args()
    
    # Start timing
    start_total_time = time.time()
    
    # Load Datasets
    print("Loading datasets...")
    train_ds, val_ds, test_ds, metadata = get_datasets(image_size=(224, 224), batch_size=args.batch_size)
    project_root = metadata['project_root']
    
    # Apply data augmentation to training split only
    data_aug = get_data_augmentation()
    train_ds = train_ds.map(lambda x, y: (data_aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    
    # Calculate class weights
    class_weights = calculate_class_weights(train_ds)
    
    # Build Model
    print("\nBuilding MobileNetV2 Transfer Learning Model...")
    model, base_model = build_mobilenetv2_model()
    model.summary()
    
    # Define save paths
    save_models_dir = os.path.join(project_root, 'saved_models')
    os.makedirs(save_models_dir, exist_ok=True)
    best_model_path = os.path.join(save_models_dir, 'pneumonia_classifier.keras')
    
    logs_dir = os.path.join(project_root, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    
    plots_dir = os.path.join(project_root, 'static', 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    results_dir = os.path.join(project_root, 'results')
    misclassified_dir = os.path.join(results_dir, 'misclassified')
    os.makedirs(misclassified_dir, exist_ok=True)
    
    # Setup Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3),
        tf.keras.callbacks.ModelCheckpoint(filepath=best_model_path, monitor='val_loss', save_best_only=True),
        tf.keras.callbacks.CSVLogger(filename=os.path.join(project_root, 'training_log.csv'), append=True)
    ]
    
    # Phase 1: Train classification head (backbone frozen)
    print("\n=== PHASE 1: Training Classification Head (Backbone Frozen) ===")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc')
        ]
    )
    
    start_train_time = time.time()
    history_initial = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights
    )
    train_time_initial = time.time() - start_train_time
    
    # Phase 2: Fine-tune backbone (unfreeze last 30 layers)
    history_finetune = None
    if args.ft_epochs > 0:
        print("\n=== PHASE 2: Fine-Tuning Backbone (Unfreezing last 30 layers) ===")
        base_model.trainable = True
        
        # Freeze all layers of MobileNetV2 except the last 30 layers
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        # Explicitly freeze BatchNormalization layers to preserve mean/variance stats
        for layer in base_model.layers[-30:]:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
                
        # Re-compile model with smaller fine-tuning learning rate
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        
        start_ft_time = time.time()
        history_finetune = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.ft_epochs,
            callbacks=callbacks,
            class_weight=class_weights
        )
        train_time_ft = time.time() - start_ft_time
    else:
        train_time_ft = 0
        
    total_train_time = time.time() - start_train_time
    print(f"\nTotal Training Time: {total_train_time:.2f} seconds")
    
    # Save training curves
    print(f"\nSaving training progress plots to {os.path.relpath(plots_dir, project_root)}...")
    save_plots(history_initial, history_finetune, plots_dir)
    
    # Evaluate on Test Dataset
    print("\n=== Evaluating model performance on test set ===")
    # Load the best saved model weights from ModelCheckpoint callback
    if os.path.exists(best_model_path):
        print(f"Loading best weights from checkpoint: {os.path.basename(best_model_path)}")
        model = tf.keras.models.load_model(best_model_path)
        
    y_true = []
    y_pred_probs = []
    start_pred_time = time.time()
    for x, y in test_ds:
        preds = model.predict(x, verbose=0)
        y_true.extend(y.numpy())
        y_pred_probs.extend(preds)
    total_pred_time = time.time() - start_pred_time
    
    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    y_true_indices = np.argmax(y_true, axis=1)
    y_pred_indices = np.argmax(y_pred_probs, axis=1)
    
    # Calculate all metrics
    accuracy = accuracy_score(y_true_indices, y_pred_indices)
    balanced_acc = balanced_accuracy_score(y_true_indices, y_pred_indices)
    precision = precision_score(y_true_indices, y_pred_indices)
    recall = recall_score(y_true_indices, y_pred_indices)
    f1 = f1_score(y_true_indices, y_pred_indices)
    mcc = matthews_corrcoef(y_true_indices, y_pred_indices)
    
    tn, fp, fn, tp = confusion_matrix(y_true_indices, y_pred_indices).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    fpr, tpr, _ = roc_curve(y_true_indices, y_pred_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    
    # Print detailed metrics
    print("\n" + "=" * 60)
    print("                    DETAILED EVALUATION METRICS                  ")
    print("=" * 60)
    print(f"Accuracy:              {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Balanced Accuracy:     {balanced_acc:.4f} ({balanced_acc*100:.2f}%)")
    print(f"Precision:             {precision:.4f}")
    print(f"Recall (Sensitivity):  {recall:.4f}")
    print(f"Specificity:           {specificity:.4f}")
    print(f"F1 Score:              {f1:.4f}")
    print(f"MCC:                   {mcc:.4f}")
    print(f"ROC AUC:               {roc_auc:.4f}")
    print("-" * 60)
    print("Confusion Matrix:")
    print(f"  TN: {tn} | FP: {fp}")
    print(f"  FN: {fn} | TP: {tp}")
    print("-" * 60)
    print("Classification Report:")
    print(classification_report(y_true_indices, y_pred_indices, target_names=['NORMAL', 'PNEUMONIA']))
    print("=" * 60)
    
    # Save Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_true_indices, y_pred_indices)
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['NORMAL', 'PNEUMONIA'])
    plt.yticks(tick_marks, ['NORMAL', 'PNEUMONIA'])
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save ROC Curve Plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='#4f46e5', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='#ef4444', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(plots_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save misclassified images
    print("\nSaving misclassified images...")
    save_misclassified_images(test_ds, model, misclassified_dir)
    
    # Calculate model size
    model_size_mb = os.path.getsize(best_model_path) / (1024 * 1024)
    print(f"\nModel Size: {model_size_mb:.2f} MB")
    
    # Generate final report
    report_path = os.path.join(results_dir, 'final_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("                  FINAL TRAINING REPORT                      \n")
        f.write("=" * 60 + "\n\n")
        
        f.write("1. DATASET SUMMARY\n")
        f.write("-" * 60 + "\n")
        for split_name, split_info in metadata['splits'].items():
            f.write(f"{split_name.capitalize()}: NORMAL={split_info['normal_count']}, PNEUMONIA={split_info['pneumonia_count']}, Total={split_info['total_count']}\n")
        f.write("\n")
        
        f.write("2. TRAINING SUMMARY\n")
        f.write("-" * 60 + "\n")
        f.write(f"Initial Training Epochs: {args.epochs}\n")
        f.write(f"Fine Tuning Epochs: {args.ft_epochs}\n")
        f.write(f"Total Training Time: {total_train_time:.2f} seconds\n")
        f.write(f"Model Size: {model_size_mb:.2f} MB\n")
        f.write("\n")
        
        f.write("3. EVALUATION METRICS (TEST SET)\n")
        f.write("-" * 60 + "\n")
        f.write(f"Accuracy:              {accuracy:.4f} ({accuracy*100:.2f}%)\n")
        f.write(f"Balanced Accuracy:     {balanced_acc:.4f} ({balanced_acc*100:.2f}%)\n")
        f.write(f"Precision:             {precision:.4f}\n")
        f.write(f"Recall (Sensitivity):  {recall:.4f}\n")
        f.write(f"Specificity:           {specificity:.4f}\n")
        f.write(f"F1 Score:              {f1:.4f}\n")
        f.write(f"MCC:                   {mcc:.4f}\n")
        f.write(f"ROC AUC:               {roc_auc:.4f}\n")
        f.write(f"Confusion Matrix:      TN={tn}, FP={fp}, FN={fn}, TP={tp}\n")
        f.write("\n")
        
        f.write("4. TIMING\n")
        f.write("-" * 60 + "\n")
        f.write(f"Total Training Time:    {total_train_time:.2f} seconds\n")
        f.write(f"Average Prediction Time: {total_pred_time / len(y_true_indices):.6f} seconds per image\n")
        f.write("=" * 60 + "\n")
    
    print(f"\nFinal report saved to: {os.path.relpath(report_path, project_root)}")

if __name__ == '__main__':
    main()
