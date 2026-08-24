import os
import tensorflow as tf
from dataset_detector import detect_dataset, print_summary

def get_datasets(image_size=(224, 224), batch_size=32, verbose=True, validation_split=0.2):
    """
    Automatically detects the dataset and loads train, validation, and test splits
    as optimized tf.data.Dataset objects. If validation split has too few samples,
    creates new validation split from training data.
    
    Args:
        image_size (tuple): Target size for images (height, width).
        batch_size (int): Size of batches.
        verbose (bool): Whether to print the detection summary.
        validation_split (float): Fraction of training data to use as validation if original validation is too small.
        
    Returns:
        tuple: (train_ds, val_ds, test_ds, metadata)
    """
    # 1. Run auto-detection
    metadata = detect_dataset()
    if verbose:
        print_summary(metadata)
        
    project_root = metadata['project_root']
    val_split_info = metadata['splits']['validation']
    
    # Check if original validation split is too small (<100 total samples)
    total_val_samples = val_split_info['normal_count'] + val_split_info['pneumonia_count']
    use_synthetic_val = total_val_samples < 100
    
    if use_synthetic_val:
        print("=" * 60)
        print("WARNING: Original validation split has too few samples")
        print(f"Total validation images: {total_val_samples} (Threshold: 100)")
        print("Creating new validation split from training dataset using:")
        print(f"  validation_split = {validation_split}")
        print("=" * 60)
    
    # 2. Extract split configurations and load using Keras image utilities
    train_split_info = metadata['splits']['train']
    test_split_info = metadata['splits']['test']
    
    # Get class names from training set for consistency
    normal_class_name = os.path.basename(train_split_info['normal'])
    pneumonia_class_name = os.path.basename(train_split_info['pneumonia'])
    class_names = [normal_class_name, pneumonia_class_name]
    
    datasets = {}
    
    # Load training dataset
    train_root_abs = os.path.join(project_root, train_split_info['root'])
    if verbose:
        print(f"Loading train split from {train_split_info['root']} with classes {class_names}...")
    
    if use_synthetic_val:
        # Load training with split
        full_train_ds = tf.keras.utils.image_dataset_from_directory(
            train_root_abs,
            labels='inferred',
            label_mode='categorical',
            class_names=class_names,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=True,
            seed=42
        )
        # Calculate split sizes
        full_train_size = tf.data.experimental.cardinality(full_train_ds).numpy() * batch_size
        train_size = int(full_train_size * (1 - validation_split))
        val_size = full_train_size - train_size
        # Split datasets
        train_ds = full_train_ds.take(int(full_train_size // batch_size * (1 - validation_split)))
        val_ds = full_train_ds.skip(int(full_train_size // batch_size * (1 - validation_split)))
    else:
        # Load separate splits
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_root_abs,
            labels='inferred',
            label_mode='categorical',
            class_names=class_names,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=True,
            seed=42
        )
        val_root_abs = os.path.join(project_root, val_split_info['root'])
        if verbose:
            print(f"Loading validation split from {val_split_info['root']} with classes {class_names}...")
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_root_abs,
            labels='inferred',
            label_mode='categorical',
            class_names=class_names,
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False,
            seed=42
        )
    
    # Load test dataset
    test_root_abs = os.path.join(project_root, test_split_info['root'])
    if verbose:
        print(f"Loading test split from {test_split_info['root']} with classes {class_names}...")
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_root_abs,
        labels='inferred',
        label_mode='categorical',
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
        seed=42
    )
    
    # 3. Apply performance optimization pipelines
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return train_ds, val_ds, test_ds, metadata

if __name__ == '__main__':
    # Simple verification execution
    try:
        train_ds, val_ds, test_ds, meta = get_datasets(verbose=True)
        print("\nDataset verification successful!")
        for split, ds in [('Train', train_ds), ('Validation', val_ds), ('Test', test_ds)]:
            # Get first batch
            for x, y in ds.take(1):
                print(f"{split} Batch - Images shape: {x.shape}, Labels shape: {y.shape}")
                break
    except Exception as e:
        import sys
        print(f"Error loading datasets: {e}", file=sys.stderr)
        sys.exit(1)
