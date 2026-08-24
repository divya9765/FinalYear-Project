import os
import numpy as np
import tensorflow as tf
import cv2

def get_gradcam_heatmap(img_array, model, last_conv_layer_name="Conv_1", pred_index=None):
    """
    Computes the Grad-CAM heatmap for a given input image and model.
    """
    # 1. Locate the MobileNetV2 backbone layer in the model
    base_model_layer = None
    base_model_index = -1
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) or 'mobilenetv2' in layer.name.lower():
            base_model_layer = layer
            base_model_index = i
            break
            
    if base_model_layer is None:
        # Fallback to model itself if backbone is not nested
        base_model_layer = model

    # 2. Reconstruct the classification head model dynamically
    if base_model_index != -1:
        head_input = tf.keras.Input(shape=base_model_layer.output_shape[1:])
        x = head_input
        for layer in model.layers[base_model_index + 1:]:
            x = layer(x)
        head_model = tf.keras.Model(head_input, x)
    else:
        raise ValueError("Could not locate MobileNetV2 backbone model layer.")

    # 3. Create a gradient model from the backbone input to its last conv layer and output
    conv_output = base_model_layer.get_layer(last_conv_layer_name).output
    base_grad_model = tf.keras.Model(base_model_layer.inputs, [conv_output, base_model_layer.output])

    # 4. Compute gradients under tf.GradientTape
    with tf.GradientTape() as tape:
        # Preprocess input image to [-1, 1] range required by MobileNetV2
        preprocessed_img = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        
        # Extract last conv layer features and backbone output
        conv_outputs, backbone_outputs = base_grad_model(preprocessed_img)
        
        # Run classification head
        predictions = head_model(backbone_outputs)
        
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
            
        loss = predictions[:, pred_index]

    # Calculate gradients of predictions with respect to conv outputs
    grads = tape.gradient(loss, conv_outputs)

    # Global average pooling of gradients (channel-wise importance)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the channels of the feature map by the gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Apply ReLU to keep positive contributions only and normalize heatmap
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    return heatmap.numpy()

def save_and_overlay_gradcam(img_path, heatmap, output_path, alpha=0.4):
    """
    Overlays the Grad-CAM heatmap on the original chest X-ray image and saves it.
    """
    # Load original image using cv2.imdecode to handle non-ASCII paths
    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Original image not found at path: {img_path}")

    # Resize heatmap to match original image dimensions
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    # Convert heatmap to [0, 255] range
    heatmap = np.uint8(255 * heatmap)

    # Apply JET colormap to convert single-channel heatmap to BGR
    color_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Superimpose heatmap onto original image
    overlaid_img = color_heatmap * alpha + img
    overlaid_img = np.clip(overlaid_img, 0, 255).astype(np.uint8)

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Write overlaid image using cv2.imencode to handle non-ASCII paths
    ext = os.path.splitext(output_path)[1]
    is_success, buffer = cv2.imencode(ext, overlaid_img)
    if is_success:
        buffer.tofile(output_path)
    else:
        raise IOError(f"Could not write image to path: {output_path}")
    return output_path
