import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import sys
import tensorflow as tf
import numpy as np
from PIL import Image
import os

_vgg_model = None
_efficientnet_model = None

# Correct class mapping based on training data
BRAIN_CLASS = {
    0: "meningioma",
    1: "no tumor",
    2: "pituitary",
    3: "glioma"
}

IMG_SIZE = (224, 224)

def get_brain_model(model_name="vgg19"):
    """Load brain tumor model. Supports 'vgg19' and 'efficientnetv2b2'"""
    global _vgg_model, _efficientnet_model
    
    if model_name == "vgg19":
        if _vgg_model is None:
            model_path = os.path.join(
                "models",
                "weights",
                "brain_tumor_vgg19_model-2.keras"
            )
            _vgg_model = tf.keras.models.load_model(model_path)
        return _vgg_model, "vgg19"
    
    elif model_name == "efficientnetv2b2":
        if _efficientnet_model is None:
            model_path = os.path.join(
                "models",
                "weights",
                "brain_tumor_efficientnetV2B2_model.keras"
            )
            _efficientnet_model = tf.keras.models.load_model(model_path)
        return _efficientnet_model, "efficientnetv2b2"
    
    else:
        raise ValueError(f"Unknown model: {model_name}")


def preprocess_image(image_path, model_type="vgg19"):
    """Preprocess image using correct model-specific preprocessing"""
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    
    # Use model-specific preprocessing function
    if model_type == "vgg19":
        # VGG19 preprocessing: subtract ImageNet mean from BGR image
        img_array = tf.keras.applications.vgg19.preprocess_input(img_array)
    elif model_type == "efficientnetv2b2":
        # EfficientNetV2 preprocessing: normalize to [-1, 1]
        img_array = tf.keras.applications.efficientnet_v2.preprocess_input(img_array)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def brain_predict_image(image_path, model_name="vgg19"):
    """
    Predict brain tumor from image
    Returns: (class_index, confidence)
    Where class_index maps to: 0=meningioma, 1=no tumor, 2=pituitary, 3=glioma
    """
    model, model_type = get_brain_model(model_name)
    img = preprocess_image(image_path, model_type)
    
    preds = model.predict(img, verbose=0)
    pred_idx = int(np.argmax(preds))
    confidence = float(np.max(preds))
    
    return pred_idx, confidence
