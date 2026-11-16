"""
AI Image Classification Module.
Wraps TensorFlow/Keras MobileNetV2-based model for e-waste classification.
Provides a graceful fallback when no trained model is available.
"""

import os
import logging
from PIL import Image

logger = logging.getLogger(__name__)

# ── Class labels matching the 10 training classes ─────────────
CLASS_LABELS = [
    'Laptop', 'Mobile', 'Motherboard', 'Charger', 'Keyboard',
    'Iron', 'Copper', 'Aluminium', 'Plastic', 'Steel',
]

# ── Map predicted class → item_name in the item_types table ──
LABEL_TO_ITEM_NAME = {
    'Laptop':      'Laptop',
    'Mobile':      'Mobile Phone',
    'Motherboard': 'Motherboard',
    'Charger':     'Charger',
    'Keyboard':    'Keyboard',
    'Iron':        'Iron',
    'Copper':      'Copper',
    'Aluminium':   'Aluminium',
    'Plastic':     'Plastic',
    'Steel':       'Steel',
}

# ── Model path ────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'ewaste_model.keras')

# Lazy-loaded model singleton
_model = None
_model_loaded = False


def is_model_available():
    """Check whether the trained model file exists on disk."""
    return os.path.isfile(MODEL_PATH)


def _load_model():
    """Load the Keras model once. Returns None if not available."""
    global _model, _model_loaded
    if _model_loaded:
        return _model
    _model_loaded = True

    if not is_model_available():
        logger.warning("AI model not found at %s — classification disabled.", MODEL_PATH)
        return None

    try:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
        logger.info("AI model loaded successfully from %s", MODEL_PATH)
        return _model
    except Exception as e:
        logger.error("Failed to load AI model: %s", e)
        return None


def classify_image(image_path):
    """
    Classify a scrap/e-waste image.

    Args:
        image_path: Absolute path to the uploaded image file.

    Returns:
        dict with keys:
            'success':     bool — True if AI prediction was made.
            'predicted':   str  — Predicted class label (e.g. 'Laptop').
            'item_name':   str  — Matching item_types.item_name.
            'confidence':  float — Confidence percentage (0-100).
            'all_scores':  list[dict] — All classes with scores.
            'model_available': bool — Whether the model file exists.
        On failure, 'success' is False and 'error' describes the problem.
    """
    model = _load_model()

    if model is None:
        return {
            'success': False,
            'model_available': False,
            'error': 'AI model is not available. Please use manual category selection.',
        }

    try:
        import numpy as np
        from tensorflow.keras.preprocessing import image as keras_image

        # Preprocess: resize to 224×224, normalize to [0, 1]
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img, dtype='float32') / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = model.predict(img_array, verbose=0)
        scores = predictions[0]

        top_idx = int(np.argmax(scores))
        top_label = CLASS_LABELS[top_idx]
        top_confidence = float(scores[top_idx]) * 100

        all_scores = [
            {'label': CLASS_LABELS[i], 'score': float(scores[i]) * 100}
            for i in range(len(CLASS_LABELS))
        ]
        all_scores.sort(key=lambda x: x['score'], reverse=True)

        return {
            'success': True,
            'model_available': True,
            'predicted': top_label,
            'item_name': LABEL_TO_ITEM_NAME.get(top_label, top_label),
            'confidence': round(top_confidence, 2),
            'all_scores': all_scores,
        }

    except Exception as e:
        logger.error("AI classification error: %s", e)
        return {
            'success': False,
            'model_available': True,
            'error': f'Classification failed: {str(e)}',
        }
