from pathlib import Path
import importlib.util

import tensorflow as tf

from pipeline_config import PROJECT_DIR, MODEL_NAME

if MODEL_NAME == "birdnet_full":
    
    # Locate the original pretrained BirdNET audio model.
    MODEL_PATH = (
        PROJECT_DIR
        / "Models"
        / "BirdNET_V2.4_Keras"
        / "audio-model.h5"
    )

    # Locate the custom spectrogram layer required to load that model.
    CUSTOM_LAYER_PATH = MODEL_PATH.parent / "MelSpecLayerSimple.py"

class CompatibleDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
    """Load an older depthwise-convolution configuration."""

    @classmethod
    def from_config(cls, config):
        # Copy the saved configuration before modifying it.
        config = dict(config)

        # Remove the unsupported argument from the saved configuration.
        groups = config.pop("groups", 1)

        # Only handle the groups=1 case shown in your traceback.
        if groups != 1:
            raise ValueError(f"Unexpected DepthwiseConv2D groups={groups}")

        # Reconstruct the standard layer with the remaining settings.
        return cls(**config)

    
#Load the original pretrained BirdNET model without compiling it
def load_birdnet():

    # Give an error if either required file is missing.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if not CUSTOM_LAYER_PATH.is_file():
        raise FileNotFoundError(CUSTOM_LAYER_PATH)

    # Prepare to import the custom layer directly from its file.
    spec = importlib.util.spec_from_file_location(
        "birdnet_custom_layers",
        CUSTOM_LAYER_PATH
    )

    # Check that Python can load this file as a module.
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {CUSTOM_LAYER_PATH}")

    # Create the module, then execute its definitions.
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    birdnet = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects = {
            "MelSpecLayerSimple": module.MelSpecLayerSimple,
            "DepthwiseConv2D": CompatibleDepthwiseConv2D,
        },
        compile = False,
    )

    return birdnet

def build_individual_model(birdnet, num_classes, embedding_layer_name):

    # Select the original layer whose output represents the audio embedding.
    embedding_layer = birdnet.get_layer(embedding_layer_name)

    # Keep BirdNET from its audio input up to that embedding layer.
    # The original species classifier is excluded.
    embedder = tf.keras.Model(
        inputs = birdnet.inputs,
        outputs = embedding_layer.output,
        name = "birdner_embedder",
    )

    # We need one feature vector per audio example.
    if len(embedder.output_shape) != 2:
        raise ValueError(
            "Expected an embedding shaped (batch, features)," \
            f"got {embedder.output_shape}."
        )

    # Initially train only the new classifier.
    embedder.trainable = False

    # Accept waveforms with the same shape and dtype as BirdNET.
    audio_input = tf.keras.Input(
        shape=embedder.input_shape[1:],
        dtype=birdnet.inputs[0].dtype,
        name="audio",
    )

    # Extract features while keeping the backbone in inference mode.
    # Gradients can still update weights that we later unfreeze.

    embeddings = embedder(audio_input, training=False)

    # Return one raw score per training bird.
    logits = tf.keras.layers.Dense(
        num_classes,
        activation=None,
        name = "individual_classifier",
    )(embeddings)

    # Combine the backbone and new classification layer.
    
    training_model = tf.keras.Model(
        inputs = audio_input,
        outputs = logits,
        name = "birdnet_individual_classifier"
    )

    # These models share their backbone weights.
    return training_model, embedder

def unfreeze_from(embedder, first_trainable_layer_name):
    """Unfreeze layers from a named boundary, keeping BatchNorm frozen."""

    # Locate the boundary before changing any layers.
    layer_names = [layer.name for layer in embedder.layers]

    if first_trainable_layer_name not in layer_names:
        raise ValueError(
            f"Unknown backbone layer: {first_trainable_layer_name}"
        )

    boundary = layer_names.index(first_trainable_layer_name)

    # Allow selected layers inside the parent model to be trained.
    embedder.trainable = True

    # Freeze earlier layers and enable training from the boundary onward.
    for index, layer in enumerate(embedder.layers):
        layer.trainable = index >= boundary

    # Freeze BatchNorm, including layers inside nested models.
    def freeze_batchnorm(layer):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

        for child in getattr(layer, "layers", []):
            freeze_batchnorm(child)

    freeze_batchnorm(embedder)

    # Ensure the chosen boundary includes trainable weights.
    if not embedder.trainable_weights:
        raise ValueError(
            "The selected boundary leaves no trainable backbone weights."
        )

# Running this file directly inspects BirdNET without training it.
if __name__ == "__main__":
    birdnet = load_birdnet()

    print("Input shape:", birdnet.input_shape)
    print("Output shape:", birdnet.output_shape)

    birdnet.summary()