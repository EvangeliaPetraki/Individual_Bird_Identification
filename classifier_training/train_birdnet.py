import json
from datetime import datetime

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize

from birdnet_dataset import BirdNETAudioDataset
from birdnet_model import (
    MODEL_PATH,
    load_birdnet,
    build_individual_model,
    unfreeze_from,
)
from pipeline_config import PROJECT_DIR, VOCALIZATION


# All training settings stay in this script.
SEED = 42
BATCH_SIZE = 8

WARMUP_EPOCHS = 5
FINETUNE_EPOCHS = 15

WARMUP_LEARNING_RATE = 1e-3
FINETUNE_LEARNING_RATE = 1e-5

# Set these after inspecting the loaded model summary.
EMBEDDING_LAYER_NAME = "GLOBAL_AVG_POOL"
FIRST_TRAINABLE_LAYER_NAME = "BLOCK_4-4_CONV_1"

def make_tf_dataset(source, shuffle=False):
    """Wrap our Python audio reader in a batched TensorFlow dataset."""

    # Shuffle row indices rather than buffering entire audio waveforms.
    indices = tf.data.Dataset.range(len(source))

    if shuffle:
        indices = indices.shuffle(
            buffer_size=len(source),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    def read_example(index):
        # numpy_function supplies a NumPy scalar as the index.
        waveform, target = source[int(index)]
        return waveform, target

    def load_example(index):
        # Call our SoundFile/SciPy loader from the TensorFlow pipeline.
        waveform, target = tf.numpy_function(
            read_example,
            [index],
            [tf.float32, tf.int32],
        )

        # Restore shapes, which numpy_function cannot infer.
        waveform.set_shape((source.input_samples,))
        target.set_shape(())

        return waveform, target

    # Load examples sequentially for this initial implementation.
    dataset = indices.map(load_example)

    # Keep the final partial batch.
    dataset = dataset.batch(BATCH_SIZE)

    # Prepare the next batch while the current batch is processed.
    return dataset.prefetch(1)

def compile_model(model, learning_rate):
    """Configure optimization for the currently trainable weights."""

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True,
        ),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy",
            ),
        ],
    )

class EmbeddingValidation(tf.keras.callbacks.Callback):
    """Select weights using unseen-bird verification ROC-AUC."""

    def __init__(self, embedder, source, dataset, run_dir):
        super().__init__()

        self.embedder = embedder
        self.dataset = dataset
        self.run_dir = run_dir

        self.stage = "warmup"
        self.best_auc = -np.inf
        self.total_epochs = 0

        rows = source.examples

        # Create each unordered validation pair once.
        left, right = np.triu_indices(len(rows), k=1)

        recordings = rows["recording"].to_numpy()
        starts = rows["start_seconds"].to_numpy(dtype=float)
        ends = rows["end_seconds"].to_numpy(dtype=float)

        # Exclude pairs whose annotated audio overlaps in one recording.
        overlap = (
            (recordings[left] == recordings[right])
            & (starts[left] < ends[right])
            & (starts[right] < ends[left])
        )

        self.left = left[~overlap]
        self.right = right[~overlap]

        bird_ids = rows["individual_id"].to_numpy()

        self.same_bird = (
            bird_ids[self.left] == bird_ids[self.right]
        ).astype(np.int32)

        # ROC-AUC needs both positive and negative examples.
        if np.unique(self.same_bird).size != 2:
            raise ValueError(
                "Validation requires same-bird and different-bird pairs."
            )

    def on_epoch_end(self, epoch, logs=None):
        # Extract features in manifest order without updating weights.
        batches = []

        for waveforms, _ in self.dataset:
            embeddings = self.embedder(
                waveforms,
                training=False,
            )
            batches.append(embeddings.numpy())

        vectors = np.concatenate(batches, axis=0)

        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite validation embeddings.")

        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Zero-length validation embeddings.")

        vectors = normalize(vectors.astype(np.float64))

        # Dot products of unit vectors are cosine similarities.
        scores = np.sum(
            vectors[self.left] * vectors[self.right],
            axis=1,
        )

        auc = float(roc_auc_score(self.same_bird, scores))

        self.total_epochs += 1

        # Make the validation metric available to subsequent callbacks.
        if logs is not None:
            logs["val_verification_auc"] = auc

        print(f"\nValidation verification ROC-AUC: {auc:.4f}")

        # Save the complete training model's weights, including its head.
        self.model.save_weights(
            str(self.run_dir / "last.weights.h5")
        )

        if auc > self.best_auc:
            self.best_auc = auc

            self.model.save_weights(
                str(self.run_dir / "best.weights.h5")
            )

            best_metrics = {
                "stage": self.stage,
                "stage_epoch": epoch + 1,
                "total_epoch": self.total_epochs,
                "validation_verification_auc": auc,
            }

            with (self.run_dir / "best_metrics.json").open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(best_metrics, file, indent=2)

def main():
    # Seed Python, NumPy, and TensorFlow through Keras.
    tf.keras.utils.set_random_seed(SEED)

    # Load the original pretrained model.
    birdnet = load_birdnet()

    birdnet.summary(line_length=180, expand_nested=True)


    if (
        EMBEDDING_LAYER_NAME is None
        or FIRST_TRAINABLE_LAYER_NAME is None
    ):
        birdnet.summary()

        raise ValueError(
            "Set EMBEDDING_LAYER_NAME and "
            "FIRST_TRAINABLE_LAYER_NAME from the model summary."
        )

    # This loader expects one fixed-length waveform per example.
    input_shape = birdnet.input_shape

    if (
        not isinstance(input_shape, tuple)
        or len(input_shape) != 2
        or input_shape[1] is None
    ):
        raise ValueError(
            f"Expected input shape (batch, samples), got {input_shape}."
        )

    input_samples = int(input_shape[1])

    # Read the expected sample rate from the custom spectrogram layer.
    mel_layers = [
        layer
        for layer in birdnet.layers
        if layer.__class__.__name__ == "MelSpecLayerSimple"
    ]

    if not mel_layers:
        raise ValueError("No MelSpecLayerSimple layers found.")

    # Both spectrogram branches must expect the same audio sample rate.
    sample_rates = {int(layer.sample_rate) for layer in mel_layers}
    
    if len(sample_rates) != 1:
        raise ValueError(
            f"Spectrogram layers expect different sample rates: {sample_rates}"
        )

    sample_rate = sample_rates.pop()
    print(f"BirdNET sample rate: {sample_rate} Hz")

    split_dir = PROJECT_DIR / "Data" / "Splits" / VOCALIZATION

    train_source = BirdNETAudioDataset(
        split_dir / "train.csv",
        sample_rate=sample_rate,
        input_samples=input_samples,
    )

    validation_source = BirdNETAudioDataset(
        split_dir / "validation.csv",
        sample_rate=sample_rate,
        input_samples=input_samples,
    )

    if train_source.split != "train":
        raise ValueError("Expected a training manifest.")

    if validation_source.split != "validation":
        raise ValueError("Expected a validation manifest.")

    # Confirm that validation birds are absent from training.
    train_ids = set(train_source.examples["individual_id"])
    validation_ids = set(validation_source.examples["individual_id"])

    if train_ids & validation_ids:
        raise ValueError("Training and validation birds overlap.")

    # Check the class mapping before creating the classifier.
    mapping_rows = train_source.examples[
        ["individual_id", "train_class_index"]
    ].copy()

    mapping_rows["train_class_index"] = (
        mapping_rows["train_class_index"].astype(int)
    )

    mapping_rows = mapping_rows.drop_duplicates()

    if (
        mapping_rows["individual_id"].duplicated().any()
        or mapping_rows["train_class_index"].duplicated().any()
    ):
        raise ValueError("Bird-to-class mapping must be one-to-one.")

    class_mapping = dict(
        zip(
            mapping_rows["individual_id"],
            mapping_rows["train_class_index"],
        )
    )

    class_indices = sorted(class_mapping.values())

    if class_indices != list(range(len(class_indices))):
        raise ValueError("Class indices must be consecutive from zero.")

    num_classes = len(class_mapping)

    # Preflight audio loading before creating a training run.
    # This catches missing recordings and overlong annotations early.
    for source in (train_source, validation_source):
        for index in range(len(source)):
            source[index]

    train_data = make_tf_dataset(train_source, shuffle=True)
    validation_data = make_tf_dataset(validation_source)

    # The helper initially freezes the complete BirdNET backbone.
    training_model, embedder = build_individual_model(
        birdnet,
        num_classes=num_classes,
        embedding_layer_name=EMBEDDING_LAYER_NAME,
    )

    # Validate the unfreezing boundary before starting training.
    embedder.get_layer(FIRST_TRAINABLE_LAYER_NAME)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    run_dir = (
        PROJECT_DIR
        / "Training_Results"
        / VOCALIZATION
        / f"birdnet_full_{timestamp}"
    )

    run_dir.mkdir(parents=True, exist_ok=False)

    settings = {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "warmup_epochs": WARMUP_EPOCHS,
        "finetune_epochs": FINETUNE_EPOCHS,
        "warmup_learning_rate": WARMUP_LEARNING_RATE,
        "finetune_learning_rate": FINETUNE_LEARNING_RATE,
        "pretrained_model": str(MODEL_PATH),
        "tensorflow_version": tf.__version__,
        "vocalization": VOCALIZATION,
        "sample_rate": sample_rate,
        "input_samples": input_samples,
        "embedding_layer": EMBEDDING_LAYER_NAME,
        "first_trainable_layer": FIRST_TRAINABLE_LAYER_NAME,
        "num_classes": num_classes,
        "class_mapping": {
            str(bird): int(target)
            for bird, target in class_mapping.items()
        },
        "train_manifest": str(split_dir / "train.csv"),
        "validation_manifest": str(split_dir / "validation.csv"),
        "selection_metric": "validation_verification_roc_auc",
        "audio_policy": "annotation_only_right_zero_padding",
        "augmentations": False,
    }

    with (run_dir / "settings.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(settings, file, indent=2)

    # Reuse this callback so the best score spans both training stages.
    validation = EmbeddingValidation(
        embedder,
        validation_source,
        validation_data,
        run_dir,
    )

    print("Stage 1: training the new classifier.")

    compile_model(training_model, WARMUP_LEARNING_RATE)

    training_model.fit(
        train_data,
        epochs=WARMUP_EPOCHS,
        callbacks=[
            tf.keras.callbacks.TerminateOnNaN(),
            validation,
            tf.keras.callbacks.CSVLogger(
                str(run_dir / "warmup_metrics.csv")
            ),
        ],
    )

    # Preserve the frozen-backbone endpoint for later comparison.
    training_model.save_weights(
        str(run_dir / "warmup.weights.h5")
    )

    print("Stage 2: fine-tuning the selected BirdNET layers.")

    unfreeze_from(embedder, FIRST_TRAINABLE_LAYER_NAME)

    # Recompile with a fresh optimizer after changing trainability.
    compile_model(training_model, FINETUNE_LEARNING_RATE)

    validation.stage = "finetune"

    training_model.fit(
        train_data,
        epochs=FINETUNE_EPOCHS,
        callbacks=[
            tf.keras.callbacks.TerminateOnNaN(),
            validation,
            tf.keras.callbacks.CSVLogger(
                str(run_dir / "finetune_metrics.csv")
            ),
        ],
    )

    print(f"Results saved to: {run_dir}")
    print(f"Best validation ROC-AUC: {validation.best_auc:.4f}")


if __name__ == "__main__":
    main()