import csv
import json
import random
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import Resnet18_Classifier, BirdNETFeatureClassifier, PerchFeatureClassifier
from prepare_dataset import BirdDataset, BirdNETFeatureDataset, PerchFeatureDataset
from preprocessor import PasserinePreprocessor
from pipeline_config import PROJECT_DIR, VOCALIZATION, DISABLE_AUGMENTATIONS

SEED = 42
NUM_EPOCHS = 20
BATCH_SIZE = 8
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.01

def collate_samples(samples):  # Convert a list of AudioSamples into a tensor batch and integer labels.

    # Each spectrogram is [channels, frequency_bins, time_bins].
    # Stacking adds a batch dimension.

    inputs = torch.stack([sample.data for sample in samples])

    # CrossEntropyLoss requires integer class indices, not one-hot labels.

    targets = torch.tensor(
        [sample.target for sample in samples],
        dtype = torch.long
    )

    return inputs, targets

def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")


    # The manifest points to recordings and annotated intervals.
    # BirdDataset loads and preprocesses audio when an example is requested.
    manifest = (
        PROJECT_DIR / "Data" / "Splits" / VOCALIZATION / "train.csv"
    )

    preprocessor = PasserinePreprocessor()
    # dataset = BirdDataset(manifest, preprocessor=preprocessor)
    # dataset = BirdNETFeatureDataset(manifest, embeddings_dir = PROJECT_DIR / "Call Embeddings" / "birdnet_V2.4",)
    dataset = PerchFeatureDataset(manifest, embeddings_dir=(PROJECT_DIR / "Call Embeddings" / "perch_v2_cpu"),input_dim=1536,)

    # We disable all augmentation for this initial baseline.
    # dataset.bypass_augmentations = True

    # We try with augmentations on
    dataset.bypass_augmentations = DISABLE_AUGMENTATIONS


    # Use only training birds: validation/test birds have target -1.

    if set(dataset.examples["split"]) !={"train"}:
        raise ValueError("Training required the training manifest only.")

    class_indices = sorted(
        {
            int(value) for value in dataset.examples["train_class_index"]
        }
    )
    num_classes = len(class_indices)

    if class_indices != list(range(num_classes)):
        raise ValueError("Training class indices must be consecutive from zero.")

    #Store the identity-to-class mapping alongside the trained weights.
    class_mapping = {
        str(row["individual_id"]): int(row["train_class_index"])
        for _, row in dataset.examples.iterrows()
    }

    print(f"Training calls: {len(dataset)}")
    print(f"Training individuals: {num_classes}")

    #Shuffle training examples each epoch.
    #num_workers = 0 keeps Loading simple for the first Windows run.

    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        dataset,
        batch_size = BATCH_SIZE,
        shuffle = True,
        num_workers = 0,
        # collate_fn = collate_samples, # this if we train ResNet
        collate_fn = None, # this if we train BirdNet 
        generator = generator,
    )

    # The model returns:
    # embeddings: [batch_size, 512]
    # logits:     [batch_size, num_classes]
    # model = Resnet18_Classifier(num_classes=num_classes).to(device)
    # model = BirdNETFeatureClassifier(num_classes= num_classes).to(device)
    model = PerchFeatureClassifier(num_classes=num_classes,input_dim = 1536).to(device)

    # Cross-entropy compares raw logits against the true bird class.
    # Do not apply softmax before passing logits to this loss.
    loss_fn = torch.nn.CrossEntropyLoss()

    # All model parameters, including the backbone, are fine-tuned.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Create a separate output folder for every run.
    # This timestamp avoids characters that Windows forbids in filenames.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = (
        PROJECT_DIR / "Training_Results" / VOCALIZATION / timestamp
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    settings = {
        "seed": SEED,
        "epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "num_classes": num_classes,
        "vocalization": VOCALIZATION,
        "train_manifest": str(manifest.relative_to(PROJECT_DIR)),
        "augmentations": not DISABLE_AUGMENTATIONS,
        "class_mapping": class_mapping,
        "preprocessing_pipeline": str(preprocessor.pipeline),
    }

    with (run_dir / "settings.json").open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)

    # Write one row per epoch so progress is retained as training runs.
    with (run_dir / "metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file: 
        writer = csv.DictWriter(
            file,
            fieldnames=["epoch", "train_loss", "train_accuracy"]
        )
        writer.writeheader()

        for epoch in range(NUM_EPOCHS):
            # Training mode enables parameter updates and BatchNorm updates.
            model.train()

            total_loss = 0.0
            total_correct = 0
            total_examples = 0

            for batch_number, (inputs,targets) in enumerate(loader, start =1):
                inputs = inputs.to(device)
                targets = targets.to(device)

                if not torch.isfinite(inputs).all().item():
                    raise ValueError("Input batch contains non finite values")

                #Remove gradients left over from the previous batch
                optimizer.zero_grad(set_to_none=True)

                embeddings,logits = model(inputs)
                loss = loss_fn(logits, targets)

                if not torch.isfinite(loss).item():
                    raise ValueError("Training loss is not finite")

                #Compute gradients, check them, then update model weights

                loss.backward()

                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        if not torch.isfinite(parameter.grad).all().item():
                            raise ValueError(f"Non-finite gradient {name}")

                optimizer.step()

                # Weight each batch loss by its number of examples.
                # This handles a smaller final batch correctly.

                batch_size = targets.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (
                    logits.detach().argmax(dim=1) ==targets
                ).sum().item()
                total_examples+= batch_size

                print(
                    f"Epoch {epoch +1}/{NUM_EPOCHS} | "
                    f"Batch {batch_number}/{len(loader)} |"
                    f"Loss {loss.item():.4f}"
                )

                metrics = {
                "epoch": epoch + 1,
                "train_loss": total_loss / total_examples,
                "train_accuracy": total_correct / total_examples,
            }
            writer.writerow(metrics)
            file.flush()

            print(
                f"Epoch {epoch + 1}: "
                f"loss={metrics['train_loss']:.4f}, "
                f"accuracy={metrics['train_accuracy']:.2%}"
            )


            # Save the latest epoch, including optimizer state.
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "settings": settings,
                    "metrics": metrics,
                },
                run_dir / "last.pth",
            )

    print(f"Training finished. Results saved to: {run_dir}")
    print("Held-out embedding validation has not been performed.")


if __name__ == "__main__":
    main()