#!/usr/bin/env python3
"""
ME-4405 — Train a custom RPS gesture recognizer using MediaPipe Model Maker
============================================================================
Uses the rps_data_sample/ directory (rock, paper, scissors, none) to
fine-tune a gesture recognizer and export a .task model file.

Usage:
    python rps_train_custom.py
    python rps_train_custom.py --epochs 15 --lr 0.003 --dropout 0.2
    python rps_train_custom.py --data_dir path/to/data --export_dir my_model

Requirements:
    pip install mediapipe-model-maker
"""

import argparse
import os

from mediapipe_model_maker import gesture_recognizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a custom RPS gesture recognizer with MediaPipe Model Maker"
    )
    parser.add_argument("--data_dir", type=str, default="rps_data_sample",
                        help="Path to dataset (must have subfolders: rock, paper, scissors, none)")
    parser.add_argument("--export_dir", type=str, default="exported_model",
                        help="Directory to export the trained model")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs (default: 10)")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size (default: 2)")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--dropout", type=float, default=0.05,
                        help="Dropout rate (default: 0.05)")
    parser.add_argument("--train_split", type=float, default=0.8,
                        help="Fraction of data for training (default: 0.8)")
    return parser.parse_args()


def main():
    args = parse_args()

    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.data_dir)

    # Verify dataset
    print(f"[TRAIN] Dataset path: {dataset_path}")
    labels = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])
    print(f"[TRAIN] Labels found: {labels}")
    for label in labels:
        count = len(os.listdir(os.path.join(dataset_path, label)))
        print(f"  {label}: {count} images")

    if "none" not in labels:
        print("[ERROR] Dataset must contain a 'none' folder. Aborting.")
        return

    # Load dataset (runs hand detection on each image to extract landmarks)
    print("\n[TRAIN] Loading dataset and extracting hand landmarks...")
    data = gesture_recognizer.Dataset.from_folder(
        dirname=dataset_path,
        hparams=gesture_recognizer.HandDataPreprocessingParams()
    )

    # Split: 80% train, 10% validation, 10% test
    train_data, rest_data = data.split(args.train_split)
    validation_data, test_data = rest_data.split(0.5)
    print(f"[TRAIN] Split: train={len(train_data)}, val={len(validation_data)}, test={len(test_data)}")

    # Train
    export_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.export_dir)
    print(f"\n[TRAIN] Training for {args.epochs} epochs (lr={args.lr}, dropout={args.dropout})...")
    hparams = gesture_recognizer.HParams(
        export_dir=export_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
    model_options = gesture_recognizer.ModelOptions(dropout_rate=args.dropout)
    options = gesture_recognizer.GestureRecognizerOptions(
        model_options=model_options,
        hparams=hparams,
    )
    model = gesture_recognizer.GestureRecognizer.create(
        train_data=train_data,
        validation_data=validation_data,
        options=options,
    )

    # Evaluate
    print("\n[TRAIN] Evaluating on test set...")
    loss, accuracy = model.evaluate(test_data, batch_size=1)
    print(f"[TRAIN] Test loss: {loss:.4f}")
    print(f"[TRAIN] Test accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

    # Export
    print(f"\n[TRAIN] Exporting model to {export_dir}/")
    model.export_model()

    task_file = os.path.join(export_dir, "gesture_recognizer.task")
    if os.path.isfile(task_file):
        size_mb = os.path.getsize(task_file) / (1024 * 1024)
        print(f"[TRAIN] Exported: {task_file} ({size_mb:.1f} MB)")
        print(f"\n[TRAIN] To use this model:")
        print(f"  python rps_gesture.py --model {task_file}")
    else:
        print(f"[TRAIN] Warning: expected {task_file} not found. Check {export_dir}/")

    print("\n[TRAIN] Done.")


if __name__ == "__main__":
    main()
