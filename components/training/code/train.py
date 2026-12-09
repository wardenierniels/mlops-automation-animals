import os
import argparse
import numpy as np
import mlflow
import mlflow.tensorflow
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from utils import load_data

def build_model(input_shape=(64, 64, 3), num_classes=3, learning_rate=0.001):
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training_data", type=str, help="Path to training data")
    parser.add_argument("--testing_data", type=str, help="Path to testing data")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--model_output", type=str, help="Path to save the trained model")
    args = parser.parse_args()

    mlflow.start_run()
    mlflow.tensorflow.autolog()

    print("Loading training and testing data...")
    X_train, y_train = load_data(args.training_data)
    X_test, y_test = load_data(args.testing_data)
    print(f"Training shape: {X_train.shape}, Testing shape: {X_test.shape}")

    model = build_model(learning_rate=args.learning_rate)
    model.fit(
        X_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test, y_test)
    )

    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")
    mlflow.log_metric("final_test_accuracy", test_acc)
    mlflow.log_metric("final_test_loss", test_loss)

    os.makedirs(args.model_output, exist_ok=True)
    model.save(os.path.join(args.model_output, "animal_cnn_model.keras"))
    mlflow.end_run()

if __name__ == "__main__":
    main()
