"""
Diabetes Risk Assessment — CNN Training Pipeline
Trains a 1D Convolutional Neural Network over health feature vectors
for diabetes risk classification.

Author: Arvinth Srinivasasekar
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt


def load_and_preprocess(data_path: str):
    """Load dataset, impute missing values, and scale features."""
    data = pd.read_csv(data_path)

    # Replace biologically impossible zeros with NaN
    cols_with_zero_values = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'Urine']
    data[cols_with_zero_values] = data[cols_with_zero_values].replace(0, np.nan)

    # KNN-based imputation
    imputer = KNNImputer(n_neighbors=5)
    data_imputed = imputer.fit_transform(data)
    data = pd.DataFrame(data_imputed, columns=data.columns)

    # Separate features and labels
    X = data.drop(columns='Outcome')
    y = data['Outcome']

    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, imputer


def build_cnn_model(input_shape: tuple):
    """Build a 1D CNN for feature-based classification."""
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(64, kernel_size=1, activation='relu'),
        MaxPooling1D(pool_size=1),
        Dropout(0.1),

        Conv1D(32, kernel_size=2, activation='relu'),
        MaxPooling1D(pool_size=2),
        Dropout(0.1),

        Conv1D(16, kernel_size=2, activation='relu'),
        MaxPooling1D(pool_size=1),
        Dropout(0.1),

        Flatten(),
        Dense(8, activation='relu'),
        Dropout(0.1),
        Dense(1, activation='sigmoid')
    ])
    return model


def plot_training_history(history):
    """Plot training and validation accuracy/loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Training and Validation Accuracy')
    axes[0].legend()

    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training and Validation Loss')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('training_curves_cnn.png', dpi=150, bbox_inches='tight')
    plt.show()


def main():
    # Paths
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'finalmod.csv')

    # Load and preprocess
    print("Loading and preprocessing data...")
    X_scaled, y, scaler, imputer = load_and_preprocess(data_path)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Reshape for Conv1D: (samples, features, channels)
    X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Input shape: {X_train_cnn.shape[1:]}")

    # Build and compile
    model = build_cnn_model((X_train_cnn.shape[1], 1))
    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(learning_rate=0.0001),
        metrics=['accuracy']
    )
    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint('best_cnn_model.keras', monitor='val_loss', save_best_only=True),
    ]

    # Train
    print("\nTraining CNN model...")
    history = model.fit(
        X_train_cnn, y_train,
        epochs=500,
        batch_size=32,
        validation_data=(X_test_cnn, y_test),
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    loss, accuracy = model.evaluate(X_test_cnn, y_test)
    print(f'\n✅ CNN Model Accuracy: {accuracy:.2%}')

    # Predictions
    y_pred = (model.predict(X_test_cnn) > 0.5).astype(int).flatten()

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix — CNN Model')
    plt.savefig('confusion_matrix_cnn.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Plot training curves
    plot_training_history(history)

    print("✅ Training complete. Model saved to 'best_cnn_model.keras'")


if __name__ == '__main__':
    main()
