"""
Diabetes Risk Assessment — ANN Training Pipeline
Trains a deep Artificial Neural Network with polynomial feature engineering,
KNN imputation, and extensive regularisation for diabetes prediction.

Author: Arvinth Srinivasasekar
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from sklearn.impute import KNNImputer
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt


def load_and_preprocess(data_path: str):
    """Load dataset, impute missing values, and create polynomial features."""
    data = pd.read_csv(data_path)

    # Replace biologically impossible zeros with NaN
    cols_with_zero_values = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'Urine']
    data[cols_with_zero_values] = data[cols_with_zero_values].replace(0, np.nan)

    # KNN-based imputation (more accurate than mean/median)
    imputer = KNNImputer(n_neighbors=5)
    data_imputed = imputer.fit_transform(data)
    data = pd.DataFrame(data_imputed, columns=data.columns)

    # Separate features and labels
    X = data.drop(columns='Outcome')
    y = data['Outcome']

    # Polynomial feature engineering (interaction terms only)
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    X_poly = poly.fit_transform(X)

    # Scale features to [0, 1]
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_poly)

    return X_scaled, y, scaler, poly, imputer


def build_ann_model(input_shape: int):
    """Build a deep ANN with batch normalisation and dropout regularisation."""
    model = Sequential([
        Dense(256, input_shape=(input_shape,), activation='relu', kernel_regularizer='l2'),
        BatchNormalization(), Dropout(0.3),

        Dense(128, activation='relu', kernel_regularizer='l2'),
        BatchNormalization(), Dropout(0.3),

        Dense(128, activation='relu', kernel_regularizer='l2'),
        BatchNormalization(), Dropout(0.3),

        Dense(64, activation='relu', kernel_regularizer='l2'),
        BatchNormalization(), Dropout(0.3),

        Dense(64, activation='relu', kernel_regularizer='l2'),
        BatchNormalization(), Dropout(0.3),

        Dense(32, activation='relu', kernel_regularizer='l2'),
        BatchNormalization(), Dropout(0.3),

        Dense(32, activation='relu', kernel_regularizer='l2'),
        BatchNormalization(), Dropout(0.3),

        Dense(16, activation='relu', kernel_regularizer='l2'),
        BatchNormalization(), Dropout(0.3),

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
    plt.savefig('training_curves_ann.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_evaluation(y_test, y_pred, y_prob):
    """Generate confusion matrix, ROC, and precision-recall curves."""
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix — ANN Model')
    plt.savefig('confusion_matrix_ann.png', dpi=150, bbox_inches='tight')
    plt.show()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='#3b82f6', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='#ef4444', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.savefig('roc_curve_ann.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='#10b981', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.savefig('precision_recall_ann.png', dpi=150, bbox_inches='tight')
    plt.show()


def main():
    # Paths
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'finalmod.csv')

    # Load and preprocess
    print("Loading and preprocessing data...")
    X_scaled, y, scaler, poly, imputer = load_and_preprocess(data_path)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Feature dimensions (with polynomial): {X_train.shape[1]}")

    # Build and compile
    model = build_ann_model(X_train.shape[1])
    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(learning_rate=0.001),
        metrics=['accuracy']
    )
    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
        ModelCheckpoint('best_ann_model.keras', monitor='val_loss', save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
    ]

    # Train
    print("\nTraining ANN model...")
    history = model.fit(
        X_train, y_train,
        epochs=300,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f'\n✅ ANN Model Accuracy: {accuracy:.2%}')

    # Predictions
    y_prob = model.predict(X_test).flatten()
    y_pred = (y_prob > 0.5).astype(int)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

    # Plots
    plot_training_history(history)
    plot_evaluation(y_test, y_pred, y_prob)

    print("✅ Training complete. Model saved to 'best_ann_model.keras'")


if __name__ == '__main__':
    main()
