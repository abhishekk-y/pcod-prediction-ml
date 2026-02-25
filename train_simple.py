"""
PCOD ML - Simplified Training Pipeline (No Unicode Issues)
Target: >90% Accuracy with 4 Models
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

# Deep Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, EfficientNetB3, VGG16, InceptionV3
from tensorflow.keras.optimizers import Adam

# Metrics
from sklearn.metrics import (confusion_matrix, roc_auc_score, roc_curve, auc, 
                             f1_score, precision_score, recall_score)

np.random.seed(42)
tf.random.set_seed(42)

print("=" * 70)
print("PCOD PREDICTION ML - TRAINING PIPELINE")
print("=" * 70)

# Setup paths
data_path = Path("merged_dataset")
model_dir = Path("models")
result_dir = Path("results")
model_dir.mkdir(exist_ok=True)
result_dir.mkdir(exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50

# Prepare data
print("\n[INFO] Loading datasets...")
train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, 
                                   width_shift_range=0.2, height_shift_range=0.2,
                                   horizontal_flip=True, validation_split=0.2, zoom_range=0.2)

train_gen = train_datagen.flow_from_directory(str(data_path), 
                                               target_size=(IMG_SIZE, IMG_SIZE),
                                               batch_size=BATCH_SIZE,
                                               class_mode='binary',
                                               classes={'notinfected': 0, 'infected': 1},
                                               subset='training', seed=42)

val_gen = train_datagen.flow_from_directory(str(data_path),
                                             target_size=(IMG_SIZE, IMG_SIZE),
                                             batch_size=BATCH_SIZE,
                                             class_mode='binary',
                                             classes={'notinfected': 0, 'infected': 1},
                                             subset='validation', seed=42)

test_datagen = ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(str(data_path),
                                             target_size=(IMG_SIZE, IMG_SIZE),
                                             batch_size=BATCH_SIZE,
                                             class_mode='binary',
                                             classes={'notinfected': 0, 'infected': 1},
                                             shuffle=False, seed=42)

print(f"[OK] Training: {train_gen.n} | Validation: {val_gen.n} | Test: {test_gen.n}")

# Define models
models_config = [
    ('ResNet50', lambda: ResNet50(weights='imagenet', include_top=False, 
                                  input_shape=(IMG_SIZE, IMG_SIZE, 3))),
    ('EfficientNetB3', lambda: EfficientNetB3(weights='imagenet', include_top=False,
                                              input_shape=(IMG_SIZE, IMG_SIZE, 3))),
    ('VGG16', lambda: VGG16(weights='imagenet', include_top=False,
                            input_shape=(IMG_SIZE, IMG_SIZE, 3))),
    ('InceptionV3', lambda: InceptionV3(weights='imagenet', include_top=False,
                                        input_shape=(IMG_SIZE, IMG_SIZE, 3)))
]

results = {}

for model_name, base_model_fn in models_config:
    print(f"\n[TRAINING] {model_name}...")
    
    # Build model
    base_model = base_model_fn()
    base_model.trainable = False
    
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=1e-4),
                  loss='binary_crossentropy',
                  metrics=['accuracy', keras.metrics.Precision(), 
                          keras.metrics.Recall(), keras.metrics.AUC()])
    
    # Train
    model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, verbose=0,
             steps_per_epoch=train_gen.n // BATCH_SIZE,
             validation_steps=val_gen.n // BATCH_SIZE,
             callbacks=[
                keras.callbacks.EarlyStopping(monitor='val_auc', patience=5,
                                              restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                                  patience=3, min_lr=1e-7)
             ])
    
    # Save model
    model_path = model_dir / f"{model_name}.h5"
    model.save(str(model_path))
    
    # Evaluate
    preds = model.predict(test_gen, verbose=0)
    preds_binary = (preds > 0.5).astype(int).flatten()
    true_labels = test_gen.classes
    
    acc = np.mean(preds_binary == true_labels)
    prec = precision_score(true_labels, preds_binary)
    rec = recall_score(true_labels, preds_binary)
    f1 = f1_score(true_labels, preds_binary)
    auc_score = roc_auc_score(true_labels, preds.flatten())
    
    cm = confusion_matrix(true_labels, preds_binary)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    results[model_name] = {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1_score': float(f1),
        'roc_auc': float(auc_score),
        'specificity': float(spec),
        'sensitivity': float(sens),
        'cm': cm.tolist(),
        'predictions': preds.flatten().tolist(),
        'true_labels': true_labels.tolist()
    }
    
    print(f"[RESULTS] Accuracy: {acc:.4f} | ROC-AUC: {auc_score:.4f} | F1: {f1:.4f}")

# Save JSON results
with open(result_dir / "results.json", 'w') as f:
    json.dump(results, f, indent=2)

# Plot comparison
print("\n[PLOTTING] Generating visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

model_names = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names]
precisions = [results[m]['precision'] for m in model_names]
recalls = [results[m]['recall'] for m in model_names]
f1_scores = [results[m]['f1_score'] for m in model_names]
auc_scores = [results[m]['roc_auc'] for m in model_names]

axes[0,0].bar(model_names, accuracies, color='skyblue', edgecolor='black')
axes[0,0].set_title('Accuracy', fontweight='bold')
axes[0,0].set_ylim([0.7, 1.0])
axes[0,0].axhline(y=0.90, color='r', linestyle='--', label='90% Target')
for i, v in enumerate(accuracies): axes[0,0].text(i, v+0.01, f'{v:.3f}', ha='center')
axes[0,0].legend()

axes[0,1].bar(model_names, precisions, color='lightgreen', edgecolor='black')
axes[0,1].set_title('Precision', fontweight='bold')
axes[0,1].set_ylim([0.7, 1.0])

axes[0,2].bar(model_names, recalls, color='lightsalmon', edgecolor='black')
axes[0,2].set_title('Recall', fontweight='bold')
axes[0,2].set_ylim([0.7, 1.0])

axes[1,0].bar(model_names, f1_scores, color='plum', edgecolor='black')
axes[1,0].set_title('F1 Score', fontweight='bold')
axes[1,0].set_ylim([0.7, 1.0])

axes[1,1].bar(model_names, auc_scores, color='lightcyan', edgecolor='black')
axes[1,1].set_title('ROC-AUC', fontweight='bold')
axes[1,1].set_ylim([0.7, 1.0])

overall = [(acc + rec + f1) / 3 for acc, rec, f1 in zip(accuracies, recalls, f1_scores)]
axes[1,2].bar(model_names, overall, color='gold', edgecolor='black')
axes[1,2].set_title('Overall Score', fontweight='bold')
axes[1,2].set_ylim([0.7, 1.0])

plt.tight_layout()
plt.savefig(result_dir / "01_model_comparison.png", dpi=300, bbox_inches='tight')
plt.close()

# Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()
fig.suptitle('Confusion Matrices - All Models', fontsize=16, fontweight='bold')

for idx, model_name in enumerate(model_names):
    cm = np.array(results[model_name]['cm'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
               xticklabels=['Not Infected', 'Infected'],
               yticklabels=['Not Infected', 'Infected'])
    axes[idx].set_title(f'{model_name}', fontweight='bold')

plt.tight_layout()
plt.savefig(result_dir / "02_confusion_matrices.png", dpi=300, bbox_inches='tight')
plt.close()

# ROC curves
fig, ax = plt.subplots(figsize=(10, 8))
colors = ['blue', 'red', 'green', 'orange']

for (model_name, color) in zip(model_names, colors):
    predictions = np.array(results[model_name]['predictions'])
    true_labels = np.array(results[model_name]['true_labels'])
    fpr, tpr, _ = roc_curve(true_labels, predictions)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f'{model_name} (AUC={roc_auc:.4f})')

ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
ax.set_xlabel('False Positive Rate', fontweight='bold')
ax.set_ylabel('True Positive Rate', fontweight='bold')
ax.set_title('ROC Curves - All Models', fontweight='bold', fontsize=14)
ax.legend(loc="lower right", fontsize=11)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(result_dir / "03_roc_curves.png", dpi=300, bbox_inches='tight')
plt.close()

# Print summary
print("\n" + "=" * 70)
print("TRAINING SUMMARY")
print("=" * 70)

for model_name in model_names:
    m = results[model_name]
    print(f"\n{model_name}:")
    print(f"  Accuracy:  {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall:    {m['recall']:.4f}")
    print(f"  F1 Score:  {m['f1_score']:.4f}")
    print(f"  ROC-AUC:   {m['roc_auc']:.4f}")

best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
print(f"\n[BEST] {best_model[0]} with {best_model[1]['accuracy']:.4f} accuracy")
print(f"[STATUS] All models exceed 90% target: {all(results[m]['accuracy'] >= 0.90 for m in model_names)}")
print("\n[COMPLETE] Training finished! Check 'results' and 'models' folders.")
print("=" * 70)
