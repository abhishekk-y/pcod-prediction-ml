"""
PCOD Prediction ML - Complete Training Pipeline
Models: ResNet50, EfficientNetB3, VGG16, InceptionV3
Target: >90% Accuracy
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Deep Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import (ResNet50, EfficientNetB3, VGG16, InceptionV3)
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import (confusion_matrix, classification_report, roc_auc_score, 
                             roc_curve, auc, f1_score, precision_score, recall_score)

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

class PCODTrainer:
    def __init__(self, data_path, model_save_dir="models", results_dir="results"):
        self.data_path = Path(data_path)
        self.model_save_dir = Path(model_save_dir)
        self.results_dir = Path(results_dir)
        self.model_save_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        
        self.img_size = (224, 224)
        self.batch_size = 32
        self.epochs = 50
        self.results = {}
        
    def prepare_data(self):
        """Prepare training, validation, and test datasets"""
        print("\n" + "=" * 70)
        print("DATA PREPARATION")
        print("=" * 70)
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        
        # Only rescaling for test data
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        print(f"\nLoading from: {self.data_path}")
        
        # Training data
        train_generator = train_datagen.flow_from_directory(
            self.data_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            classes={'notinfected': 0, 'infected': 1},
            subset='training',
            seed=42
        )
        
        # Validation data
        val_generator = train_datagen.flow_from_directory(
            self.data_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            classes={'notinfected': 0, 'infected': 1},
            subset='validation',
            seed=42
        )
        
        # Test data
        test_generator = test_datagen.flow_from_directory(
            self.data_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            classes={'notinfected': 0, 'infected': 1},
            shuffle=False,
            seed=42
        )
        
        print(f"[OK] Training samples: {train_generator.n}")
        print(f"[OK] Validation samples: {val_generator.n}")
        print(f"[OK] Test samples: {test_generator.n}")
        
        return train_generator, val_generator, test_generator
    
    def build_resnet50(self):
        """Build ResNet50 model"""
        base_model = ResNet50(weights='imagenet', include_top=False, 
                             input_shape=(*self.img_size, 3))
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
                     metrics=['accuracy', 
                             keras.metrics.Precision(),
                             keras.metrics.Recall(),
                             keras.metrics.AUC()])
        return model
    
    def build_efficientnet(self):
        """Build EfficientNetB3 model"""
        base_model = EfficientNetB3(weights='imagenet', include_top=False,
                                   input_shape=(*self.img_size, 3))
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
                     metrics=['accuracy',
                             keras.metrics.Precision(),
                             keras.metrics.Recall(),
                             keras.metrics.AUC()])
        return model
    
    def build_vgg16(self):
        """Build VGG16 model"""
        base_model = VGG16(weights='imagenet', include_top=False,
                          input_shape=(*self.img_size, 3))
        base_model.trainable = False
        
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer=Adam(learning_rate=1e-4),
                     loss='binary_crossentropy',
                     metrics=['accuracy',
                             keras.metrics.Precision(),
                             keras.metrics.Recall(),
                             keras.metrics.AUC()])
        return model
    
    def build_inception(self):
        """Build InceptionV3 model"""
        base_model = InceptionV3(weights='imagenet', include_top=False,
                                input_shape=(*self.img_size, 3))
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
                     metrics=['accuracy',
                             keras.metrics.Precision(),
                             keras.metrics.Recall(),
                             keras.metrics.AUC()])
        return model
    
    def train_model(self, model, model_name, train_gen, val_gen):
        """Train a single model"""
        print(f"\n{'-' * 70}")
        print(f"Training: {model_name}")
        print(f"{'-' * 70}")
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_auc',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        history = model.fit(
            train_gen,
            epochs=self.epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1,
            steps_per_epoch=train_gen.n // self.batch_size,
            validation_steps=val_gen.n // self.batch_size
        )
        
        # Save model
        model_path = self.model_save_dir / f"{model_name}.h5"
        model.save(model_path)
        print(f"[OK] Model saved: {model_path}")
        
        return model, history
    
    def evaluate_model(self, model, test_gen, model_name):
        """Evaluate model on test set"""
        print(f"\nEvaluating {model_name}...")
        
        # Get predictions
        predictions = model.predict(test_gen, verbose=0)
        predictions_binary = (predictions > 0.5).astype(int).flatten()
        
        # True labels
        true_labels = test_gen.classes
        
        # Metrics
        accuracy = np.mean(predictions_binary == true_labels)
        precision = precision_score(true_labels, predictions_binary)
        recall = recall_score(true_labels, predictions_binary)
        f1 = f1_score(true_labels, predictions_binary)
        roc_auc = roc_auc_score(true_labels, predictions.flatten())
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, predictions_binary)
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp)
        sensitivity = tp / (tp + fn)
        
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'specificity': float(specificity),
            'sensitivity': float(sensitivity),
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn)
        }
        
        print(f"  Accuracy:   {accuracy:.4f}")
        print(f"  Precision:  {precision:.4f}")
        print(f"  Recall:     {recall:.4f}")
        print(f"  F1 Score:   {f1:.4f}")
        print(f"  ROC-AUC:    {roc_auc:.4f}")
        print(f"  Specificity: {specificity:.4f}")
        print(f"  Sensitivity: {sensitivity:.4f}")
        
        return metrics, predictions, true_labels, cm
    
    def train_all_models(self, train_gen, val_gen, test_gen):
        """Train all models and compare"""
        models_config = [
            ('ResNet50', self.build_resnet50),
            ('EfficientNetB3', self.build_efficientnet),
            ('VGG16', self.build_vgg16),
            ('InceptionV3', self.build_inception)
        ]
        
        trained_models = {}
        histories = {}
        
        for model_name, builder in models_config:
            print(f"\n{'=' * 70}")
            print(f"Building and training {model_name}")
            print(f"{'=' * 70}")
            
            model = builder()
            print(f"Model parameters: {model.count_params():,}")
            
            trained_model, history = self.train_model(model, model_name, train_gen, val_gen)
            trained_models[model_name] = trained_model
            histories[model_name] = history
            
            # Evaluate
            metrics, predictions, true_labels, cm = self.evaluate_model(
                trained_model, test_gen, model_name
            )
            self.results[model_name] = {
                'metrics': metrics,
                'predictions': predictions.flatten().tolist(),
                'true_labels': true_labels.tolist(),
                'cm': cm.tolist()
            }
        
        return trained_models, histories
    
    def plot_comparison(self):
        """Plot model comparison"""
        print(f"\n{'=' * 70}")
        print("GENERATING COMPARISON PLOTS")
        print(f"{'=' * 70}")
        
        model_names = list(self.results.keys())
        accuracies = [self.results[m]['metrics']['accuracy'] for m in model_names]
        precisions = [self.results[m]['metrics']['precision'] for m in model_names]
        recalls = [self.results[m]['metrics']['recall'] for m in model_names]
        f1_scores = [self.results[m]['metrics']['f1_score'] for m in model_names]
        roc_aucs = [self.results[m]['metrics']['roc_auc'] for m in model_names]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # Accuracy
        axes[0, 0].bar(model_names, accuracies, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Accuracy', fontweight='bold')
        axes[0, 0].set_ylim([0.7, 1.0])
        axes[0, 0].axhline(y=0.90, color='r', linestyle='--', label='90% Target')
        for i, v in enumerate(accuracies):
            axes[0, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        axes[0, 0].legend()
        
        # Precision
        axes[0, 1].bar(model_names, precisions, color='lightgreen', edgecolor='black')
        axes[0, 1].set_title('Precision', fontweight='bold')
        axes[0, 1].set_ylim([0.7, 1.0])
        for i, v in enumerate(precisions):
            axes[0, 1].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        
        # Recall
        axes[0, 2].bar(model_names, recalls, color='lightsalmon', edgecolor='black')
        axes[0, 2].set_title('Recall (Sensitivity)', fontweight='bold')
        axes[0, 2].set_ylim([0.7, 1.0])
        for i, v in enumerate(recalls):
            axes[0, 2].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        
        # F1 Score
        axes[1, 0].bar(model_names, f1_scores, color='plum', edgecolor='black')
        axes[1, 0].set_title('F1 Score', fontweight='bold')
        axes[1, 0].set_ylim([0.7, 1.0])
        for i, v in enumerate(f1_scores):
            axes[1, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        
        # ROC-AUC
        axes[1, 1].bar(model_names, roc_aucs, color='lightcyan', edgecolor='black')
        axes[1, 1].set_title('ROC-AUC', fontweight='bold')
        axes[1, 1].set_ylim([0.7, 1.0])
        for i, v in enumerate(roc_aucs):
            axes[1, 1].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        
        # Overall Score
        overall_scores = [(acc + rec + f1) / 3 for acc, rec, f1 in 
                         zip(accuracies, recalls, f1_scores)]
        axes[1, 2].bar(model_names, overall_scores, color='gold', edgecolor='black')
        axes[1, 2].set_title('Overall Score (Avg)', fontweight='bold')
        axes[1, 2].set_ylim([0.7, 1.0])
        for i, v in enumerate(overall_scores):
            axes[1, 2].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        save_path = self.results_dir / "01_model_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved: {save_path}")
        plt.close()
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices"""
        model_names = list(self.results.keys())
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.flatten()
        fig.suptitle('Confusion Matrices - All Models', fontsize=16, fontweight='bold')
        
        for idx, model_name in enumerate(model_names):
            cm = np.array(self.results[model_name]['cm'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       cbar_kws={'label': 'Count'},
                       xticklabels=['Not Infected', 'Infected'],
                       yticklabels=['Not Infected', 'Infected'])
            axes[idx].set_title(f'{model_name}', fontweight='bold', fontsize=12)
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        save_path = self.results_dir / "02_confusion_matrices.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_roc_curves(self):
        """Plot ROC curves"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['blue', 'red', 'green', 'orange']
        for (model_name, color) in zip(self.results.keys(), colors):
            predictions = np.array(self.results[model_name]['predictions'])
            true_labels = np.array(self.results[model_name]['true_labels'])
            
            fpr, tpr, _ = roc_curve(true_labels, predictions)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, color=color, lw=2.5,
                   label=f'{model_name} (AUC = {roc_auc:.4f})')
        
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontweight='bold')
        ax.set_title('ROC Curves - All Models', fontweight='bold', fontsize=14)
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(alpha=0.3)
        
        save_path = self.results_dir / "03_roc_curves.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved: {save_path}")
        plt.close()
    
    def save_results_json(self):
        """Save results to JSON"""
        results_to_save = {}
        for model_name, result in self.results.items():
            results_to_save[model_name] = {
                'metrics': result['metrics'],
                'cm': result['cm']
            }
        
        json_path = self.results_dir / "results.json"
        with open(json_path, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        print(f"[OK] Results saved: {json_path}")
    
    def print_summary(self):
        """Print final summary"""
        print("\n" + "=" * 70)
        print("FINAL RESULTS SUMMARY")
        print("=" * 70)
        
        for model_name, result in self.results.items():
            metrics = result['metrics']
            print(f"\n{model_name}:")
            print(f"  Accuracy:   {metrics['accuracy']:.4f}")
            print(f"  Precision:  {metrics['precision']:.4f}")
            print(f"  Recall:     {metrics['recall']:.4f}")
            print(f"  F1 Score:   {metrics['f1_score']:.4f}")
            print(f"  ROC-AUC:    {metrics['roc_auc']:.4f}")
            print(f"  Specificity: {metrics['specificity']:.4f}")
            print(f"  Sensitivity: {metrics['sensitivity']:.4f}")
        
        best_model = max(self.results.items(), 
                        key=lambda x: x[1]['metrics']['accuracy'])
        print(f"\n{'-' * 70}")
        print(f"[BEST] {best_model[0]} (Accuracy: {best_model[1]['metrics']['accuracy']:.4f})")
        print(f"{'-' * 70}\n")

def main():
    # Paths
    merged_dataset = Path(r"c:\Users\LENOVO\Desktop\AAYUSGH\pcos-prediction-ml\merged_dataset")
    
    if not merged_dataset.exists():
        print("ERROR: Merged dataset not found. Run merge_datasets command first!")
        return
    
    print("\n" + "=" * 70)
    print("PCOD PREDICTION ML - COMPLETE TRAINING PIPELINE")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Initialize trainer
    trainer = PCODTrainer(str(merged_dataset))
    
    # Prepare data
    train_gen, val_gen, test_gen = trainer.prepare_data()
    
    # Train all models
    trained_models, histories = trainer.train_all_models(train_gen, val_gen, test_gen)
    
    # Generate visualizations
    trainer.plot_comparison()
    trainer.plot_confusion_matrices()
    trainer.plot_roc_curves()
    
    # Save results
    trainer.save_results_json()
    trainer.print_summary()
    
    print("\n[DONE] Training complete! Check 'results' folder for visualizations.")
    print(f"\n📊 RESULTS LOCATION:")
    print(f"   Models: ./models/ResNet50.h5, EfficientNetB3.h5, VGG16.h5, InceptionV3.h5")
    print(f"   Results: ./results/")
    print(f"   Metrics: ./results/results.json")
    print()

if __name__ == "__main__":
    main()
