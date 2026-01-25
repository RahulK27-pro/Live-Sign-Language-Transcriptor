import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# --- Configuration ---
DATA_DIR = 'dataset'  # Assumes 'dataset' folder has subfolders 'A', 'B', ... 'Z'
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10 # Adjustable based on need
LEARNING_RATE = 0.0001
MODEL_SAVE_NAME = 'asl_model.h5'
LABELS_FILE = 'labels.txt'

def train():
    # Check if GPU is available (optional info)
    print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

    # --- Data Preparation ---
    print(f"Loading data from {DATA_DIR}...")
    
    # Augmentation for robustness against webcam variations
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        shear_range=0.1,
        horizontal_flip=False, # Sign language is not symmetric
        fill_mode='nearest',
        validation_split=0.2 # 20% for validation
    )

    train_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    validation_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    num_classes = len(train_generator.class_indices)
    print(f"Detected {num_classes} classes: {list(train_generator.class_indices.keys())}")

    # Save class labels
    labels = {v: k for k, v in train_generator.class_indices.items()}
    with open(LABELS_FILE, 'w') as f:
        for i in range(num_classes):
            f.write(labels[i] + '\n')
    print(f"Labels saved to {LABELS_FILE}")

    # --- Model Architecture ---
    # Transfer Learning with MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # Freeze base model layers
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x) # Dropout for regularization
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # --- Training ---
    # Callbacks
    checkpoint = ModelCheckpoint(MODEL_SAVE_NAME, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    early_stop = EarlyStopping(monitor='val_loss', patience=3, verbose=1, restore_best_weights=True)

    print("Starting training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop]
    )

    print("Training finished.")
    print(f"Best model saved as {MODEL_SAVE_NAME}")

if __name__ == '__main__':
    if not os.path.exists(DATA_DIR):
        print(f"Error: Dataset directory '{DATA_DIR}' not found.")
    else:
        train()
