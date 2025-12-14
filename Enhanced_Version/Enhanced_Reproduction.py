import sys, subprocess, pkgutil, os, random

required = ["tensorflow", "matplotlib", "numpy", "pandas"]
for pkg in required:
    if not pkgutil.find_loader(pkg):
        print(f"Installing {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

# ---------- STEP 1: Imports ----------

import tensorflow as tf
print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices('GPU')
print("Physical GPUs:", gpus)
print("Built with CUDA:", tf.test.is_built_with_cuda())
print("Is GPU available (logical):", tf.config.list_logical_devices('GPU'))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import datetime
from pathlib import Path

# Reproducibility
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

print("TensorFlow version:", tf.__version__)

# ---------- STEP 2: Config ----------

IMG_SIZE = 200              # keep same as paper
BATCH_SIZE = 64             # increased for better GPU utilization
NUM_CLASSES = 102
EPOCHS = 100
AUTOTUNE = tf.data.AUTOTUNE

OUTPUT_DIR = Path("flower_repro_output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------- STEP 3: Load dataset ----------

DATASET_DIR = Path("dataset")
train_dir = DATASET_DIR / "train"
val_dir = DATASET_DIR / "valid"
test_dir = DATASET_DIR / "test"

if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
    raise RuntimeError("Dataset folders not found (dataset/train, dataset/valid, dataset/test).")

print("Loading dataset...")
print("Train:", train_dir)
print("Val:", val_dir)
print("Test:", test_dir)

def get_sorted_classes(directory):
    class_dirs = [d.name for d in directory.iterdir() if d.is_dir()]
    class_dirs_sorted = sorted(class_dirs, key=lambda x: int(x))
    return class_dirs_sorted

train_classes = get_sorted_classes(train_dir)
class_to_idx = {name: idx for idx, name in enumerate(train_classes)}
print(f"Found {len(train_classes)} classes.")

train_ds_raw = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    label_mode='int',
    batch_size=None,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=True,
    seed=SEED,
    class_names=train_classes
)

val_ds_raw = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    label_mode='int',
    batch_size=None,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=False,
    seed=SEED,
    class_names=train_classes
)

test_has_subdirs = any(d.is_dir() for d in test_dir.iterdir())

if test_has_subdirs:
    test_ds_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        label_mode='int',
        batch_size=None,
        image_size=(IMG_SIZE, IMG_SIZE),
        shuffle=False,
        seed=SEED,
        class_names=train_classes
    )
else:
    print("Test directory has images directly. Loading without labels...")
    test_image_paths = [str(p) for p in test_dir.glob("*.jpg")]
    print("Found", len(test_image_paths), "test images")

    def load_image(path):
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
        image = tf.cast(image, tf.float32)
        return image

    test_paths_ds = tf.data.Dataset.from_tensor_slices(test_image_paths)
    test_ds_raw = test_paths_ds.map(
        lambda p: (load_image(p), tf.constant(0, dtype=tf.int32)),
        num_parallel_calls=AUTOTUNE
    )

train_ds = train_ds_raw
val_ds = val_ds_raw
test_ds = test_ds_raw

train_count = len(list(train_dir.glob("*/*.jpg")))
val_count = len(list(val_dir.glob("*/*.jpg")))
test_count = len(list(test_dir.glob("*/*.jpg"))) if test_has_subdirs else len(list(test_dir.glob("*.jpg")))

print(f"Train: {train_count}, Val: {val_count}, Test: {test_count}")

# ---------- STEP 4: Preprocessing ----------

def preprocess_image(image, label, training=False):
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0

    if training:
        image = tf.image.random_flip_left_right(image, seed=SEED)
        image = tf.image.random_brightness(image, 0.1, seed=SEED)
        image = tf.image.random_contrast(image, 0.9, 1.1, seed=SEED)
        image = tf.image.random_saturation(image, 0.9, 1.1, seed=SEED)
        image = tf.clip_by_value(image, 0.0, 1.0)

    return image, label

def prepare(ds, training=False):
    if training:
        # slightly smaller shuffle buffer to reduce overhead
        ds = ds.shuffle(1024, seed=SEED)
    ds = ds.map(lambda x, y: preprocess_image(x, y, training=training),
                num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(AUTOTUNE)
    return ds

train_ds = prepare(train_ds, training=True)
val_ds = prepare(val_ds, training=False)
test_ds = prepare(test_ds, training=False)

# ---------- STEP 5: Improved CNN (BN + wider filters) ----------

from tensorflow.keras import layers, models, regularizers

def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    l2 = 5e-5

    inputs = layers.Input(shape=input_shape)

    # Conv Block 1: 64 filters
    x = layers.Conv2D(64, 3, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(l2))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D()(x)

    # Conv Block 2: 128 filters
    x = layers.Conv2D(128, 3, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D()(x)

    # Conv Block 3: 256 filters
    x = layers.Conv2D(256, 3, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    # Conv Block 4: 256 filters
    x = layers.Conv2D(256, 3, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D()(x)

    # Global pooling
    x = layers.GlobalAveragePooling2D()(x)

    # Dense 1
    x = layers.Dense(256, use_bias=False,
                     kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.4, seed=SEED)(x)

    # Dense 2
    x = layers.Dense(128, use_bias=False,
                     kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.3, seed=SEED)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs, outputs, name="flowers102_improved_cnn")

model = build_model()
print(model.summary())

# ---------- STEP 6: Compile ----------

model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# ---------- STEP 7: Callbacks ----------

timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
checkpoint_path = OUTPUT_DIR / f"best_model_{timestamp}.h5"
history_csv = OUTPUT_DIR / f"history_{timestamp}.csv"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(checkpoint_path),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.CSVLogger(str(history_csv)),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=1e-7,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
]

# ---------- STEP 8: Train ----------

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

final_model_path = OUTPUT_DIR / f"final_model_{timestamp}.h5"
model.save(final_model_path)
print("Saved final model to", final_model_path)

# ---------- STEP 9: Evaluate ----------

test_has_subdirs_eval = any(d.is_dir() for d in test_dir.iterdir())

if test_has_subdirs_eval:
    test_results = model.evaluate(test_ds, verbose=1)
    print("Test loss, Test accuracy:", test_results)
else:
    print("Test set has no labels; using validation as final metric.")
    val_results = model.evaluate(val_ds, verbose=1)
    print("Final Validation loss, Validation accuracy:", val_results)

# ---------- STEP 10: Save history + plots ----------

hist_df = pd.DataFrame(history.history)
hist_df.to_csv(OUTPUT_DIR / f"history_dataframe_{timestamp}.csv", index=False)

plt.figure(figsize=(8, 4))
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig(OUTPUT_DIR / f"accuracy_{timestamp}.png")
plt.close()

plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(OUTPUT_DIR / f"loss_{timestamp}.png")
plt.close()

print("ALL DONE. Outputs in:", OUTPUT_DIR.resolve())
print("Best model checkpoint:", checkpoint_path)
print("Final model:", final_model_path)
