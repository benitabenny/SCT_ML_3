import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint

# 1. INCREASE Augmentation (Added width/height shifts)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_data = train_datagen.flow_from_directory(
    'training_set/training_set',
    target_size=(224,224),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    'training_set/training_set',
    target_size=(224,224),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

# 2. INCREASE Model Intelligence (Using Transfer Learning)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), 
    include_top=False, 
    weights='imagenet'
)
base_model.trainable = False # Freeze pre-trained weights

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. SAVE as .h5 for better compatibility with your Streamlit app
checkpoint = ModelCheckpoint(
    "model.h5", 
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# 4. INCREASE Epochs to 25
model.fit(
    train_data,
    validation_data=val_data,
    epochs=25, 
    callbacks=[checkpoint]
)

model.save("model.h5")