import os
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

dataset, info = tfds.load('oxford_iiit_pet', with_info=True) # Load the Oxford-IIIT Pet dataset

# --------------------------
# Configuration
# ---------------------------
IMAGE_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 5
OUTPUT_CHANNELS = 3 # number of output channels in the segmentation mask (background, pet, border)
BUFFER_SIZE = 1000
VAL_SUBSPLITS = 5

# Define a function to normalize the input images and masks
#That gives us 3 classes:
# 0: background
# 1: pet
# 2: border
def normalize(input_image, input_mask):
    input_image = tf.cast(input_image, tf.float32) / 255.0
    input_mask -= 1
    return input_image, input_mask

#training image loader
# This takes one data sample and prepares it for training (beacuse all inputs to a neural network need a constant size). It resizes the image and mask to 128x128 pixels, applies random horizontal flipping for data augmentation, and normalizes the pixel values of the image to be between 0 and 1. The mask is also adjusted to have class labels starting from 0.
@tf.function
def load_image_train(datapoint):
    input_image = tf.image.resize(datapoint['image'], (IMAGE_SIZE, IMAGE_SIZE))
    input_mask = tf.image.resize(
        datapoint['segmentation_mask'],
        (IMAGE_SIZE, IMAGE_SIZE),
        method=tf.image.ResizeMethod.NEAREST_NEIGHBOR
    )

    if tf.random.uniform(()) > 0.5:
        input_image = tf.image.flip_left_right(input_image)
        input_mask = tf.image.flip_left_right(input_mask)

    input_image, input_mask = normalize(input_image, input_mask)

    return input_image, input_mask

#test image loader
def load_image_test(datapoint):
    input_image = tf.image.resize(datapoint['image'], (IMAGE_SIZE, IMAGE_SIZE))
    input_mask = tf.image.resize(
        datapoint['segmentation_mask'],
        (IMAGE_SIZE, IMAGE_SIZE),
        method=tf.image.ResizeMethod.NEAREST_NEIGHBOR
    )

    input_image, input_mask = normalize(input_image, input_mask)

    return input_image, input_mask

#create dataset constants
TRAIN_LENGTH = info.splits['train'].num_examples
STEPS_PER_EPOCH = TRAIN_LENGTH // BATCH_SIZE

#prepare the training and test datasets
train = dataset['train'].map(load_image_train, num_parallel_calls=tf.data.AUTOTUNE)
test = dataset['test'].map(load_image_test)

train_dataset = train.cache().shuffle(BUFFER_SIZE).batch(BATCH_SIZE).repeat()
train_dataset = train_dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

test_dataset = test.batch(BATCH_SIZE)

#create a function to display images and masks
def display(display_list):
    plt.figure(figsize=(15, 5))

    title = ['Input Image', 'True Mask', 'Predicted Mask']

    for i in range(len(display_list)):
        plt.subplot(1, len(display_list), i + 1)
        plt.title(title[i] if i < len(title) else f"Image {i}")
        plt.imshow(tf.keras.utils.array_to_img(display_list[i]))
        plt.axis('off')

    plt.tight_layout()
    plt.show()

#preview 1 image mask
for image, mask in train.take(1):
    sample_image, sample_mask = image, mask

# display([sample_image, sample_mask]) ---------------------------------------------- output file commented out

#load MobileNetV2 as the encoder
base_model = tf.keras.applications.MobileNetV2(input_shape=[IMAGE_SIZE, IMAGE_SIZE, 3], include_top=False)

#intermediate layers for skip connections
layer_names = [
    'block_1_expand_relu',   # 64x64
    'block_3_expand_relu',   # 32x32
    'block_6_expand_relu',   # 16x16
    'block_13_expand_relu',  # 8x8
    'block_16_project',      # 4x4
]

base_model_outputs = [base_model.get_layer(name).output for name in layer_names]
down_stack = tf.keras.Model(inputs=base_model.input, outputs=base_model_outputs)
down_stack.trainable = False

#upsample block function
def upsample(filters, size):
    initializer = tf.random_normal_initializer(0., 0.02)

    result = tf.keras.Sequential()
    result.add(
        tf.keras.layers.Conv2DTranspose(
            filters,
            size,
            strides=2,
            padding='same',
            kernel_initializer=initializer,
            use_bias=False
        )
    )
    result.add(tf.keras.layers.BatchNormalization())
    result.add(tf.keras.layers.ReLU())

    return result

#decoder stack
up_stack = [
    upsample(512, 3),  # 4x4 -> 8x8
    upsample(256, 3),  # 8x8 -> 16x16
    upsample(128, 3),  # 16x16 -> 32x32
    upsample(64, 3),   # 32x32 -> 64x64
]

#full U-Net model
def unet_model(output_channels):
    inputs = tf.keras.layers.Input(shape=[IMAGE_SIZE, IMAGE_SIZE, 3])

    skips = down_stack(inputs)
    x = skips[-1]
    skips = reversed(skips[:-1])

    for up, skip in zip(up_stack, skips):
        x = up(x)
        concat = tf.keras.layers.Concatenate()
        x = concat([x, skip])

    last = tf.keras.layers.Conv2DTranspose(
        output_channels,
        3,
        strides=2,
        padding='same'
    )

    x = last(x)

    return tf.keras.Model(inputs=inputs, outputs=x)

# Compile model
model = unet_model(OUTPUT_CHANNELS)

#IoU metric
def iou_metric(y_true, y_pred):
    y_true = tf.cast(y_true, tf.int32)
    y_true = tf.squeeze(y_true, axis=-1)  # [batch, 128, 128]

    y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)  # [batch, 128, 128]

    y_true_one_hot = tf.one_hot(y_true, depth=OUTPUT_CHANNELS)
    y_pred_one_hot = tf.one_hot(y_pred, depth=OUTPUT_CHANNELS)

    y_true_one_hot = tf.cast(y_true_one_hot, tf.float32)
    y_pred_one_hot = tf.cast(y_pred_one_hot, tf.float32)

    intersection = tf.reduce_sum(y_true_one_hot * y_pred_one_hot, axis=[1, 2, 3])
    union = tf.reduce_sum(y_true_one_hot + y_pred_one_hot, axis=[1, 2, 3]) - intersection

    iou = (intersection + 1e-7) / (union + 1e-7)
    return tf.reduce_mean(iou)

#Dice metric
def dice_coefficient(y_true, y_pred):
    y_true = tf.cast(y_true, tf.int32)
    y_true = tf.squeeze(y_true, axis=-1)  # [batch, 128, 128]

    y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)  # [batch, 128, 128]

    y_true_one_hot = tf.one_hot(y_true, depth=OUTPUT_CHANNELS)
    y_pred_one_hot = tf.one_hot(y_pred, depth=OUTPUT_CHANNELS)

    y_true_one_hot = tf.cast(y_true_one_hot, tf.float32)
    y_pred_one_hot = tf.cast(y_pred_one_hot, tf.float32)

    intersection = tf.reduce_sum(y_true_one_hot * y_pred_one_hot, axis=[1, 2, 3])
    denominator = tf.reduce_sum(y_true_one_hot + y_pred_one_hot, axis=[1, 2, 3])

    dice = (2.0 * intersection + 1e-7) / (denominator + 1e-7)
    return tf.reduce_mean(dice)

# Accuracy, IoU, and Dice coefficient metrics are used to evaluate the performance of the segmentation model. Accuracy measures the overall correctness of the predictions, while IoU and Dice coefficient specifically evaluate the overlap between the predicted masks and the true masks, which is crucial for segmentation tasks. The model is compiled with the Adam optimizer and sparse categorical cross-entropy loss, which is suitable for multi-class segmentation problems where the target labels are integers representing class indices.
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy', iou_metric, dice_coefficient]
)

#print model summary
model.summary()

#convert model outputs into a mask
def create_mask(pred_mask):
    pred_mask = tf.argmax(pred_mask, axis=-1)
    pred_mask = pred_mask[..., tf.newaxis]
    return pred_mask[0]

# prediction display
def show_predictions(dataset=None, num=1):
    if dataset:
        for image, mask in dataset.take(num):
            pred_mask = model.predict(image)
            display([image[0], mask[0], create_mask(pred_mask)])
    else:
        pred_mask = model.predict(sample_image[tf.newaxis, ...])
        display([sample_image, sample_mask, create_mask(pred_mask)])

# show_predictions() ---------------------------------------------- output file commented out

#training configuration
VALIDATION_STEPS = info.splits['test'].num_examples // BATCH_SIZE // VAL_SUBSPLITS

#training callback
class DisplayCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"\nFinished epoch {epoch + 1}\n")

# Train the model
model_history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    steps_per_epoch=STEPS_PER_EPOCH,
    validation_steps=VALIDATION_STEPS,
    validation_data=test_dataset,
    callbacks=[DisplayCallback()]
)

#extract loss history
loss = model_history.history['loss']
val_loss = model_history.history['val_loss']

epochs_range = range(EPOCHS)

#plot and save training/validation loss
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, loss, 'r', label='Training loss')
plt.plot(epochs_range, val_loss, 'bo', label='Validation loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()

plot_path = os.path.join("outputs", "plots", "training_validation_loss.png")
plt.savefig(plot_path)
plt.show()

#show a few test predictions
# show_predictions(test_dataset, 3) ---------------------------------------------- output file commented out

# Save the trained model
model.save(os.path.join("outputs", "models", "pet_segmentation_model.keras"))

# Save predictions for a few test images
def save_predictions(dataset, num=3):
    index = 1
    for image, mask in dataset.take(num):
        pred_mask = model.predict(image)
        predicted = create_mask(pred_mask)

        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.title("Input Image")
        plt.imshow(tf.keras.utils.array_to_img(image[0]))
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.title("True Mask")
        plt.imshow(tf.keras.utils.array_to_img(mask[0]))
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.title("Predicted Mask")
        plt.imshow(tf.keras.utils.array_to_img(predicted))
        plt.axis("off")

        plt.tight_layout()

        save_path = os.path.join("outputs", "predictions", f"prediction_{index}.png")
        plt.savefig(save_path)
        plt.close()

        index += 1

save_predictions(test_dataset, 3)
