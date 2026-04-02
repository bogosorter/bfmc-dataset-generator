import os
import random

import yaml
from PIL import Image, ImageEnhance, ImageFilter

BACKGROUND_PATH = "backgrounds"
SIGNS_PATH = "signs"
OUTPUT_PATH = "output"
DISTRACTORS_PATH = "distractors"
IMAGES = 2048
SPLIT = 0.8

# Load all backgrounds
backgrounds: list[Image.Image] = []
for filename in os.listdir(BACKGROUND_PATH):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        background = Image.open(os.path.join(BACKGROUND_PATH, filename))
        backgrounds.append(background.convert("RGB"))

# Load all signs
signs: list[tuple[str, list[Image.Image]]] = list()
for directory in os.listdir(SIGNS_PATH):
    current: list[Image.Image] = list()
    for filename in os.listdir(os.path.join(SIGNS_PATH, directory)):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            sign = Image.open(os.path.join(SIGNS_PATH, directory, filename))
            current.append(sign)
    signs.append((directory, current))
signs.sort(key=lambda t: t[0])

# Load all distractors
distractors: list[Image.Image] = []
for filename in os.listdir(DISTRACTORS_PATH):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        distractor = Image.open(os.path.join(DISTRACTORS_PATH, filename))
        distractors.append(distractor)

# Define a set of filters to improve the realism of the generated images


def blur(image: Image.Image, radius: float):
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def noise(image: Image.Image, amount: float):
    noise = Image.effect_noise(image.size, amount)
    noise = noise.convert(image.mode)
    return Image.blend(image, noise, alpha=0.5)


def brightness(image: Image.Image, factor: float):
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(factor)


def rotation(image: Image.Image, angle: float):
    return image.rotate(angle, expand=True)


def skew(image: Image.Image, x_shear: float, y_shear: float):
    width, height = image.size
    xshift = abs(x_shear) * height
    yshift = abs(y_shear) * width
    new_width = width + int(round(xshift))
    new_height = height + int(round(yshift))

    # Offset must account for direction of shear to keep all corners visible
    x_offset = xshift if x_shear > 0 else 0
    y_offset = yshift if y_shear > 0 else 0

    return image.transform(
        (new_width, new_height),
        Image.AFFINE,
        (1, x_shear, -x_offset, y_shear, 1, -y_offset),
    )


def size(image: Image.Image, width: float, background: Image.Image):
    new_width = int(background.width * width)
    new_height = int(new_width * image.height / image.width)
    return image.resize((new_width, new_height), resample=Image.BICUBIC)


def crop_to_content(image: Image.Image):
    bbox = image.getbbox()
    if bbox:
        return image.crop(bbox)
    return image


def place(image: Image.Image, background: Image.Image):
    width = max(0.05, min(0.20, random.gauss(0.15, 0.2)))
    image = size(image, width=width, background=background)

    x_shear = max(-0.2, min(0.2, random.gauss(0, 0.1)))
    y_shear = max(-0.2, min(0.2, random.gauss(0, 0.1)))
    image = skew(image, x_shear=x_shear, y_shear=y_shear)

    angle = random.gauss(0, 15)
    image = rotation(image, angle=angle)

    factor = max(0.3, min(1.2, random.gauss(0.75, 0.4)))
    image = brightness(image, factor=factor)

    factor = 30
    radius = max(
        0,
        min(
            2 * image.width / factor,
            int(random.gauss(1.3 * image.width / factor, 1 * image.width / factor)),
        ),
    )
    image = blur(image, radius=radius)

    # Randomly position the sign on the background
    max_x = background.width - image.width
    max_y = background.height - image.height
    x = random.randint(0, max_x)
    y = random.randint(0, max_y)

    # Paste the sign onto the background
    image = crop_to_content(image)
    background.paste(image, (x, y), image)

    return background, (x, y, image.width, image.height)


os.makedirs(f"{OUTPUT_PATH}/images/train", exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/images/val", exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/labels/train", exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/labels/val", exist_ok=True)

with open(f"{OUTPUT_PATH}/data.yaml", "w") as f:
    yaml.dump(
        {
            "path": "datasets/bfmc-generated",
            "train": "images/train",
            "val": "images/val",
            "names": [t[0] for t in signs],
        },
        f,
    )


def generate(n: int, images_path: str, labels_path: str):
    for i in range(n):
        # Select a random background and sign, along with their indices
        bindex = random.randint(0, len(backgrounds) - 1)
        sindex = random.randint(0, len(signs) - 1)
        dindex = random.randint(0, len(distractors) - 1)
        background = backgrounds[bindex]
        signs_of_type = signs[sindex][1]
        sot_index = random.randint(0, len(signs_of_type) - 1)
        sign = signs_of_type[sot_index]
        distractor = distractors[dindex]

        background = background.copy()
        background, (x, y, w, h) = place(sign, background)
        background, _ = place(distractor, background)

        # Save the generated image
        output_filename = f"{images_path}/generated_{i}.png"
        background.save(output_filename)

        # Save the label in YOLO format
        label_filename = f"{labels_path}/generated_{i}.txt"
        with open(label_filename, "w") as f:
            # Class index, normalized center x, normalized center y, normalized width, normalized height
            class_index = sindex
            center_x = (x + w / 2) / background.width
            center_y = (y + h / 2) / background.height
            width = w / background.width
            height = h / background.height
            f.write(f"{class_index} {center_x} {center_y} {width} {height}\n")

        print(f"\r{i + 1}/{n}", end="")


train_images = int(IMAGES * SPLIT)
val_images = IMAGES - train_images

print(
    f"Generating {train_images} training images and {val_images} validation images..."
)
generate(train_images, f"{OUTPUT_PATH}/images/train", f"{OUTPUT_PATH}/labels/train")
print()
generate(val_images, f"{OUTPUT_PATH}/images/val", f"{OUTPUT_PATH}/labels/val")
print()
