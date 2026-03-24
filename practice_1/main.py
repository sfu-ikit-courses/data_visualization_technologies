import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label


def create_binary_stars(board_size=(500, 500), num_stars=40):
    height, width = board_size
    image = np.zeros((height, width), dtype=np.uint8)

    for _ in range(num_stars):
        center_y = np.random.randint(0, height)
        center_x = np.random.randint(0, width)
        radius = np.random.randint(2, 50)

        y_min = max(0, center_y - radius)
        y_max = min(height, center_y + radius)
        x_min = max(0, center_x - radius)
        x_max = min(width, center_x + radius)

        y, x = np.ogrid[
            y_min - center_y:y_max - center_y,
            x_min - center_x:x_max - center_x,
        ]

        semi_axis_x = np.random.uniform(1, radius)
        semi_axis_y = np.random.uniform(1, radius)

        ellipse_mask = (x**2 / semi_axis_x**2 + y**2 / semi_axis_y**2) <= 1
        image[y_min:y_max, x_min:x_max] |= ellipse_mask.astype(np.uint8)

    return image


def count_objects_with_label(image):
    _, num_objects = label(image)
    return num_objects


def count_objects_with_topology(image):
    height, width = image.shape
    padded_image = np.pad(image, ((1, 1), (1, 1)), mode="constant", constant_values=0)

    q1_count = 0
    q3_count = 0

    # Просматриваем все окна 2x2.
    # По количеству единиц в таком окне считаем топологические характеристики изображения.
    for y in range(height + 1):
        for x in range(width + 1):
            block = padded_image[y:y + 2, x:x + 2]
            ones_count = np.sum(block)

            if ones_count == 1:
                q1_count += 1
            elif ones_count == 3:
                q3_count += 1

    # Формула позволяет вычислить количество связных компонент бинарного изображения.
    num_objects = (q1_count - q3_count) / 4
    return int(num_objects)


def show_image(image, num_objects):
    plt.figure(figsize=(8, 8), facecolor="black")
    plt.imshow(image, cmap="gray", interpolation="nearest")
    plt.axis("off")
    plt.text(
        0.5,
        1.02,
        f"Количество объектов: {num_objects}",
        fontsize=15,
        color="red",
        ha="center",
        va="bottom",
        transform=plt.gca().transAxes,
    )
    plt.show()


def main():
    image = create_binary_stars(board_size=(500, 500), num_stars=10)

    objects_by_label = count_objects_with_label(image)
    objects_by_topology = count_objects_with_topology(image)

    print(f"Количество объектов через scipy.ndimage.label: {objects_by_label}")
    print(f"Количество объектов через топологическую формулу: {objects_by_topology}")

    show_image(image, objects_by_topology)


if __name__ == "__main__":
    main()
