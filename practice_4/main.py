import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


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


def label_connected_components(binary_image):
    height, width = binary_image.shape
    labels = np.zeros((height, width), dtype=np.int32)
    current_label = 0

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for y in range(height):
        for x in range(width):
            if binary_image[y, x] == 1 and labels[y, x] == 0:
                current_label += 1
                stack = [(y, x)]
                labels[y, x] = current_label

                # Обходим весь связный объект через стек
                # и присваиваем всем его пикселям одну и ту же метку.
                while stack:
                    cy, cx = stack.pop()

                    for dy, dx in neighbors:
                        ny = cy + dy
                        nx = cx + dx

                        if (
                            0 <= ny < height
                            and 0 <= nx < width
                            and binary_image[ny, nx] == 1
                            and labels[ny, nx] == 0
                        ):
                            labels[ny, nx] = current_label
                            stack.append((ny, nx))

    return labels, current_label


def visualize_labeling(binary_image, labeled_image, num_objects):
    rng = np.random.default_rng(42)

    colors = [(0, 0, 0)]
    for _ in range(num_objects):
        colors.append(rng.random(3))

    cmap = mcolors.ListedColormap(colors)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(binary_image, cmap="gray")
    plt.title("Исходное бинарное изображение")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(labeled_image, cmap=cmap, vmin=0, vmax=num_objects)
    plt.title(f"Маркированные объекты: {num_objects}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    binary_image = create_binary_stars(board_size=(300, 300), num_stars=10)
    labeled_image, num_objects = label_connected_components(binary_image)

    print(f"Количество найденных объектов: {num_objects}")
    visualize_labeling(binary_image, labeled_image, num_objects)


if __name__ == "__main__":
    main()
