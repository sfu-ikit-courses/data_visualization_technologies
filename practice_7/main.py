import numpy as np
import matplotlib.pyplot as plt


def create_image():
    image = np.zeros((20, 20), dtype=np.uint8)

    image[5:14, 4:8] = 1
    image[10:14, 8:15] = 1
    image[4:7, 10:13] = 1

    return image


def dilation(binary_image, structuring_element):
    height, width = binary_image.shape
    se_height, se_width = structuring_element.shape
    center_y, center_x = se_height // 2, se_width // 2

    result = np.zeros_like(binary_image, dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            if binary_image[y, x] == 1:
                # Если нашли пиксель объекта, переносим форму структурного элемента
                # в результирующее изображение с центром в этой точке.
                for j in range(se_height):
                    for i in range(se_width):
                        if structuring_element[j, i] == 1:
                            ny = y + (j - center_y)
                            nx = x + (i - center_x)

                            if 0 <= ny < height and 0 <= nx < width:
                                result[ny, nx] = 1

    return result


def erosion(binary_image, structuring_element):
    height, width = binary_image.shape
    se_height, se_width = structuring_element.shape
    center_y, center_x = se_height // 2, se_width // 2

    result = np.zeros_like(binary_image, dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            fits = True

            # Проверяем, помещается ли структурный элемент целиком внутрь объекта,
            # если его центр поставить в текущую точку.
            for j in range(se_height):
                for i in range(se_width):
                    if structuring_element[j, i] == 1:
                        ny = y + (j - center_y)
                        nx = x + (i - center_x)

                        if not (0 <= ny < height and 0 <= nx < width):
                            fits = False
                            break

                        if binary_image[ny, nx] == 0:
                            fits = False
                            break

                if not fits:
                    break

            if fits:
                result[y, x] = 1

    return result


def show_images(images, titles):
    fig, axes = plt.subplots(1, len(images), figsize=(15, 5))

    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image, cmap="binary", interpolation="nearest", origin="upper")

        ax.set_xticks(np.arange(-0.5, image.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, image.shape[0], 1), minor=True)
        ax.grid(which="minor", color="lightgray", linewidth=0.8)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=13)

    plt.tight_layout()
    plt.show()


def main():
    image = create_image()
    structuring_element = np.ones((3, 3), dtype=np.uint8)

    dilated = dilation(image, structuring_element)
    closed = erosion(dilated, structuring_element)

    show_images(
        [image, dilated, closed],
        ["Исходное изображение", "Наращивание", "Эрозия после наращивания"],
    )


if __name__ == "__main__":
    main()
