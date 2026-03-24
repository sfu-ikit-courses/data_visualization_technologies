import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from PIL import Image
from math import pi, sqrt


def load_grayscale_image(default_path="input.jpg") -> np.ndarray:
    while True:
        path = input(f"Введите путь к изображению (Enter = {default_path}): ").strip()

        if path == "":
            path = default_path

        try:
            image = Image.open(path).convert("L")
            return np.array(image, dtype=np.uint8)
        except FileNotFoundError:
            print("Файл не найден. Попробуйте ещё раз.")
        except Exception as error:
            print(f"Ошибка при открытии файла: {error}")


def binary_threshold(
    image: np.ndarray, threshold: int, invert: bool = False
) -> np.ndarray:
    if invert:
        return (image < threshold).astype(np.uint8)
    return (image >= threshold).astype(np.uint8)


def otsu_threshold(image: np.ndarray) -> int:
    histogram, _ = np.histogram(image.ravel(), bins=256, range=(0, 256))
    total_pixels = image.size
    total_brightness = np.dot(np.arange(256), histogram)

    background_sum = 0
    background_weight = 0
    best_threshold = 0
    max_between_class_variance = -1

    # Перебираем все пороги и выбираем тот,
    # при котором классы фона и объекта разделяются лучше всего.
    for threshold in range(256):
        background_weight += histogram[threshold]
        if background_weight == 0:
            continue

        foreground_weight = total_pixels - background_weight
        if foreground_weight == 0:
            break

        background_sum += threshold * histogram[threshold]
        background_mean = background_sum / background_weight
        foreground_mean = (total_brightness - background_sum) / foreground_weight

        between_class_variance = (
            background_weight
            * foreground_weight
            * (background_mean - foreground_mean) ** 2
        )

        if between_class_variance > max_between_class_variance:
            max_between_class_variance = between_class_variance
            best_threshold = threshold

    return best_threshold


def connected_components(binary_image: np.ndarray):
    height, width = binary_image.shape
    labels = np.zeros((height, width), dtype=np.int32)
    components = []
    current_label = 0
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for y in range(height):
        for x in range(width):
            if binary_image[y, x] == 1 and labels[y, x] == 0:
                current_label += 1
                stack = [(y, x)]
                labels[y, x] = current_label
                component_pixels = []

                while stack:
                    cy, cx = stack.pop()
                    component_pixels.append((cy, cx))

                    for dy, dx in neighbors:
                        ny, nx = cy + dy, cx + dx

                        if (
                            0 <= ny < height
                            and 0 <= nx < width
                            and binary_image[ny, nx] == 1
                            and labels[ny, nx] == 0
                        ):
                            labels[ny, nx] = current_label
                            stack.append((ny, nx))

                components.append(component_pixels)

    return labels, components


def largest_component(binary_image: np.ndarray) -> np.ndarray:
    _, components = connected_components(binary_image)

    if not components:
        return np.zeros_like(binary_image, dtype=np.uint8)

    largest = max(components, key=len)
    result = np.zeros_like(binary_image, dtype=np.uint8)

    for y, x in largest:
        result[y, x] = 1

    return result


def area(binary_object: np.ndarray) -> int:
    return int(np.sum(binary_object))


def centroid_unique_coords(binary_object: np.ndarray):
    ys, xs = np.where(binary_object == 1)

    if len(xs) == 0:
        return None

    unique_x = np.unique(xs)
    unique_y = np.unique(ys)

    cx = float(np.mean(unique_x))
    cy = float(np.mean(unique_y))
    return cx, cy


def centroid_exact(binary_object: np.ndarray):
    ys, xs = np.where(binary_object == 1)

    if len(xs) == 0:
        return None

    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    return cx, cy


def perimeter_by_sides(binary_object: np.ndarray) -> int:
    height, width = binary_object.shape
    perimeter = 0

    for y in range(height):
        for x in range(width):
            if binary_object[y, x] == 1:
                if y == 0 or binary_object[y - 1, x] == 0:
                    perimeter += 1
                if y == height - 1 or binary_object[y + 1, x] == 0:
                    perimeter += 1
                if x == 0 or binary_object[y, x - 1] == 0:
                    perimeter += 1
                if x == width - 1 or binary_object[y, x + 1] == 0:
                    perimeter += 1

    return perimeter


def boundary_pixels(binary_object: np.ndarray):
    height, width = binary_object.shape
    boundary = []

    for y in range(height):
        for x in range(width):
            if binary_object[y, x] == 1:
                neighbors = [
                    (y - 1, x),
                    (y + 1, x),
                    (y, x - 1),
                    (y, x + 1),
                    (y - 1, x - 1),
                    (y - 1, x + 1),
                    (y + 1, x - 1),
                    (y + 1, x + 1),
                ]

                for ny, nx in neighbors:
                    if (
                        ny < 0
                        or ny >= height
                        or nx < 0
                        or nx >= width
                        or binary_object[ny, nx] == 0
                    ):
                        boundary.append((y, x))
                        break

    return boundary


def perimeter_diagonal_approx(binary_object: np.ndarray) -> float:
    boundary = set(boundary_pixels(binary_object))
    if not boundary:
        return 0.0

    orthogonal_links = 0
    diagonal_links = 0

    for y, x in boundary:
        for ny, nx in [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]:
            if (ny, nx) in boundary:
                orthogonal_links += 1

        for ny, nx in [(y - 1, x - 1), (y - 1, x + 1), (y + 1, x - 1), (y + 1, x + 1)]:
            if (ny, nx) in boundary:
                diagonal_links += 1

    orthogonal_links /= 2
    diagonal_links /= 2

    perimeter = orthogonal_links + diagonal_links * sqrt(2)
    return perimeter / 2 if perimeter > 0 else 0.0


def roundness(area_value: float, perimeter_value: float):
    if area_value == 0:
        return None
    return (perimeter_value**2) / area_value


def plot_histogram(image: np.ndarray):
    histogram, _ = np.histogram(image.ravel(), bins=256, range=(0, 256))

    plt.figure(figsize=(8, 4))
    plt.title("Гистограмма яркости")
    plt.bar(np.arange(256), histogram, width=1.0)
    plt.xlabel("Яркость")
    plt.ylabel("Количество пикселей")
    plt.xlim(0, 255)
    plt.show()


def analyze_object(binary_image: np.ndarray, title="Анализ объекта"):
    object_mask = largest_component(binary_image)

    object_area = area(object_mask)
    approx_centroid = centroid_unique_coords(object_mask)
    exact_centroid = centroid_exact(object_mask)
    perimeter_1 = perimeter_by_sides(object_mask)
    perimeter_2 = perimeter_diagonal_approx(object_mask)
    roundness_1 = roundness(object_area, perimeter_1)
    roundness_2 = roundness(object_area, perimeter_2)

    print(f"\n--- {title} ---")
    print(f"Площадь S = {object_area}")

    if approx_centroid is None:
        print("Центр масс (приближенный): объект не найден")
    else:
        print(
            f"Центр масс (приближенный, по уникальным координатам): "
            f"x = {approx_centroid[0]:.2f}, y = {approx_centroid[1]:.2f}"
        )

    if exact_centroid is None:
        print("Центр масс (точный): объект не найден")
    else:
        print(
            f"Центр масс (точный): "
            f"x = {exact_centroid[0]:.2f}, y = {exact_centroid[1]:.2f}"
        )

    print(f"Периметр P1 (по открытым сторонам) = {perimeter_1}")
    print(f"Периметр P2 (диагональная аппроксимация) = {perimeter_2:.2f}")

    if roundness_1 is None or roundness_2 is None:
        print("Округлость не вычисляется: объект не найден")
    else:
        print(f"Коэффициент округлости O1 = P1^2 / S = {roundness_1:.4f}")
        print(f"Коэффициент округлости O2 = P2^2 / S = {roundness_2:.4f}")
        print(f"Для круга идеальное значение около 4*pi = {4 * pi:.4f}")

    plt.figure(figsize=(6, 6))
    plt.imshow(object_mask, cmap="gray")
    plt.title(title)

    if approx_centroid is not None:
        plt.plot(approx_centroid[0], approx_centroid[1], "ro", label="ЦМ приближенный")

    if exact_centroid is not None:
        plt.plot(exact_centroid[0], exact_centroid[1], "bo", label="ЦМ точный")

    if approx_centroid is not None or exact_centroid is not None:
        plt.legend()

    plt.axis("off")
    plt.show()


def interactive_single_threshold(image: np.ndarray):
    initial_threshold = 128
    initial_binary = binary_threshold(image, initial_threshold)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    plt.subplots_adjust(bottom=0.25)

    ax_original, ax_binary = axes

    ax_original.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax_original.set_title("Исходное изображение")
    ax_original.axis("off")

    binary_plot = ax_binary.imshow(initial_binary, cmap="gray", vmin=0, vmax=1)
    ax_binary.set_title(f"Бинаризация, порог = {initial_threshold}")
    ax_binary.axis("off")

    slider_axis = plt.axes([0.2, 0.1, 0.6, 0.03])
    slider = Slider(slider_axis, "Порог", 0, 255, valinit=initial_threshold, valstep=1)

    def update(_):
        threshold = int(slider.val)
        new_binary = binary_threshold(image, threshold)
        binary_plot.set_data(new_binary)
        ax_binary.set_title(f"Бинаризация, порог = {threshold}")
        figure.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


def main():
    image = load_grayscale_image()

    plot_histogram(image)
    interactive_single_threshold(image)

    otsu_t = otsu_threshold(image)
    print(f"Автоматический порог Оцу: {otsu_t}")

    binary_otsu = binary_threshold(image, otsu_t)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title("Исходное изображение")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(binary_otsu, cmap="gray", vmin=0, vmax=1)
    plt.title(f"Бинаризация Оцу, t = {otsu_t}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    analyze_object(binary_otsu, title="Характеристики крупнейшего объекта")


if __name__ == "__main__":
    main()
