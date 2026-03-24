import numpy as np
from PIL import Image
from scipy.ndimage import convolve
import matplotlib.pyplot as plt


def create_random_mask(size=(3, 3)):
    return np.random.uniform(-10, 10, size)


def create_custom_mask(random_mask=False):
    rows = int(input("Введите количество строк маски: "))
    cols = int(input("Введите количество столбцов маски: "))

    if rows % 2 == 0 or cols % 2 == 0:
        raise ValueError("Размер маски должен быть нечётным, например 3x3 или 5x5.")

    if random_mask:
        return create_random_mask((rows, cols))

    mask = np.zeros((rows, cols), dtype=np.float32)

    for i in range(rows):
        for j in range(cols):
            while True:
                try:
                    mask[i, j] = float(
                        input(f"Введите значение для элемента ({i + 1}, {j + 1}): ")
                    )
                    break
                except ValueError:
                    print("Неверный ввод. Введите число.")

    return mask


def get_predefined_masks():
    gaussian_blur = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)

    sobel_vertical = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)

    sobel_horizontal = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    sharpening = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)

    box_blur = np.ones((3, 3), dtype=np.float32)

    return {
        "1": ("Гауссовское размытие", gaussian_blur),
        "2": ("Выделение вертикальных границ", sobel_vertical),
        "3": ("Выделение горизонтальных границ", sobel_horizontal),
        "4": ("Повышение резкости", sharpening),
        "5": ("Усредняющий фильтр", box_blur),
    }


def apply_mask(image, mask, iterations=1):
    result = image.astype(np.float32)
    mask_sum = np.sum(mask)

    normalized_mask = mask.copy()
    if mask_sum != 0:
        normalized_mask = normalized_mask / mask_sum

    for _ in range(iterations):
        filtered = np.zeros_like(result)

        for channel in range(result.shape[2]):
            filtered[:, :, channel] = convolve(
                result[:, :, channel],
                normalized_mask if mask_sum != 0 else mask,
                mode="nearest",
            )

        result = np.clip(filtered, 0, 255)

    return result.astype(np.uint8)


def choose_mask():
    masks = get_predefined_masks()

    while True:
        print("Выберите маску:")
        print("1. Гауссовское размытие")
        print("2. Выделение вертикальных границ")
        print("3. Выделение горизонтальных границ")
        print("4. Повышение резкости")
        print("5. Усредняющий фильтр")
        print("6. Своя маска")
        print("7. Случайная маска")

        choice = input("Введите номер маски: ")

        if choice in masks:
            name, mask = masks[choice]
            print(f"Вы выбрали: {name}")
            print(mask)
            return mask

        if choice == "6":
            mask = create_custom_mask(random_mask=False)
            print("Ваша маска:")
            print(mask)
            return mask

        if choice == "7":
            mask = create_custom_mask(random_mask=True)
            print("Случайная маска:")
            print(mask)
            return mask

        print("Некорректный номер. Попробуйте снова.")


def input_iterations():
    while True:
        try:
            iterations = int(input("Введите количество итераций: "))
            if iterations < 1:
                print("Количество итераций должно быть больше 0.")
                continue
            return iterations
        except ValueError:
            print("Введите целое число.")


def show_images(original, filtered, iterations):
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Оригинальное изображение")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(filtered)
    plt.title(f"После применения маски ({iterations} ит.)")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def load_image(default_path="input.jpg"):
    while True:
        path = input(f"Введите путь к изображению (Enter = {default_path}): ").strip()

        if path == "":
            path = default_path

        try:
            image = Image.open(path).convert("RGB")
            return np.array(image)
        except FileNotFoundError:
            print("Файл не найден. Попробуйте ещё раз.")
        except Exception as e:
            print(f"Ошибка при открытии файла: {e}")


def main():
    image = load_image()

    mask = choose_mask()
    iterations = input_iterations()
    result = apply_mask(image, mask, iterations)

    show_images(image, result, iterations)


if __name__ == "__main__":
    main()
