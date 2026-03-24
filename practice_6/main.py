import numpy as np
import matplotlib.pyplot as plt
from skimage.draw import disk, polygon
from scipy import ndimage


def create_test_figures():
    figures = []

    circle = np.zeros((20, 20), dtype=np.uint8)
    rr, cc = disk((10, 10), 8, shape=circle.shape)
    circle[rr, cc] = 1
    figures.append(("Круг", circle))

    square = np.zeros((20, 20), dtype=np.uint8)
    square[6:14, 6:14] = 1
    figures.append(("Квадрат", square))

    triangle = np.zeros((20, 20), dtype=np.uint8)
    triangle_coords = np.array([[10, 3], [17, 17], [3, 17]])
    rr, cc = polygon(triangle_coords[:, 0], triangle_coords[:, 1], triangle.shape)
    triangle[rr, cc] = 1
    figures.append(("Треугольник", triangle))

    diamond = np.zeros((20, 20), dtype=np.uint8)
    diamond_coords = np.array([[10, 3], [17, 10], [10, 17], [3, 10]])
    rr, cc = polygon(diamond_coords[:, 0], diamond_coords[:, 1], diamond.shape)
    diamond[rr, cc] = 1
    figures.append(("Ромб", diamond))

    l_shape = np.zeros((20, 20), dtype=np.uint8)
    l_shape[12:16, 4:16] = 1
    l_shape[4:16, 4:8] = 1
    figures.append(("L-образная", l_shape))

    blob = np.zeros((20, 20), dtype=np.uint8)
    np.random.seed(42)
    num_vertices = 6
    center_y, center_x = 10, 10
    radius = 8

    angles = np.linspace(0, 2 * np.pi, num_vertices, endpoint=False)
    radii = radius * (0.6 + 0.4 * np.random.rand(num_vertices))

    ys = center_y + radii * np.sin(angles)
    xs = center_x + radii * np.cos(angles)

    rr, cc = polygon(ys, xs)
    blob[rr.astype(int), cc.astype(int)] = 1
    blob = ndimage.binary_dilation(blob, np.ones((2, 2))).astype(np.uint8)
    figures.append(("Случайная округлая", blob))

    return figures


def count_faces_and_corners(binary_image):
    height, width = binary_image.shape
    padded = np.pad(binary_image, 1)

    num_open_sides = 0

    for y in range(1, height + 1):
        for x in range(1, width + 1):
            if padded[y, x] == 1:
                if padded[y - 1, x] == 0:
                    num_open_sides += 1
                if padded[y + 1, x] == 0:
                    num_open_sides += 1
                if padded[y, x - 1] == 0:
                    num_open_sides += 1
                if padded[y, x + 1] == 0:
                    num_open_sides += 1

    num_corner_blocks = 0

    # Проверяем все блоки 2x2.
    # Если в блоке 3 единицы и 1 ноль, считаем это угловой конфигурацией.
    for y in range(height + 1):
        for x in range(width + 1):
            block = padded[y:y + 2, x:x + 2]
            if np.sum(block) == 3:
                num_corner_blocks += 1

    return num_open_sides, num_corner_blocks


def perimeter_formula(binary_image):
    num_open_sides, num_corner_blocks = count_faces_and_corners(binary_image)

    perimeter = num_open_sides - 2 * num_corner_blocks + np.sqrt(2) * num_corner_blocks

    return perimeter, num_open_sides, num_corner_blocks


def calculate_metrics(binary_image):
    coords = np.argwhere(binary_image == 1)
    area = len(coords)

    if area == 0:
        return None

    y_center = coords[:, 0].mean()
    x_center = coords[:, 1].mean()

    perimeter, num_open_sides, num_corner_blocks = perimeter_formula(binary_image)
    roundness = perimeter**2 / area

    return {
        "Площадь": area,
        "Периметр": round(perimeter, 2),
        "Центр масс": (round(y_center, 2), round(x_center, 2)),
        "Округлость": round(roundness, 3),
        "Открытые стороны": num_open_sides,
        "Углы 2x2": num_corner_blocks,
    }


def visualize_figures(figures):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for index, (name, image) in enumerate(figures):
        metrics = calculate_metrics(image)
        ax = axes[index]

        ax.imshow(image, cmap="binary", interpolation="none", origin="upper")

        ax.set_xticks(np.arange(-0.5, image.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, image.shape[0], 1), minor=True)
        ax.grid(which="minor", color="lightgray", linestyle="-", linewidth=0.5)
        ax.set_xticks([])
        ax.set_yticks([])

        y_center, x_center = metrics["Центр масс"]
        ax.plot(
            x_center,
            y_center,
            "ro",
            markersize=8,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1,
        )

        text = (
            f"Площадь: {metrics['Площадь']}\n"
            f"Периметр: {metrics['Периметр']}\n"
            f"Округлость: {metrics['Округлость']}"
        )

        ax.text(
            0.05,
            0.95,
            text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(
                boxstyle="round",
                facecolor="white",
                alpha=0.8,
                edgecolor="none",
            ),
        )

        ax.set_title(name, fontsize=14, fontweight="bold")

    for index in range(len(figures), len(axes)):
        axes[index].axis("off")

    plt.suptitle(
        "Анализ геометрических фигур (формула: P = n - 2p + √2·p)",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    plt.show()


def main():
    figures = create_test_figures()
    visualize_figures(figures)


if __name__ == "__main__":
    main()
