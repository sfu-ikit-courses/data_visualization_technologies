import tkinter as tk
import numpy as np


LETTER_TEMPLATES = {
    "а": np.array(
        [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
        ],
        dtype=np.uint8,
    ),
    "г": np.array(
        [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    ),
    "е": np.array(
        [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    ),
    "н": np.array(
        [
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
        ],
        dtype=np.uint8,
    ),
    "п": np.array(
        [
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
        ],
        dtype=np.uint8,
    ),
}


def xor_distance(matrix_a, matrix_b):
    return int(np.sum(np.bitwise_xor(matrix_a, matrix_b)))


def recognize_letter(user_matrix, templates):
    results = []

    for letter, template in templates.items():
        distance = xor_distance(user_matrix, template)
        results.append((letter, distance))

    results.sort(key=lambda item: item[1])
    return results


class LetterRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Распознавание букв")

        self.grid_size = 5
        self.cell_size = 60
        self.user_input = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
        self.cell_ids = {}

        canvas_size = self.grid_size * self.cell_size
        self.canvas = tk.Canvas(root, width=canvas_size, height=canvas_size)
        self.canvas.pack(pady=10)

        self.create_grid()

        self.recognize_button = tk.Button(
            root,
            text="Распознать букву",
            command=self.recognize,
        )
        self.recognize_button.pack(pady=5)

        self.clear_button = tk.Button(
            root,
            text="Очистить",
            command=self.clear_canvas,
        )
        self.clear_button.pack(pady=5)

        self.result_label = tk.Label(root, text="", font=("Arial", 13), justify="left")
        self.result_label.pack(pady=10)

    def create_grid(self):
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                x1 = col * self.cell_size
                y1 = row * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size

                cell_id = self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill="white", outline="gray"
                )

                self.cell_ids[(row, col)] = cell_id

                self.canvas.tag_bind(
                    cell_id,
                    "<Button-1>",
                    lambda event, r=row, c=col: self.toggle_cell(r, c),
                )

    def toggle_cell(self, row, col):
        cell_id = self.cell_ids[(row, col)]
        current_value = self.user_input[row, col]

        # Одновременно меняем и матрицу, и цвет клетки, чтобы состояние не расходилось.
        if current_value == 0:
            self.user_input[row, col] = 1
            self.canvas.itemconfig(cell_id, fill="black")
        else:
            self.user_input[row, col] = 0
            self.canvas.itemconfig(cell_id, fill="white")

    def recognize(self):
        results = recognize_letter(self.user_input, LETTER_TEMPLATES)
        best_letter, best_score = results[0]

        lines = ["Результаты сравнения:"]
        for letter, score in results:
            lines.append(f"{letter}: XOR = {score}")

        lines.append("")
        lines.append(f"Наиболее похожая буква: {best_letter}")

        self.result_label.config(text="\n".join(lines))

    def clear_canvas(self):
        self.user_input.fill(0)

        for cell_id in self.cell_ids.values():
            self.canvas.itemconfig(cell_id, fill="white")

        self.result_label.config(text="")


if __name__ == "__main__":
    root = tk.Tk()
    app = LetterRecognitionApp(root)
    root.mainloop()
