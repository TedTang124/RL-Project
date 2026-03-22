# visualization/matplotlib_renderer.py
import matplotlib.pyplot as plt
import numpy as np

class MatplotlibRenderer:
    def __init__(self, pause=0.2):
        self.pause = pause
        self.fig, self.ax = plt.subplots()
        self.initialized = False

    def _init_board(self, board_size):
        self.ax.clear()
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_xlim(-0.5, board_size - 0.5)
        self.ax.set_ylim(board_size - 0.5, -0.5)
        self.ax.set_aspect('equal')

        # Draw cell background squares and thick borders
        for r in range(board_size):
            for c in range(board_size):
                rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                     facecolor='white', edgecolor='black', linewidth=2)
                self.ax.add_patch(rect)

        self.initialized = True

    def render(self, board, current_player=None, episode=None, step=None):
        size = board.shape[0]
        if not self.initialized:
            self._init_board(size)

        self.ax.clear()
        self._init_board(size)
        for r in range(size):
            for c in range(size):
                if board[r, c] == 1:
                    self.ax.text(c, r, "X", ha="center", va="center", fontsize=20, color="blue")
                elif board[r, c] == -1:
                    self.ax.text(c, r, "O", ha="center", va="center", fontsize=20, color="red")

        title = f"Episode {episode}, Step {step}, Player {current_player}"
        self.ax.set_title(title)
        plt.pause(self.pause)

    def _on_click(self, event):
        if event.inaxes != self.ax:
            return

        size = int(self.ax.get_xlim()[1] + 0.5)
        c = int(round(event.xdata))
        r = int(round(event.ydata))

        if 0 <= r < size and 0 <= c < size:
            self.selected_action = (r, c)

    def wait_for_action(self, timeout=None):
        self.selected_action = None
        cid = self.fig.canvas.mpl_connect("button_press_event", self._on_click)

        while self.selected_action is None:
            if not plt.fignum_exists(self.fig.number):
                break
            if timeout is not None:
                timeout -= self.pause
                if timeout <= 0:
                    break
            plt.pause(self.pause)

        self.fig.canvas.mpl_disconnect(cid)
        return self.selected_action
