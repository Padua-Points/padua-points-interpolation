import math
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# --------------------------------------------------
# Erzeugende Kurve γ_n(t)
# --------------------------------------------------

def gamma(n, t):
    return math.cos(n * t), math.cos((n + 1) * t)


# --------------------------------------------------
# GUI Klasse
# --------------------------------------------------

class PaduaAnimation:
    def __init__(self, master):
        self.master = master
        master.title("Animation der Padua-Punkte")
        master.geometry("1300x800")

        # ---------------- Eingabe ----------------
        frame_top = tk.Frame(master)
        frame_top.pack(pady=10)

        tk.Label(
            frame_top,
            text="Für welche natürliche Zahl n sollen die Padua-Punkte geplottet werden?"
        ).pack(side=tk.LEFT, padx=5)

        self.entry_n = tk.Entry(frame_top, width=5)
        self.entry_n.insert(0, "5")
        self.entry_n.pack(side=tk.LEFT, padx=5)

        tk.Button(frame_top, text="Play",
                  command=self.start_or_resume_animation,
                  width=10).pack(side=tk.LEFT, padx=5)

        tk.Button(frame_top, text="Pause",
                  command=self.pause_animation,
                  width=10).pack(side=tk.LEFT, padx=5)

        tk.Button(frame_top, text="Reset",
                  command=self.reset_animation,
                  width=10).pack(side=tk.LEFT, padx=5)

        # ---------------- Plot ----------------
        frame_main = tk.Frame(master)
        frame_main.pack(fill=tk.BOTH, expand=True)

        frame_plot = tk.Frame(frame_main)
        frame_plot.pack(side=tk.LEFT, padx=20, pady=20)

        self.figure = Figure(figsize=(7, 7))
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.set_xlim([-1.1, 1.1])
        self.ax.set_ylim([-1.1, 1.1])
        self.ax.grid()

        self.canvas = FigureCanvasTkAgg(self.figure, master=frame_plot)
        self.canvas.get_tk_widget().pack()

        # Informationsbereich rechts (zentriert)
        frame_info_container = tk.Frame(frame_main)
        frame_info_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        frame_info = tk.Frame(frame_info_container)
        frame_info.place(relx=0.5, rely=0.5, anchor="center")

        self.label_t = tk.Label(
            frame_info,
            text="t = 0.000",
            fg="red",
            font=("Arial", 16)
        )
        self.label_t.pack(pady=20)

        self.label_gamma = tk.Label(
            frame_info,
            text="γ(t) = (0.000, 0.000)",
            font=("Arial", 16)
        )
        self.label_gamma.pack(pady=20)

        self.is_running = False
        self.is_paused = False

    # --------------------------------------------------
    # Start
    # --------------------------------------------------

    def start_or_resume_animation(self):
        if not self.is_running:
            try:
                self.n = int(self.entry_n.get())
                if self.n <= 0:
                    raise ValueError
            except ValueError:
                self.label_t.config(text="Bitte n > 0 eingeben!")
                return

            self.N = self.n * (self.n + 1)
            self.prepare_plot()
            self.is_running = True
            self.is_paused = False
            self.index = 0
            self.animate()

        elif self.is_paused:
            self.is_paused = False
            self.animate()

    # --------------------------------------------------
    # Vorbereitung (KEINE Kurve vorab!)
    # --------------------------------------------------

    def prepare_plot(self):
        self.ax.cla()
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.set_xlim([-1.1, 1.1])
        self.ax.set_ylim([-1.1, 1.1])
        self.ax.grid()

        # dynamische Kurve
        self.curve_t = []
        self.curve_x = []
        self.curve_y = []

        self.curve_line, = self.ax.plot([], [], color="blue", lw=1.5)

        # bewegter Punkt
        self.moving_point, = self.ax.plot([], [], 'bo')

        # Padua Punkte
        self.padua_points = {}

        self.canvas.draw_idle()

    # --------------------------------------------------
    # Animation
    # --------------------------------------------------

    def animate(self):
        if not self.is_running or self.is_paused:
            return

        if self.index > self.N:
            return

        t = self.index * math.pi / self.N
        x, y = gamma(self.n, t)

        # -------------------------------
        # Kurve: glatte Rekonstruktion
        # -------------------------------
        self.curve_t.append(t)

        # NICHT nur Punkt hinzufügen --> sondern glatte Abtastung
        # (Re-approximation der echten Funktion bis t_max)
        samples = 300
        t_vals = [i * self.curve_t[-1] / samples for i in range(samples + 1)]

        x_vals = [math.cos(self.n * ti) for ti in t_vals]
        y_vals = [math.cos((self.n + 1) * ti) for ti in t_vals]

        self.curve_line.set_data(x_vals, y_vals)

        # bewegter Punkt
        self.moving_point.set_data([x], [y])

        # Info
        self.label_t.config(text=f"t = {t:.3f}")
        self.label_gamma.config(text=f"γ(t) = ({x:.3f}, {y:.3f})")

        # -------------------------------
        # Padua Punkte
        # -------------------------------
        key = (round(x, 10), round(y, 10))

        if key not in self.padua_points:
            self.padua_points[key] = self.ax.scatter(x, y, color="red", zorder=3)
        else:
            sc = self.padua_points[key]
            sc.set_color("yellow")
            self.master.after(150, lambda s=sc: self.restore(s))

        self.canvas.draw_idle()

        self.index += 1
        self.master.after(500, self.animate) # für n <= 4
        #self.master.after(200, self.animate) # für n>= 5

    # --------------------------------------------------
    # Reset Farbe
    # --------------------------------------------------

    def restore(self, scatter):
        scatter.set_color("red")
        self.canvas.draw_idle()

    # --------------------------------------------------
    # Controls
    # --------------------------------------------------

    def pause_animation(self):
        self.is_paused = True

    def reset_animation(self):
        self.is_running = False
        self.is_paused = False
        self.label_t.config(text="t = 0.000")
        self.label_gamma.config(text="γ(t) = (0.000, 0.000)")
        self.prepare_plot()


# --------------------------------------------------
# Main
# --------------------------------------------------

root = tk.Tk()
app = PaduaAnimation(root)
root.mainloop()