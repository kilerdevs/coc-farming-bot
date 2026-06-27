import adbutils
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button

# ===== konfiguracja =====
prog_klikniecia = 5  # px

# ===== zmienne globalne =====
obraz = None
os = None
figura = None
rect_start = None
current_rect = None
rectangles = []
punkty = []
licznik_elementow = [0]
vertical_line = None
horizontal_line = None


def capture_screenshot(event):
    global obraz, vertical_line, horizontal_line

    try:
        print("Pobieram screenshot z urządzenia...")
        device = adbutils.adb.device()
        obraz = device.screenshot()

        print(f"Screenshot pobrany! Rozmiar: {obraz.size}")

        os.clear()
        os.imshow(obraz)
        os.set_title("Klik = punkt | Przeciągnij = prostokąt")
        os.axis("off")

        vertical_line = os.axvline(x=0, color="cyan", linewidth=0.5, linestyle="--", alpha=0.7)
        horizontal_line = os.axhline(y=0, color="cyan", linewidth=0.5, linestyle="--", alpha=0.7)
        vertical_line.set_visible(False)
        horizontal_line.set_visible(False)

        figura.canvas.draw()

    except Exception as e:
        print(f"Błąd ADB: {e}")


def przy_wcisnieciu(event):
    global rect_start, current_rect

    if event.inaxes != os:
        return

    if obraz is None or event.xdata is None or event.ydata is None:
        return

    rect_start = (int(event.xdata), int(event.ydata))

    if current_rect is not None:
        current_rect.remove()
        current_rect = None


def przy_ruchu(event):
    global current_rect

    if event.inaxes != os or obraz is None:
        return

    if event.xdata is None or event.ydata is None:
        return

    vertical_line.set_xdata([event.xdata, event.xdata])
    horizontal_line.set_ydata([event.ydata, event.ydata])
    vertical_line.set_visible(True)
    horizontal_line.set_visible(True)

    if rect_start is not None:
        if current_rect is not None:
            current_rect.remove()

        x1, y1 = rect_start
        x2, y2 = int(event.xdata), int(event.ydata)

        current_rect = Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            edgecolor="red",
            linewidth=1,
        )
        os.add_patch(current_rect)

    figura.canvas.draw()


def przy_puszczeniu(event):
    global rect_start, current_rect

    if event.inaxes != os:
        rect_start = None
        return

    if obraz is None or rect_start is None:
        rect_start = None
        return

    if event.xdata is None or event.ydata is None:
        rect_start = None
        return

    x1, y1 = rect_start
    x2, y2 = int(event.xdata), int(event.ydata)

    dx = abs(x2 - x1)
    dy = abs(y2 - y1)

    if current_rect is not None:
        current_rect.remove()
        current_rect = None

    licznik_elementow[0] += 1

    # ===== KLIK =====
    if dx < prog_klikniecia and dy < prog_klikniecia:
        os.plot(x1, y1, "ro")
        os.text(
            x1 + 5,
            y1 - 5,
            str(licznik_elementow[0]),
            color="yellow",
            fontsize=12,
            weight="bold",
        )

        punkty.append((x1, y1))
        print(f"Klik {licznik_elementow[0]}: ({x1}, {y1})")

    # ===== PROSTOKĄT =====
    else:
        y_min, y_max = min(y1, y2), max(y1, y2)
        x_min, x_max = min(x1, x2), max(x1, x2)

        rectangles.append((y_min, y_max, x_min, x_max))

        final_rect = Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            fill=False,
            edgecolor="yellow",
            linewidth=2,
        )
        os.add_patch(final_rect)

        os.text(
            x_min + 5,
            y_min + 15,
            str(licznik_elementow[0]),
            color="yellow",
            fontsize=12,
            weight="bold",
            bbox=dict(boxstyle="round", facecolor="red", alpha=0.7),
        )

        print(f"Prostokąt {licznik_elementow[0]}: [{y_min}:{y_max}, {x_min}:{x_max}]")

    figura.canvas.draw()
    rect_start = None


def przy_opuszczeniu_okna(event):
    if vertical_line:
        vertical_line.set_visible(False)
    if horizontal_line:
        horizontal_line.set_visible(False)
    figura.canvas.draw()


# ===== UI =====
figura, os = plt.subplots()
figura.subplots_adjust(bottom=0.18)
os.set_title("Kliknij 'Capture Screenshot'")
os.axis("off")

ax_button = plt.axes([0.35, 0.05, 0.3, 0.08])
btn_capture = Button(ax_button, "Capture Screenshot")
btn_capture.on_clicked(capture_screenshot)

figura.canvas.mpl_connect("button_press_event", przy_wcisnieciu)
figura.canvas.mpl_connect("motion_notify_event", przy_ruchu)
figura.canvas.mpl_connect("button_release_event", przy_puszczeniu)
figura.canvas.mpl_connect("axes_leave_event", przy_opuszczeniu_okna)

plt.show()

# ===== eksport =====
if punkty:
    print("\nPUNKTY:")
    print(punkty)

if rectangles:
    print("\nPROSTOKĄTY:")
    for i, (y1, y2, x1, x2) in enumerate(rectangles, 1):
        print(f"{i}: [{y1}:{y2}, {x1}:{x2}]")
