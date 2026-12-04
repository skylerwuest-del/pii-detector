"""Charts drawn on a Tkinter Canvas (standard library only, no plotting dependency).

Colors follow a validated palette: two-series charts use blue then orange (checked for
color-vision deficiency and contrast in both modes), single-series charts use one blue,
and risk states use the reserved status colors, always together with a text label.
Every chart shows its values on hover; grids and axes stay quiet.
"""
import math
import tkinter as tk
from tkinter import font

THEMES = {
    "light": dict(surface="#ffffff", panel="#f5f6f8", text="#191919", muted="#666666", grid="#ececec",
                  axis="#c4c4c4", reference="#8a8a8a", tooltip="#191919", tooltip_text="#ffffff",
                  series=["#257de0", "#f47230"],
                  ramp=["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
                  good="#0aac23", warning="#fbb315", serious="#f18a59", critical="#dc3c3d"),
    "dark": dict(surface="#191919", panel="#202124", text="#efefef", muted="#9c9c9c", grid="#2b2b2b",
                 axis="#4a4a4a", reference="#8a8a8a", tooltip="#efefef", tooltip_text="#191919",
                 series=["#338ced", "#e76624"],
                 ramp=["#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#338ced", "#6aabf1"],
                 good="#0aac23", warning="#fbb315", serious="#f18a59", critical="#dc3c3d"),
}
FONT = ("Segoe UI", 9)
FONT_SMALL = ("Segoe UI", 8)
FONT_TITLE = ("Segoe UI", 10, "bold")


def nice_ticks(low, high, count=5):
    """Round tick values covering [low, high] (1, 2, 2.5, 5 x 10^n steps)."""
    if high <= low:
        high = low + 1
    raw = (high - low) / max(1, count)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = min((m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw), default=raw)
    start = math.floor(low / step) * step
    ticks, value = [], start
    while value <= high + step * 0.001:
        ticks.append(round(value, 10))
        value += step
    return ticks


def fmt(value):
    if isinstance(value, int) or float(value).is_integer() and abs(value) >= 10:
        return f"{int(value):,}"
    return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"


class Chart(tk.Canvas):
    """Base: title, theme, redraw on resize, hover tooltips from registered hit boxes."""
    def __init__(self, master, title="", subtitle="", height=220, theme="light", **kw):
        super().__init__(master, height=height, highlightthickness=0, **kw)
        self.title, self.subtitle, self.theme_name = title, subtitle, theme
        self.hits = []  # (x0, y0, x1, y1, text)
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<Motion>", self.on_motion)
        self.bind("<Leave>", lambda e: self.delete("hover"))
        self.empty_text = "No data yet"

    @property
    def colors(self):
        return THEMES[self.theme_name]

    def set_theme(self, name):
        self.theme_name = name
        self.redraw()

    def has_data(self):
        return False

    def redraw(self):
        self.delete("all")
        self.hits = []
        c = self.colors
        self.configure(background=c["surface"])
        width, height = max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        title = self.create_text(12, 8, text=self.title, anchor="nw", fill=c["text"], font=FONT_TITLE,
                                 width=width - 24)
        self.header_bottom = self.bbox(title)[3] + 3
        if self.subtitle:
            subtitle = self.create_text(12, self.header_bottom, text=self.subtitle, anchor="nw",
                                        fill=c["muted"], font=FONT_SMALL, width=width - 24)
            self.header_bottom = self.bbox(subtitle)[3] + 3
        if not self.has_data():
            self.create_text(width / 2, height / 2 + 10, text=self.empty_text, fill=c["muted"], font=FONT)
            return
        if width >= 160 and height >= self.header_bottom + 75:
            self.draw(width, height)

    def draw(self, width, height):
        raise NotImplementedError

    def add_hit(self, x0, y0, x1, y1, text):
        self.hits.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), text))

    def on_motion(self, event):
        self.delete("hover")
        for x0, y0, x1, y1, text in self.hits:
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                self.show_tooltip(event.x, event.y, text)
                return

    def show_tooltip(self, x, y, text):
        c = self.colors
        item = self.create_text(x + 12, y - 10, text=text, anchor="sw", fill=c["tooltip_text"], font=FONT, tags="hover")
        x0, y0, x1, y1 = self.bbox(item)
        shift = max(0, x1 + 6 - self.winfo_width())  # Keep the tooltip inside the chart.
        lift = min(0, y0 - 4)
        self.move(item, -shift, -lift)
        x0, y0, x1, y1 = self.bbox(item)
        box = self.create_rectangle(x0 - 6, y0 - 4, x1 + 6, y1 + 4, fill=c["tooltip"], outline="", tags="hover")
        self.tag_raise(item, box)

    def plot_area(self, width, height, left=52, top=46, right=16, bottom=34):
        line_height = font.Font(root=self, font=FONT_SMALL).metrics("linespace")
        return left, max(top, self.header_bottom + 6), width - right, height - max(bottom, 2 * line_height + 12)

    def y_axis(self, x0, y0, x1, y1, low, high, label_format=fmt):
        c = self.colors
        ticks = [t for t in nice_ticks(low, high) if low - 1e-9 <= t <= high + 1e-9]
        for t in ticks:
            y = y1 - (t - low) / (high - low or 1) * (y1 - y0)
            self.create_line(x0, y, x1, y, fill=c["grid"])
            self.create_text(x0 - 6, y, text=label_format(t), anchor="e", fill=c["muted"], font=FONT_SMALL)
        self.create_line(x0, y1, x1, y1, fill=c["axis"])


class LineChart(Chart):
    """Lines over a shared x (e.g. epochs). series: [(name, values)]; colors by slot order."""
    def __init__(self, master, x_label="", y_range=None, **kw):
        super().__init__(master, **kw)
        self.series, self.x_label, self.y_range, self.marker_x = [], x_label, y_range, None
        self.bind("<Motion>", self.on_crosshair)

    def set_data(self, series, marker_x=None):
        self.series = [(name, list(values)) for name, values in series if values]
        self.marker_x = marker_x
        self.redraw()

    def has_data(self):
        return any(self.series)

    def draw(self, width, height):
        c = self.colors
        legend = len(self.series) > 1
        legend_height = font.Font(root=self, font=FONT_SMALL).metrics("linespace")
        x0, y0, x1, y1 = self.plot_area(width, height,
                                       top=self.header_bottom + legend_height + 10 if legend else 46)
        values = [v for _, line in self.series for v in line]
        low, high = (min(self.y_range[0], min(values)), max(self.y_range[1], max(values))) if self.y_range else (min(values), max(values))
        if high - low < 1e-9:
            low, high = low - 0.5, high + 0.5
        ticks = nice_ticks(low, high)
        low, high = (ticks[0], ticks[-1]) if not self.y_range else (low, high)
        self.low, self.high, self.box = low, high, (x0, y0, x1, y1)
        self.y_axis(x0, y0, x1, y1, low, high)
        n = max(len(line) for _, line in self.series)
        self.n = n
        step = max(1, round(n / 8))
        for i in range(0, n, step):
            x = self.x_of(i)
            self.create_text(x, y1 + 6, text=str(i + 1), anchor="n", fill=c["muted"], font=FONT_SMALL)
        self.create_text((x0 + x1) / 2, height - 4, text=self.x_label, anchor="s", fill=c["muted"], font=FONT_SMALL)
        if self.marker_x is not None and 0 <= self.marker_x < n:  # e.g. the selected (best) epoch.
            x = self.x_of(self.marker_x)
            self.create_line(x, y0, x, y1, fill=c["reference"], dash=(3, 3))
        for index, (name, line) in enumerate(self.series):
            color = c["series"][index % len(c["series"])]
            points = [(self.x_of(i), self.y_of(v)) for i, v in enumerate(line)]
            if len(points) > 1:
                self.create_line(*[p for xy in points for p in xy], fill=color, width=2, smooth=False)
            px, py = points[-1]
            self.create_oval(px - 4, py - 4, px + 4, py + 4, fill=color, outline=c["surface"], width=2)
        if legend:
            lx = x0
            ly = self.header_bottom + legend_height / 2
            for index, (name, _) in enumerate(self.series):
                color = c["series"][index % len(c["series"])]
                self.create_line(lx, ly, lx + 16, ly, fill=color, width=2)
                item = self.create_text(lx + 20, ly, text=name, anchor="w", fill=c["text"], font=FONT_SMALL)
                lx = self.bbox(item)[2] + 14

    def x_of(self, i):
        x0, _, x1, _ = self.box
        return x0 + (x1 - x0) * (i / max(1, self.n - 1))

    def y_of(self, v):
        _, y0, _, y1 = self.box
        return y1 - (v - self.low) / (self.high - self.low or 1) * (y1 - y0)

    def on_crosshair(self, event):
        self.delete("hover")
        if not self.has_data() or not hasattr(self, "box") or self.winfo_width() < 160:
            return
        x0, y0, x1, y1 = self.box
        if not (x0 - 8 <= event.x <= x1 + 8 and y0 <= event.y <= y1):
            return
        i = min(self.n - 1, max(0, round((event.x - x0) / max(1, x1 - x0) * (self.n - 1))))
        x = self.x_of(i)
        c = self.colors
        self.create_line(x, y0, x, y1, fill=c["axis"], tags="hover")
        lines = [f"{self.x_label or 'x'} {i + 1}"]
        for index, (name, line) in enumerate(self.series):
            if i < len(line):
                y = self.y_of(line[i])
                color = c["series"][index % len(c["series"])]
                self.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline=c["surface"], width=2, tags="hover")
                lines.append(f"{name}: {line[i]:.4f}")
        self.show_tooltip(event.x, event.y, "\n".join(lines))


class BarChart(Chart):
    """Horizontal bars for one measure across labeled categories (single series, one hue)."""
    def __init__(self, master, value_format=fmt, max_bars=10, **kw):
        super().__init__(master, **kw)
        self.items, self.value_format, self.max_bars = [], value_format, max_bars
        self.colors_override = None

    def set_data(self, items, details=None, colors=None):
        """items: [(label, value)]; details: optional hover text per item; colors: optional per-bar color keys."""
        self.items = list(items)[: self.max_bars]
        self.details = list(details or [])[: self.max_bars]
        self.colors_override = list(colors)[: self.max_bars] if colors else None
        self.redraw()

    def has_data(self):
        return bool(self.items)

    def draw(self, width, height):
        c = self.colors
        label_font = font.Font(root=self, font=FONT_SMALL)
        label_width = min(width * 0.48, 220, max(60, max(label_font.measure(str(label)) for label, _ in self.items) + 10))
        x0, y0, x1, y1 = 12 + label_width, self.header_bottom + 6, width - 60, height - 10
        top = max(v for _, v in self.items) or 1
        slot = (y1 - y0) / len(self.items)
        bar = max(6, min(22, slot - 6))
        for index, (label, value) in enumerate(self.items):
            y = y0 + slot * index + (slot - bar) / 2
            length = (x1 - x0) * (value / top)
            color = c[self.colors_override[index]] if self.colors_override else c["series"][0]
            self.create_rectangle(x0, y, x0 + max(2, length), y + bar, fill=color, outline="")
            shown = str(label)
            if label_font.measure(shown) > label_width:
                while shown and label_font.measure("…" + shown) > label_width:
                    shown = shown[1:]
                shown = "…" + shown
            self.create_text(x0 - 8, y + bar / 2, text=shown, anchor="e", fill=c["text"], font=FONT_SMALL)
            self.create_text(x0 + max(2, length) + 6, y + bar / 2, text=self.value_format(value), anchor="w",
                             fill=c["muted"], font=FONT_SMALL)
            detail = self.details[index] if index < len(self.details) else f"{label}: {self.value_format(value)}"
            self.add_hit(12, y - 2, x1 + 50, y + bar + 2, detail)
        self.create_line(x0, y0 - 4, x0, y1, fill=c["axis"])


class ColumnChart(Chart):
    """Vertical bars over ordered categories, e.g. a score histogram. Optional vertical marker."""
    def __init__(self, master, x_labels=None, x_label="", **kw):
        super().__init__(master, **kw)
        self.values, self.x_labels, self.x_label, self.marker, self.details = [], x_labels or [], x_label, None, []

    def set_data(self, values, x_labels=None, details=None, marker=None, marker_label=""):
        """marker: position in [0, len(values)] to draw a dashed line (e.g. the threshold)."""
        self.values = list(values)
        if x_labels is not None:
            self.x_labels = list(x_labels)
        self.details, self.marker, self.marker_label = list(details or []), marker, marker_label
        self.redraw()

    def has_data(self):
        return any(self.values)

    def draw(self, width, height):
        c = self.colors
        x0, y0, x1, y1 = self.plot_area(width, height)
        maximum = max(self.values)
        ticks = nice_ticks(0, maximum)
        top = ticks[-1]
        if top < maximum:
            top += ticks[1] - ticks[0]
        self.y_axis(x0, y0, x1, y1, 0, top)
        n = len(self.values)
        slot = (x1 - x0) / n
        gap = 2 if slot > 6 else 0  # 2px surface gap between adjacent fills.
        for index, value in enumerate(self.values):
            bx0, bx1 = x0 + slot * index + gap / 2, x0 + slot * (index + 1) - gap / 2
            by = y1 - (y1 - y0) * value / top
            if value:
                self.create_rectangle(bx0, by, bx1, y1, fill=c["series"][0], outline="")
            label = self.x_labels[index] if index < len(self.x_labels) else str(index)
            detail = self.details[index] if index < len(self.details) else f"{label}: {fmt(value)}"
            self.add_hit(bx0, y0, bx1, y1, detail)
        step = max(1, round(n / 5))
        for index in range(0, n + 1, step):
            if index < len(self.x_labels) or index == n:
                text = self.x_labels[index] if index < len(self.x_labels) else ""
                self.create_text(x0 + slot * index, y1 + 6, text=text, anchor="n", fill=c["muted"], font=FONT_SMALL)
        self.create_text((x0 + x1) / 2, height - 4, text=self.x_label, anchor="s", fill=c["muted"], font=FONT_SMALL)
        if self.marker is not None:
            x = x0 + slot * self.marker
            self.create_line(x, y0, x, y1, fill=c["text"], dash=(4, 3), width=1)
            self.create_text(x + 4, y0 + 2, text=self.marker_label, anchor="nw", fill=c["text"], font=FONT_SMALL)


class ReliabilityChart(Chart):
    """Calibration: mean score (x) vs actual PII rate (y) per bin, with the perfect-calibration diagonal."""
    def set_data(self, bins):
        self.bins = list(bins or [])
        self.redraw()

    def has_data(self):
        return bool(getattr(self, "bins", None))

    def draw(self, width, height):
        c = self.colors
        x0, y0, right, bottom = self.plot_area(width, height, right=64, bottom=54)
        size = min(right - x0, bottom - y0)
        x1, y1 = x0 + size, y0 + size
        self.y_axis(x0, y0, x1, y1, 0, 1)
        for t in (0, 0.5, 1):
            self.create_text(x0 + size * t, y1 + 6, text=f"{t:g}", anchor="n", fill=c["muted"], font=FONT_SMALL)
        self.create_text((x0 + x1) / 2, y1 + 20, text="mean score in bin", anchor="n", fill=c["muted"], font=FONT_SMALL)
        self.create_line(x0, y1, x1, y0, fill=c["reference"], dash=(4, 3))
        self.create_text(x1 + 4, y0, text="perfect", anchor="w", fill=c["muted"], font=FONT_SMALL)
        biggest = max(b["count"] for b in self.bins) or 1
        points = [(x0 + size * b["mean_score"], y1 - size * b["positive_rate"]) for b in self.bins]
        if len(points) > 1:  # Connecting line first, so the dots sit on top of it.
            self.create_line(*[p for xy in points for p in xy], fill=c["series"][0], width=2)
        for b, (x, y) in zip(self.bins, points):
            r = 4 + 5 * math.sqrt(b["count"] / biggest)  # Marker area grows with the number of paths.
            self.create_oval(x - r, y - r, x + r, y + r, fill=c["series"][0], outline=c["surface"], width=2)
            self.add_hit(x - r - 3, y - r - 3, x + r + 3, y + r + 3,
                         f"scores {b['bin']}\n{b['count']} paths, mean score {b['mean_score']:.2f}\nactually PII: {b['positive_rate']:.0%}")


class ConfusionChart(Chart):
    """2x2 test outcomes; cell shade = count (one-hue sequential ramp), always labeled."""
    def set_data(self, confusion):
        self.confusion = confusion
        self.redraw()

    def has_data(self):
        return bool(getattr(self, "confusion", None))

    def draw(self, width, height):
        c = self.colors
        k = self.confusion
        cells = [("Caught PII", k["tp"], 0, 0), ("False alarm", k["fp"], 1, 0),
                 ("Missed PII", k["fn"], 0, 1), ("Correct skip", k["tn"], 1, 1)]
        top = max(v for _, v, _, _ in cells) or 1
        x0 = font.Font(root=self, font=FONT_SMALL).measure("Not flagged") + 22
        y0 = self.header_bottom + font.Font(root=self, font=FONT_SMALL).metrics("linespace") + 10
        cw, ch = min(150, (width - x0 - 20) / 2), min(60, (height - y0 - 14) / 2)
        self.create_text(x0 + cw / 2, y0 - 6, text="Actual PII", anchor="s", fill=c["muted"], font=FONT_SMALL)
        self.create_text(x0 + cw * 1.5, y0 - 6, text="Actual benign", anchor="s", fill=c["muted"], font=FONT_SMALL)
        self.create_text(x0 - 8, y0 + ch / 2, text="Flagged", anchor="e", fill=c["muted"], font=FONT_SMALL)
        self.create_text(x0 - 8, y0 + ch * 1.5, text="Not flagged", anchor="e", fill=c["muted"], font=FONT_SMALL)
        ramp = c["ramp"]
        for label, value, col, row in cells:
            step = min(len(ramp) - 1, int(value / top * (len(ramp) - 1)))
            fill = ramp[step]
            light_cell = step < 3 if self.theme_name == "light" else step > 4
            ink = "#191919" if light_cell else "#ffffff"
            cx0, cy0 = x0 + col * cw + 1, y0 + row * ch + 1
            self.create_rectangle(cx0, cy0, cx0 + cw - 2, cy0 + ch - 2, fill=fill, outline="")
            self.create_text(cx0 + cw / 2, cy0 + ch / 2 - 8, text=f"{value:,}", fill=ink, font=FONT_TITLE)
            self.create_text(cx0 + cw / 2, cy0 + ch / 2 + 10, text=label, fill=ink, font=FONT_SMALL)
            self.add_hit(cx0, cy0, cx0 + cw, cy0 + ch, f"{label}: {value:,} test paths")


class RankingChart(Chart):
    """Plot score-derived points using their actual x coordinates."""
    def __init__(self, master, x_label, y_label, integer_x=False, **kw):
        super().__init__(master, **kw)
        self.x_label, self.y_label, self.integer_x = x_label, y_label, integer_x
        self.points, self.reference = [], None
        self.bind("<Motion>", self.on_point)

    def set_data(self, points, reference=None):
        self.points, self.reference = points or [], reference
        self.pixels = []
        self.redraw()

    def has_data(self):
        return bool(self.points)

    def draw(self, width, height):
        c = self.colors
        x0, y0, x1, y1 = self.plot_area(width, height)
        maximum = self.points[-1][0]
        ticks = ([t for t in nice_ticks(0, maximum) if t <= maximum and int(t) == t]
                 if self.integer_x else [0, 0.25, 0.5, 0.75, 1])
        self.y_axis(x0, y0, x1, y1, 0, 1, label_format=lambda t: f"{t:.0%}")
        for tick in ticks:
            x = x0 + (x1 - x0) * tick / maximum
            self.create_text(x, y1 + 5, text=fmt(tick), anchor="n", font=FONT_SMALL, fill=c["muted"])
        self.create_text((x0 + x1) / 2, height - 4, text=self.x_label, anchor="s",
                         font=FONT_SMALL, fill=c["muted"])
        if self.reference is not None:
            y = y1 - (y1 - y0) * self.reference
            self.create_line(x0, y, x1, y, dash=(4, 3), fill=c["reference"])
        self.pixels = [(x0 + (x1 - x0) * x / maximum, y1 - (y1 - y0) * y) for x, y in self.points]
        self.create_line(*[coordinate for point in self.pixels for coordinate in point],
                         width=2, fill=c["series"][0])

    def on_point(self, event):
        self.delete("hover")
        if not self.has_data() or not self.pixels:
            return
        index, (px, py) = min(enumerate(self.pixels),
                             key=lambda item: (event.x - item[1][0]) ** 2 + (event.y - item[1][1]) ** 2)
        if (px - event.x) ** 2 + (py - event.y) ** 2 <= 144:
            x, y = self.points[index]
            label = fmt(x) if self.integer_x else f"{x:.1%}"
            self.show_tooltip(event.x, event.y, f"{self.x_label} {label}\n{self.y_label} {y:.1%}")
