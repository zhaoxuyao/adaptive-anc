"""自适应降噪台：Tkinter 桌面界面。

运行：
    python anc_app.py
"""

from __future__ import annotations

import math
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from typing import Callable

import numpy as np

from anc_engine import (
    AncAudioEngine,
    AudioDevice,
    EngineConfig,
    MAX_GAIN,
    MODE_ADAPTIVE_FB,
    MODE_ADAPTIVE_FF,
    MODE_FIXED,
    enumerate_audio_devices,
    friendly_audio_error,
)
from adaptive_anc import (
    DEFAULT_LENGTH as DEFAULT_ADAPTIVE_LENGTH,
    DEFAULT_STEP as DEFAULT_ADAPTIVE_STEP,
    MAX_STEP as ADAPTIVE_MAX_STEP,
    MIN_STEP as ADAPTIVE_MIN_STEP,
)

# ---- 配色 -------------------------------------------------------------
BG = "#0a1220"
CARD = "#101c2e"
CARD_BORDER = "#1e3048"
FIELD = "#0a1525"
PLOT_BG = "#07111e"
TEXT = "#e8f0fb"
SUBTEXT = "#9fb2ca"
MUTED = "#637b99"
ACCENT = "#22d3ee"
ANTI = "#fb923c"
GREEN = "#34d399"
GREEN_HOVER = "#5eead4"
RED = "#f87171"
RED_HOVER = "#fca5a5"
YELLOW = "#fbbf24"

# ---- 默认值 -----------------------------------------------------------
DEFAULT_GAIN_PCT = 70.0
DEFAULT_HP = 30.0
DEFAULT_LP = 8000.0
DEFAULT_BALANCE_PCT = 0.0
DEFAULT_MODE = MODE_ADAPTIVE_FB
DEFAULT_ADAPTIVE_SPEED_PCT = 35.0
DEFAULT_ADAPTIVE_LENGTH_LABEL = "128 点"
ADAPTIVE_LENGTH_VALUES = ["64 点", "128 点", "256 点"]
MODE_LABELS = {
    MODE_ADAPTIVE_FB: "自适应 ANC · 单麦反馈",
    MODE_ADAPTIVE_FF: "自适应 ANC · 双麦前馈",
    MODE_FIXED: "固定反相（手动）",
}
LABEL_TO_MODE = {label: mode for mode, label in MODE_LABELS.items()}


def adaptive_step_from_speed(speed_pct: float) -> float:
    """把界面速度百分比映射为 FxLMS 归一化步长（低端更保守）。"""

    speed = min(max(float(speed_pct), 5.0), 100.0) / 100.0
    return ADAPTIVE_MIN_STEP + (ADAPTIVE_MAX_STEP - ADAPTIVE_MIN_STEP) * speed * speed


class AccentSlider(tk.Canvas):
    """自绘的扁平滑杆：深色轨道、强调色进度和白色旋钮。"""

    def __init__(
        self,
        parent: tk.Misc,
        variable: tk.DoubleVar,
        from_: float,
        to: float,
        resolution: float,
        command: Callable[[float], None] | None = None,
        accent: str = ACCENT,
    ) -> None:
        super().__init__(
            parent,
            height=24,
            width=200,
            bg=CARD,
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            takefocus=1,
        )
        self.variable = variable
        self.from_ = float(from_)
        self.to = float(to)
        self.resolution = float(resolution)
        self.command = command
        self.accent = accent
        self._dragging = False
        self._hover = False
        self._trace_id = variable.trace_add("write", self._on_variable_changed)
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Left>", lambda _e: self._nudge(-1))
        self.bind("<Right>", lambda _e: self._nudge(1))
        self.bind("<Down>", lambda _e: self._nudge(-1))
        self.bind("<Up>", lambda _e: self._nudge(1))
        self.bind("<Home>", lambda _e: self._set_value(self.from_))
        self.bind("<End>", lambda _e: self._set_value(self.to))

    # ---- 数值 ---------------------------------------------------------
    def _quantize(self, value: float) -> float:
        value = min(max(float(value), self.from_), self.to)
        steps = round((value - self.from_) / self.resolution)
        return float(min(max(self.from_ + steps * self.resolution, self.from_), self.to))

    def _set_value(self, value: float) -> str:
        new_value = self._quantize(value)
        old_value = float(self.variable.get())
        if abs(new_value - old_value) > 1e-9:
            self.variable.set(new_value)
            if self.command is not None:
                self.command(new_value)
        return "break"

    def _on_variable_changed(self, *_args: object) -> None:
        self._draw()

    def _set_from_x(self, x: float) -> None:
        width = max(self.winfo_width(), 2)
        pad = 9.0
        fraction = min(max((x - pad) / max(width - 2 * pad, 1.0), 0.0), 1.0)
        self._set_value(self.from_ + fraction * (self.to - self.from_))

    def _on_press(self, event: tk.Event) -> None:
        self.focus_set()
        self._dragging = True
        self._set_from_x(event.x)
        self._draw()

    def _on_drag(self, event: tk.Event) -> None:
        if self._dragging:
            self._set_from_x(event.x)
            self._draw()

    def _on_release(self, _event: tk.Event) -> None:
        self._dragging = False
        self._draw()

    def _nudge(self, direction: int) -> str:
        self._set_value(float(self.variable.get()) + direction * self.resolution)
        return "break"

    def _on_wheel(self, event: tk.Event) -> str:
        step = max(self.resolution, (self.to - self.from_) / 100.0)
        self._set_value(float(self.variable.get()) + (step if event.delta > 0 else -step))
        return "break"

    def _on_enter(self, _event: tk.Event) -> None:
        self._hover = True
        self._draw()

    def _on_leave(self, _event: tk.Event) -> None:
        self._hover = False
        self._draw()

    # ---- 绘制 ---------------------------------------------------------
    def _draw(self) -> None:
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 1 or height <= 1:
            return
        pad = 9.0
        y = height / 2.0
        span = self.to - self.from_
        current = float(self.variable.get())
        fraction = min(max((current - self.from_) / span, 0.0), 1.0)
        knob_x = pad + fraction * (width - 2 * pad)
        self.create_line(pad, y, width - pad, y, fill="#22344d", width=4, capstyle="round")
        if knob_x > pad + 0.5:
            self.create_line(pad, y, knob_x, y, fill=self.accent, width=4, capstyle="round")
        knob_fill = self.accent if (self._dragging or self._hover) else "#f5fbff"
        self.create_oval(
            knob_x - 6.5,
            y - 6.5,
            knob_x + 6.5,
            y + 6.5,
            fill=knob_fill,
            outline=self.accent,
            width=2,
        )


class AncApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("自适应降噪台")
        self.configure(bg=BG)
        self.geometry("1180x780")
        self.minsize(1080, 700)

        self.FONT = self._choose_font()
        self._engine: AncAudioEngine | None = None
        self._engine_started_at = 0.0
        self._apis: list[dict] = []
        self._devices: list[AudioDevice] = []
        self._inputs_for_api: list[AudioDevice] = []
        self._outputs_for_api: list[AudioDevice] = []
        self._filter_job: str | None = None
        self._tick_job: str | None = None
        self._spec_smooth: np.ndarray | None = None
        self._in_db = -100.0
        self._out_db = -100.0
        self._clip_hold_until = 0.0
        self._limit_hold_until = 0.0
        self._reported_status_events = 0
        self._quiet_since: float | None = None
        self._quiet_hint_shown = False
        self._buffer_warning_active = False
        self._buffer_warning_until = 0.0

        self._setup_style()
        self._create_variables()
        self._build_ui()
        self._refresh_devices(keep=False)
        self._reset_meters()
        self._show_idle_plots()
        self.update_idletasks()
        self._fit_window()
        self.after(80, self._redraw_idle_if_needed)
        self._ui_tick()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind_all("<Escape>", self._on_escape)

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def _choose_font(self) -> str:
        families = set(tkfont.families(self))
        for candidate in (
            "Microsoft YaHei UI",
            "Microsoft YaHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "Segoe UI",
            "Arial",
        ):
            if candidate in families:
                return candidate
        return "TkDefaultFont"

    def _fit_window(self) -> None:
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        req_w = self.winfo_reqwidth()
        req_h = self.winfo_reqheight()
        width = min(max(1160, req_w), max(900, screen_w - 60))
        height = min(max(740, req_h), max(640, screen_h - 90))
        x = max(10, (screen_w - width) // 2)
        y = max(10, (screen_h - height) // 2 - 20)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(1080, width), min(700, height))

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Anc.TCombobox",
            fieldbackground=FIELD,
            background="#16273d",
            foreground=TEXT,
            arrowcolor=ACCENT,
            bordercolor=CARD_BORDER,
            lightcolor=CARD_BORDER,
            darkcolor=CARD_BORDER,
            padding=(8, 5),
            relief="flat",
            font=(self.FONT, 10),
        )
        style.map(
            "Anc.TCombobox",
            fieldbackground=[("readonly", FIELD), ("disabled", "#0d1828")],
            foreground=[("readonly", TEXT), ("disabled", MUTED)],
            selectbackground=[("readonly", FIELD), ("disabled", "#0d1828")],
            selectforeground=[("readonly", TEXT), ("disabled", MUTED)],
            arrowcolor=[("disabled", "#3e526c"), ("readonly", ACCENT)],
            bordercolor=[("focus", "#2a4869"), ("disabled", "#16263a")],
        )
        list_font = f"{{{self.FONT}}} 10"
        self.option_add("*TCombobox*Listbox.font", list_font)
        self.option_add("*TCombobox*Listbox.background", "#0d1a2c")
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", "#1c3858")
        self.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    def _create_variables(self) -> None:
        self.var_api = tk.StringVar()
        self.var_input = tk.StringVar()
        self.var_output = tk.StringVar()
        self.var_rate = tk.StringVar(value="48000 Hz")
        self.var_block = tk.StringVar(value="128 样本")
        self.var_gain = tk.DoubleVar(value=DEFAULT_GAIN_PCT)
        self.var_balance = tk.DoubleVar(value=DEFAULT_BALANCE_PCT)
        self.var_hp = tk.DoubleVar(value=DEFAULT_HP)
        self.var_lp = tk.DoubleVar(value=DEFAULT_LP)
        self.var_filters = tk.BooleanVar(value=True)
        self.var_mode = tk.StringVar(value=MODE_LABELS[DEFAULT_MODE])
        self.var_adaptive_speed = tk.DoubleVar(value=DEFAULT_ADAPTIVE_SPEED_PCT)
        self.var_adaptive_length = tk.StringVar(value=DEFAULT_ADAPTIVE_LENGTH_LABEL)

    # ------------------------------------------------------------------
    # 界面构建
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=24, pady=(16, 12))
        titles = tk.Frame(header, bg=BG)
        titles.pack(side="left")
        tk.Label(
            titles,
            text="自适应降噪台",
            bg=BG,
            fg=TEXT,
            font=(self.FONT, 22, "bold"),
        ).pack(anchor="w")
        tk.Label(
            titles,
            text="麦克风采集  ·  自适应 FxLMS  ·  实时主动降噪",
            bg=BG,
            fg=SUBTEXT,
            font=(self.FONT, 10),
        ).pack(anchor="w", pady=(2, 0))
        self.pill = tk.Label(
            header,
            text="● 待机",
            bg="#17263b",
            fg="#9fb3ce",
            font=(self.FONT, 10, "bold"),
            padx=14,
            pady=7,
        )
        self.pill.pack(side="right", anchor="center")

        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=24, pady=(0, 12))
        main.grid_columnconfigure(0, minsize=390, weight=0)
        main.grid_columnconfigure(1, weight=1)
        main.grid_rowconfigure(0, weight=1)

        left = tk.Frame(main, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        right = tk.Frame(main, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        self._build_device_card(left)
        self._build_dsp_card(left)
        self._build_action_area(left)
        self._build_wave_card(right)
        self._build_spectrum_card(right)
        self._build_meter_card(right)
        self._apply_mode_panel()

    def _new_card(self, parent: tk.Misc, title: str, bottom_gap: int = 12) -> tuple[tk.Frame, tk.Frame, tk.Frame]:
        outer = tk.Frame(
            parent,
            bg=CARD,
            highlightbackground=CARD_BORDER,
            highlightthickness=1,
        )
        outer.pack(fill="x", pady=(0, bottom_gap))
        body = tk.Frame(outer, bg=CARD)
        body.pack(fill="both", expand=True, padx=16, pady=13)
        head = tk.Frame(body, bg=CARD)
        head.pack(fill="x", pady=(0, 8))
        title_label = tk.Label(head, text=title, bg=CARD, fg=TEXT, font=(self.FONT, 12, "bold"))
        title_label.pack(side="left")
        setattr(head, "title_label", title_label)
        return outer, body, head

    def _small_button(self, parent: tk.Misc, text: str, command: Callable[[], None]) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg="#16273d",
            fg="#b9cce4",
            activebackground="#203754",
            activeforeground=TEXT,
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=(self.FONT, 9),
            cursor="hand2",
            padx=9,
            pady=3,
        )

    def _wire_hover(self, button: tk.Button, normal_bg: str, hover_bg: str) -> None:
        def enter(_event: tk.Event) -> None:
            if str(button.cget("state")) != "disabled":
                button.configure(bg=hover_bg)

        def leave(_event: tk.Event) -> None:
            if str(button.cget("state")) != "disabled":
                button.configure(bg=normal_bg)

        button.bind("<Enter>", enter)
        button.bind("<Leave>", leave)

    # ---- 设备卡片 -----------------------------------------------------
    def _build_device_card(self, parent: tk.Misc) -> None:
        _outer, body, head = self._new_card(parent, "音频通道")
        self.refresh_btn = self._small_button(head, "刷新设备", self._refresh_devices_clicked)
        self.refresh_btn.pack(side="right")
        form = tk.Frame(body, bg=CARD)
        form.pack(fill="x")
        form.grid_columnconfigure(0, minsize=62, weight=0)
        form.grid_columnconfigure(1, weight=1)

        self.api_combo = self._add_device_row(form, 0, "接口", self.var_api)
        self.input_combo = self._add_device_row(form, 1, "麦克风", self.var_input)
        self.output_combo = self._add_device_row(form, 2, "耳机", self.var_output)
        self.api_combo.bind("<<ComboboxSelected>>", self._on_api_changed)

        tk.Label(
            form,
            text="采样/块",
            bg=CARD,
            fg=SUBTEXT,
            font=(self.FONT, 10),
            anchor="w",
        ).grid(row=3, column=0, sticky="w", pady=5)
        rates = tk.Frame(form, bg=CARD)
        rates.grid(row=3, column=1, sticky="ew", pady=5, padx=(8, 0))
        self.rate_combo = ttk.Combobox(
            rates,
            textvariable=self.var_rate,
            values=["48000 Hz", "44100 Hz"],
            state="readonly",
            style="Anc.TCombobox",
            font=(self.FONT, 10),
            width=9,
        )
        self.rate_combo.pack(side="left")
        self.block_combo = ttk.Combobox(
            rates,
            textvariable=self.var_block,
            values=["64 样本", "128 样本", "256 样本", "512 样本"],
            state="readonly",
            style="Anc.TCombobox",
            font=(self.FONT, 10),
            width=10,
        )
        self.block_combo.pack(side="left", padx=(6, 0))

    def _add_device_row(self, form: tk.Frame, row: int, label: str, variable: tk.StringVar) -> ttk.Combobox:
        tk.Label(
            form,
            text=label,
            bg=CARD,
            fg=SUBTEXT,
            font=(self.FONT, 10),
            anchor="w",
        ).grid(row=row, column=0, sticky="w", pady=5)
        combo = ttk.Combobox(
            form,
            textvariable=variable,
            state="readonly",
            style="Anc.TCombobox",
            font=(self.FONT, 10),
            width=22,
        )
        combo.grid(row=row, column=1, sticky="ew", pady=5, padx=(8, 0))
        return combo

    # ---- 控制卡片 -----------------------------------------------------
    def _build_dsp_card(self, parent: tk.Misc) -> None:
        _outer, body, head = self._new_card(parent, "降噪控制")
        self.control_title_label = getattr(head, "title_label")
        self.control_note = tk.Label(
            head,
            text="",
            bg=CARD,
            fg=MUTED,
            font=(self.FONT, 9),
        )
        self.control_note.pack(side="right")

        mode_row = tk.Frame(body, bg=CARD)
        mode_row.pack(fill="x", pady=(0, 8))
        tk.Label(
            mode_row,
            text="降噪算法",
            bg=CARD,
            fg=SUBTEXT,
            font=(self.FONT, 10),
            anchor="w",
        ).pack(side="left")
        self.mode_combo = ttk.Combobox(
            mode_row,
            textvariable=self.var_mode,
            values=list(MODE_LABELS.values()),
            state="readonly",
            style="Anc.TCombobox",
            font=(self.FONT, 10),
            width=23,
        )
        self.mode_combo.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)

        self.panel_container = tk.Frame(body, bg=CARD)
        self.panel_container.pack(fill="x")
        self.panel_container.pack_propagate(False)
        self.fixed_panel = tk.Frame(self.panel_container, bg=CARD)
        self.adaptive_panel = tk.Frame(self.panel_container, bg=CARD)

        grid = tk.Frame(self.fixed_panel, bg=CARD)
        grid.pack(fill="x")
        grid.grid_columnconfigure(0, weight=1)

        _s, self.gain_value = self._add_control(
            grid,
            0,
            "反相增益",
            self.var_gain,
            0.0,
            MAX_GAIN * 100.0,
            1.0,
            self._format_percent,
            self._on_gain_changed,
        )
        _s, self.balance_value = self._add_control(
            grid,
            2,
            "左右平衡",
            self.var_balance,
            -100.0,
            100.0,
            1.0,
            self._format_balance,
            self._on_balance_changed,
        )
        _s, self.hp_value = self._add_control(
            grid,
            4,
            "高通截止（去直流/低频隆隆声）",
            self.var_hp,
            20.0,
            400.0,
            1.0,
            self._format_hz,
            self._on_filter_changed,
        )
        _s, self.lp_value = self._add_control(
            grid,
            6,
            "低通截止（削弱高频啸叫）",
            self.var_lp,
            1000.0,
            16000.0,
            100.0,
            self._format_khz,
            self._on_filter_changed,
        )

        tools = tk.Frame(grid, bg=CARD)
        tools.grid(row=8, column=0, sticky="ew", pady=(8, 0))
        self.filter_check = tk.Checkbutton(
            tools,
            text="滤波校正（去直流/高频啸叫）",
            variable=self.var_filters,
            command=self._on_filters_toggled,
            bg=CARD,
            fg=SUBTEXT,
            activebackground=CARD,
            activeforeground=TEXT,
            selectcolor=FIELD,
            highlightthickness=0,
            bd=0,
            font=(self.FONT, 9),
            cursor="hand2",
        )
        self.filter_check.pack(side="left")
        self.reset_btn = self._small_button(tools, "恢复默认", self._reset_dsp)
        self.reset_btn.pack(side="right")

        # ---- 自适应控制面板 ----
        self.adaptive_hint = tk.Label(
            self.adaptive_panel,
            text="",
            bg=CARD,
            fg=SUBTEXT,
            font=(self.FONT, 9),
            justify="left",
            anchor="w",
            wraplength=350,
        )
        self.adaptive_hint.pack(fill="x", pady=(0, 4))
        adaptive_grid = tk.Frame(self.adaptive_panel, bg=CARD)
        adaptive_grid.pack(fill="x")
        adaptive_grid.grid_columnconfigure(0, weight=1)
        _s, self.adaptive_speed_value = self._add_control(
            adaptive_grid,
            0,
            "自适应速度（FxLMS 步长）",
            self.var_adaptive_speed,
            5.0,
            100.0,
            1.0,
            self._format_percent,
            self._on_adaptive_speed_changed,
        )
        length_row = tk.Frame(adaptive_grid, bg=CARD)
        length_row.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        tk.Label(
            length_row,
            text="自适应滤波器长度",
            bg=CARD,
            fg=SUBTEXT,
            font=(self.FONT, 10),
            anchor="w",
        ).pack(side="left")
        self.length_combo = ttk.Combobox(
            length_row,
            textvariable=self.var_adaptive_length,
            values=ADAPTIVE_LENGTH_VALUES,
            state="readonly",
            style="Anc.TCombobox",
            font=(self.FONT, 10),
            width=8,
        )
        self.length_combo.pack(side="right")
        self.adaptive_metric = tk.Label(
            adaptive_grid,
            text="校准：— · 估计衰减：—",
            bg=CARD,
            fg=MUTED,
            font=(self.FONT, 9),
            justify="left",
            anchor="w",
            wraplength=350,
        )
        self.adaptive_metric.grid(row=3, column=0, sticky="ew", pady=(8, 0))

        # 先让 Tk 计算两个面板的请求高度，再固定容器高度，切换模式时窗口不跳动。
        self.panel_container.update_idletasks()
        self.fixed_panel.update_idletasks()
        self.adaptive_panel.update_idletasks()
        self.panel_container.configure(
            height=max(self.fixed_panel.winfo_reqheight(), self.adaptive_panel.winfo_reqheight())
        )

    def _add_control(
        self,
        parent: tk.Frame,
        row: int,
        title: str,
        variable: tk.DoubleVar,
        from_: float,
        to: float,
        resolution: float,
        formatter: Callable[[float], str],
        command: Callable[[float], None],
    ) -> tuple[AccentSlider, tk.Label]:
        head = tk.Frame(parent, bg=CARD)
        head.grid(row=row, column=0, sticky="ew", pady=(3, 0))
        tk.Label(
            head,
            text=title,
            bg=CARD,
            fg=SUBTEXT,
            font=(self.FONT, 10),
        ).pack(side="left")
        value_label = tk.Label(
            head,
            text=formatter(variable.get()),
            bg=CARD,
            fg=TEXT,
            font=(self.FONT, 10, "bold"),
        )
        value_label.pack(side="right")
        slider = AccentSlider(parent, variable, from_, to, resolution, command=command)
        slider.grid(row=row + 1, column=0, sticky="ew", pady=(0, 2))
        return slider, value_label

    # ---- 降噪模式 -----------------------------------------------------
    def _current_mode(self) -> str:
        return LABEL_TO_MODE.get(self.var_mode.get(), DEFAULT_MODE)

    def _selected_adaptive_length(self) -> int:
        return self._parse_int_prefix(self.var_adaptive_length.get(), DEFAULT_ADAPTIVE_LENGTH)

    def _idle_status_text(self) -> str:
        if self._current_mode() == MODE_FIXED:
            return "尚未启动。选择麦克风与耳机后点击“开始降噪”。"
        return "尚未启动。自适应模式启动后先自动校准约 3 秒；请选择输入设备与耳机后点击“开始降噪”。"

    def _set_adaptive_metric(self, text: str, color: str) -> None:
        if str(self.adaptive_metric.cget("text")) != text:
            self.adaptive_metric.configure(text=text)
        if str(self.adaptive_metric.cget("fg")) != color:
            self.adaptive_metric.configure(fg=color)

    def _reset_adaptive_metric(self) -> None:
        self._set_adaptive_metric("校准：— · 估计衰减：—", MUTED)

    def _update_adaptive_metric(self, stats: dict) -> None:
        engine = self._engine
        if engine is None or not engine.is_adaptive:
            return
        state = str(stats.get("adaptive_state", "idle"))
        if state == "calibrating":
            pct = float(stats.get("calibration_progress", 0.0)) * 100.0
            self._set_adaptive_metric(f"正在校准次级路径 · {pct:.0f}% · 请保持安静", ACCENT)
        elif state == "adapting":
            delay_ms = float(stats.get("calibration_delay_ms", 0.0))
            att_db = float(stats.get("attenuation_db", 0.0))
            self._set_adaptive_metric(
                f"校准完成 · 延迟 {delay_ms:.1f} ms · 估计衰减 {att_db:+.1f} dB",
                TEXT,
            )
        elif state == "unstable":
            self._set_adaptive_metric("发散保护已触发 · 自适应已停止", RED)
        else:
            self._reset_adaptive_metric()

    def _apply_mode_panel(self, _event: tk.Event | None = None) -> None:
        mode = self._current_mode()
        self.fixed_panel.pack_forget()
        self.adaptive_panel.pack_forget()
        if mode == MODE_FIXED:
            self.fixed_panel.pack(fill="both", expand=True)
            self.control_title_label.configure(text="反相控制")
            self.control_note.configure(text="输出 = -输入 × 增益")
            self.input_legend.configure(text="● 麦克风")
            self.in_label.configure(text="麦克风输入")
        else:
            self.adaptive_panel.pack(fill="both", expand=True)
            self.control_title_label.configure(text="自适应控制")
            self.control_note.configure(text="FxLMS · 自动校准次级路径")
            self.input_legend.configure(text="● 误差麦克风")
            self.in_label.configure(text="误差麦克风")
            if mode == MODE_ADAPTIVE_FF:
                hint = (
                    "双麦前馈：输入设备需至少 2 个输入声道。声道 1 接参考麦克风（靠近噪声源），"
                    "声道 2 接误差麦克风（靠近耳机/耳道）。启动后先播放约 3 秒探测声校准次级路径。"
                )
            else:
                hint = (
                    "单麦反馈：当前麦克风作为误差麦克风。启动后先播放约 3 秒轻柔探测声，"
                    "自动测出耳机→麦克风的路径，再持续更新反相滤波器。建议把麦克风放在耳机出声口附近。"
                )
            self.adaptive_hint.configure(text=hint)
            self._reset_adaptive_metric()
        if self._engine is None and str(self.pill.cget("text")) == "● 待机":
            self._set_pill("● 待机", "#9fb3ce", "#17263b")
            self._set_status_detail(self._idle_status_text(), SUBTEXT)
        self._update_latency_label()

    def _on_mode_changed(self, _event: tk.Event | None = None) -> None:
        if self._engine is not None:
            self.var_mode.set(MODE_LABELS[self._engine.config.mode])
            return
        self._apply_mode_panel()

    def _on_adaptive_speed_changed(self, value: float) -> None:
        self.adaptive_speed_value.configure(text=self._format_percent(value))
        if self._engine is not None:
            self._engine.set_adaptive_step(adaptive_step_from_speed(value))

    # ---- 操作区 -------------------------------------------------------
    def _build_action_area(self, parent: tk.Misc) -> None:
        outer = tk.Frame(parent, bg=BG)
        outer.pack(fill="x")
        row = tk.Frame(outer, bg=BG)
        row.pack(fill="x")

        self.start_btn = tk.Button(
            row,
            text="开始降噪",
            command=self._start,
            bg=GREEN,
            fg="#05251c",
            activebackground="#6ee7b7",
            activeforeground="#05251c",
            disabledforeground="#5d8f87",
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=(self.FONT, 12, "bold"),
            cursor="hand2",
            pady=9,
        )
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.stop_btn = tk.Button(
            row,
            text="停止 (Esc)",
            command=self._stop,
            bg="#e05252",
            fg="#ffffff",
            activebackground="#f87171",
            activeforeground="#ffffff",
            disabledforeground="#7e5c63",
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=(self.FONT, 12, "bold"),
            cursor="hand2",
            pady=9,
            state="disabled",
        )
        self.stop_btn.pack(side="left", fill="x", expand=True, padx=(5, 0))
        self._wire_hover(self.start_btn, GREEN, GREEN_HOVER)
        self._wire_hover(self.stop_btn, "#e05252", RED_HOVER)

        self.status_detail = tk.Label(
            outer,
            text="尚未启动。选择输入设备与耳机后点击“开始降噪”。",
            bg=BG,
            fg=SUBTEXT,
            font=(self.FONT, 9),
            justify="left",
            anchor="w",
            wraplength=372,
        )
        self.status_detail.pack(fill="x", pady=(8, 8))

        tip = (
            "安全提示：先调低系统音量并戴好耳机，从 50% 左右增益开始；"
            "若出现啸叫或不适，立即按 Esc 停止。"
        )
        tk.Label(
            outer,
            text=tip,
            bg=BG,
            fg="#d8b566",
            font=(self.FONT, 9),
            justify="left",
            anchor="w",
            wraplength=372,
        ).pack(fill="x")

    # ---- 右侧图表 -----------------------------------------------------
    def _build_wave_card(self, parent: tk.Misc) -> None:
        _outer, body, head = self._new_card(parent, "实时波形")
        legend = tk.Frame(head, bg=CARD)
        legend.pack(side="right")
        self.input_legend = tk.Label(legend, text="● 误差麦克风", bg=CARD, fg=ACCENT, font=(self.FONT, 9))
        self.input_legend.pack(side="left", padx=(0, 10))
        self.output_legend = tk.Label(legend, text="● 反相输出", bg=CARD, fg=ANTI, font=(self.FONT, 9))
        self.output_legend.pack(side="left")
        self.wave_canvas = tk.Canvas(
            body,
            bg=PLOT_BG,
            height=214,
            highlightthickness=1,
            highlightbackground="#16283e",
            bd=0,
        )
        self.wave_canvas.pack(fill="x")
        self.wave_canvas.bind("<Configure>", self._on_canvas_configure)

    def _build_spectrum_card(self, parent: tk.Misc) -> None:
        _outer, body, head = self._new_card(parent, "误差麦克风频谱")
        tk.Label(
            head,
            text="20 Hz – 12 kHz · 对数频率",
            bg=CARD,
            fg=MUTED,
            font=(self.FONT, 9),
        ).pack(side="right")
        self.spec_canvas = tk.Canvas(
            body,
            bg=PLOT_BG,
            height=150,
            highlightthickness=1,
            highlightbackground="#16283e",
            bd=0,
        )
        self.spec_canvas.pack(fill="x")
        self.spec_canvas.bind("<Configure>", self._on_canvas_configure)

    def _build_meter_card(self, parent: tk.Misc) -> None:
        _outer, body, head = self._new_card(parent, "电平监测", bottom_gap=0)
        self.level_warning = tk.Label(
            head,
            text="待机",
            bg=CARD,
            fg=MUTED,
            font=(self.FONT, 9, "bold"),
        )
        self.level_warning.pack(side="right")
        self.in_bar, self.in_value, self.in_label = self._add_meter_row(body, "误差麦克风", ACCENT)
        self.out_bar, self.out_value, self.out_label = self._add_meter_row(body, "反相输出", ANTI)
        self.latency_label = tk.Label(
            body,
            text="",
            bg=CARD,
            fg=MUTED,
            font=(self.FONT, 9),
            anchor="w",
            justify="left",
        )
        self.latency_label.pack(fill="x", pady=(2, 0))

    def _add_meter_row(self, parent: tk.Misc, title: str, color: str) -> tuple[tk.Canvas, tk.Label, tk.Label]:
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", pady=(0, 8))
        top = tk.Frame(row, bg=CARD)
        top.pack(fill="x")
        title_label = tk.Label(top, text=title, bg=CARD, fg=SUBTEXT, font=(self.FONT, 10))
        title_label.pack(side="left")
        value = tk.Label(top, text="—", bg=CARD, fg=color, font=(self.FONT, 10, "bold"))
        value.pack(side="right")
        bar = tk.Canvas(row, height=12, bg="#08111f", highlightthickness=0, bd=0)
        bar.pack(fill="x", pady=(4, 0))
        bar.bind(
            "<Configure>",
            lambda _e, c=bar, col=color: self._draw_meter_bar(
                c, self._in_db if col == ACCENT else self._out_db, col
            ),
        )
        return bar, value, title_label

    # ------------------------------------------------------------------
    # 格式化
    # ------------------------------------------------------------------
    def _format_percent(self, value: float) -> str:
        return f"{float(value):.0f}%"

    def _format_balance(self, value: float) -> str:
        value = float(value)
        if abs(value) < 0.5:
            return "居中"
        if value < 0:
            return f"左 {abs(value):.0f}%"
        return f"右 {value:.0f}%"

    def _format_hz(self, value: float) -> str:
        return f"{float(value):.0f} Hz"

    def _format_khz(self, value: float) -> str:
        return f"{float(value) / 1000.0:.1f} kHz"

    @staticmethod
    def _parse_int_prefix(text: str, fallback: int) -> int:
        try:
            return int(str(text).split()[0])
        except (ValueError, IndexError):
            return fallback

    # ------------------------------------------------------------------
    # 设备枚举与选择
    # ------------------------------------------------------------------
    def _refresh_devices_clicked(self) -> None:
        self._refresh_devices(keep=True)

    def _refresh_devices(self, keep: bool = True) -> None:
        if self._engine is not None:
            return
        previous_api = self.var_api.get()
        previous_in = self._selected_input_device()
        previous_out = self._selected_output_device()
        previous_in_index = previous_in.index if previous_in else None
        previous_out_index = previous_out.index if previous_out else None
        previous_api_index = previous_in.hostapi if previous_in else None
        try:
            hostapis, devices = enumerate_audio_devices()
        except Exception as exc:
            self._devices = []
            self._apis = []
            self.api_combo["values"] = []
            self.input_combo["values"] = []
            self.output_combo["values"] = []
            self.var_api.set("")
            self.var_input.set("")
            self.var_output.set("")
            self._inputs_for_api = []
            self._outputs_for_api = []
            self._set_running_ui(False)
            self._set_status_detail("无法枚举音频设备：" + friendly_audio_error(exc), RED)
            self._set_pill("● 设备错误", RED, "#431b22")
            return

        self._devices = devices
        apis: list[dict] = []
        for api_index, info in enumerate(hostapis):
            inputs = [d for d in devices if d.hostapi == api_index and d.is_input]
            outputs = [d for d in devices if d.hostapi == api_index and d.is_output]
            if inputs and outputs:
                apis.append(
                    {
                        "index": api_index,
                        "name": str(info.get("name", f"接口 {api_index}")),
                        "info": info,
                        "inputs": inputs,
                        "outputs": outputs,
                    }
                )
        self._apis = apis
        if not apis:
            self.api_combo["values"] = []
            self.input_combo["values"] = []
            self.output_combo["values"] = []
            self.var_api.set("")
            self.var_input.set("")
            self.var_output.set("")
            self._inputs_for_api = []
            self._outputs_for_api = []
            self._set_running_ui(False)
            self._set_status_detail("没有找到同时支持输入和输出的音频接口。请检查麦克风/耳机后点“刷新设备”。", RED)
            self._set_pill("● 设备缺失", RED, "#431b22")
            return

        names = [api["name"] for api in apis]
        self.api_combo["values"] = names
        wanted_api = previous_api if keep and previous_api in names else ""
        if not wanted_api:
            for api in apis:
                if "WASAPI" in api["name"]:
                    wanted_api = api["name"]
                    break
        if not wanted_api:
            for api in apis:
                if "MME" in api["name"]:
                    wanted_api = api["name"]
                    break
        if not wanted_api:
            wanted_api = names[0]
        api = next(a for a in apis if a["name"] == wanted_api)
        self.api_combo.current(names.index(wanted_api))

        same_api = keep and previous_api == wanted_api
        keep_in = previous_in_index if same_api and previous_api_index == api["index"] else None
        keep_out = previous_out_index if same_api else None
        self._populate_devices_for_api(api, reset_transport=not same_api or not keep, keep_in=keep_in, keep_out=keep_out)
        self._set_running_ui(False)
        self._set_status_detail(self._idle_status_text(), SUBTEXT)
        self._set_pill("● 待机", "#9fb3ce", "#17263b")
        self._update_latency_label()

    def _populate_devices_for_api(
        self,
        api: dict,
        *,
        reset_transport: bool,
        keep_in: int | None = None,
        keep_out: int | None = None,
    ) -> None:
        inputs: list[AudioDevice] = api["inputs"]
        outputs: list[AudioDevice] = api["outputs"]
        self._inputs_for_api = inputs
        self._outputs_for_api = outputs
        default_in = int(api["info"].get("default_input_device", -1) or -1)
        default_out = int(api["info"].get("default_output_device", -1) or -1)

        in_ids = [d.index for d in inputs]
        out_ids = [d.index for d in outputs]
        if keep_in is not None and keep_in in in_ids:
            in_index = keep_in
        elif default_in in in_ids:
            in_index = default_in
        else:
            in_index = inputs[0].index
        if keep_out is not None and keep_out in out_ids:
            out_index = keep_out
        elif default_out in out_ids:
            out_index = default_out
        else:
            out_index = outputs[0].index

        self.input_combo["values"] = [f"{d.name} (#{d.index})" for d in inputs]
        self.input_combo.current(in_ids.index(in_index))
        self.output_combo["values"] = [f"{d.name} (#{d.index})" for d in outputs]
        self.output_combo.current(out_ids.index(out_index))

        if reset_transport:
            api_name = str(api["name"])
            if "WASAPI" in api_name or "WDM-KS" in api_name:
                self.var_rate.set("48000 Hz")
                self.var_block.set("128 样本")
            else:
                self.var_rate.set("44100 Hz")
                self.var_block.set("256 样本")
        for combo in (self.api_combo, self.input_combo, self.output_combo, self.rate_combo, self.block_combo):
            combo.configure(state="readonly")

    def _on_api_changed(self, _event: tk.Event | None = None) -> None:
        if self._engine is not None:
            return
        name = self.var_api.get()
        api = next((a for a in self._apis if a["name"] == name), None)
        if api is None:
            return
        self._populate_devices_for_api(api, reset_transport=True)
        self._update_latency_label()

    def _selected_input_device(self) -> AudioDevice | None:
        if not hasattr(self, "input_combo"):
            return None
        index = self.input_combo.current()
        if 0 <= index < len(self._inputs_for_api):
            return self._inputs_for_api[index]
        return None

    def _selected_output_device(self) -> AudioDevice | None:
        if not hasattr(self, "output_combo"):
            return None
        index = self.output_combo.current()
        if 0 <= index < len(self._outputs_for_api):
            return self._outputs_for_api[index]
        return None

    # ------------------------------------------------------------------
    # 参数变化
    # ------------------------------------------------------------------
    def _on_gain_changed(self, value: float) -> None:
        self.gain_value.configure(text=self._format_percent(value))
        if self._engine is not None:
            self._engine.set_gain(value / 100.0)

    def _on_balance_changed(self, value: float) -> None:
        self.balance_value.configure(text=self._format_balance(value))
        if self._engine is not None:
            self._engine.set_balance(value / 100.0)

    def _on_filter_changed(self, _value: float) -> None:
        self.hp_value.configure(text=self._format_hz(self.var_hp.get()))
        self.lp_value.configure(text=self._format_khz(self.var_lp.get()))
        if self._filter_job is not None:
            try:
                self.after_cancel(self._filter_job)
            except tk.TclError:
                pass
        self._filter_job = self.after(60, self._apply_filter_values)

    def _apply_filter_values(self) -> None:
        self._filter_job = None
        if self._engine is not None:
            self._engine.set_filters(self.var_hp.get(), self.var_lp.get())

    def _on_filters_toggled(self) -> None:
        if self._engine is not None:
            self._engine.set_filters_enabled(bool(self.var_filters.get()))

    def _reset_dsp(self) -> None:
        self.var_gain.set(DEFAULT_GAIN_PCT)
        self.var_balance.set(DEFAULT_BALANCE_PCT)
        self.var_hp.set(DEFAULT_HP)
        self.var_lp.set(DEFAULT_LP)
        self.var_filters.set(True)
        self.gain_value.configure(text=self._format_percent(DEFAULT_GAIN_PCT))
        self.balance_value.configure(text=self._format_balance(DEFAULT_BALANCE_PCT))
        self.hp_value.configure(text=self._format_hz(DEFAULT_HP))
        self.lp_value.configure(text=self._format_khz(DEFAULT_LP))
        if self._filter_job is not None:
            try:
                self.after_cancel(self._filter_job)
            except tk.TclError:
                pass
            self._filter_job = None
        if self._engine is not None:
            self._engine.set_gain(DEFAULT_GAIN_PCT / 100.0)
            self._engine.set_balance(DEFAULT_BALANCE_PCT / 100.0)
            self._engine.set_filters(DEFAULT_HP, DEFAULT_LP)
            self._engine.set_filters_enabled(True)

    # ------------------------------------------------------------------
    # 启停
    # ------------------------------------------------------------------
    def _set_status_detail(self, text: str, color: str = SUBTEXT) -> None:
        if str(self.status_detail.cget("text")) != text or str(self.status_detail.cget("fg")) != color:
            self.status_detail.configure(text=text, fg=color)

    def _set_pill(self, text: str, fg: str, bg: str) -> None:
        if (
            str(self.pill.cget("text")) != text
            or str(self.pill.cget("fg")) != fg
            or str(self.pill.cget("bg")) != bg
        ):
            self.pill.configure(text=text, fg=fg, bg=bg)

    def _set_running_ui(self, running: bool) -> None:
        state = "disabled" if running else "readonly"
        for combo in (
            self.api_combo,
            self.input_combo,
            self.output_combo,
            self.rate_combo,
            self.block_combo,
            self.mode_combo,
            self.length_combo,
        ):
            combo.configure(state=state)
        refresh_state = "disabled" if running else "normal"
        self.refresh_btn.configure(
            state=refresh_state,
            bg="#132236" if running else "#16273d",
            fg="#516785" if running else "#b9cce4",
            cursor="arrow" if running else "hand2",
        )
        can_start = (not running) and bool(self._apis)
        self.start_btn.configure(
            state="normal" if can_start else "disabled",
            bg=GREEN if can_start else "#173a35",
            fg="#05251c" if can_start else "#5d8f87",
            cursor="hand2" if can_start else "arrow",
        )
        self.stop_btn.configure(
            state="normal" if running else "disabled",
            bg="#e05252" if running else "#332127",
            fg="#ffffff" if running else "#7e5c63",
            cursor="hand2" if running else "arrow",
        )

    def _start(self) -> None:
        if self._engine is not None:
            return
        in_dev = self._selected_input_device()
        out_dev = self._selected_output_device()
        if in_dev is None or out_dev is None:
            self._set_pill("● 缺少设备", RED, "#431b22")
            self._set_status_detail("请先选择麦克风和耳机输出；若列表为空，点“刷新设备”。", RED)
            return
        if in_dev.hostapi != out_dev.hostapi:
            self._set_pill("● 接口不匹配", RED, "#431b22")
            self._set_status_detail("麦克风与耳机不在同一个音频接口，请重新选择。", RED)
            return

        mode = self._current_mode()
        adaptive = mode != MODE_FIXED
        if mode == MODE_ADAPTIVE_FF and in_dev.max_input_channels < 2:
            self._set_pill("● 声道不足", RED, "#431b22")
            self._set_status_detail(
                "双麦前馈需要输入设备至少 2 个声道。请在“麦克风”中选择 2 声道输入设备，"
                "或改用单麦反馈/固定模式。",
                RED,
            )
            return

        sample_rate = self._parse_int_prefix(self.var_rate.get(), 48000)
        block_size = self._parse_int_prefix(self.var_block.get(), 128)
        gain = float(self.var_gain.get()) / 100.0
        balance = float(self.var_balance.get()) / 100.0
        hp = float(self.var_hp.get())
        lp = float(self.var_lp.get())
        filters_enabled = bool(self.var_filters.get())
        adaptive_step = (
            adaptive_step_from_speed(float(self.var_adaptive_speed.get()))
            if adaptive
            else DEFAULT_ADAPTIVE_STEP
        )
        adaptive_length = self._selected_adaptive_length() if adaptive else DEFAULT_ADAPTIVE_LENGTH

        self.start_btn.configure(state="disabled", cursor="arrow")
        self.update_idletasks()
        engine: AncAudioEngine | None = None
        try:
            config = EngineConfig(
                input_device=in_dev.index,
                output_device=out_dev.index,
                sample_rate=sample_rate,
                block_size=block_size,
                mode=mode,
                adaptive_step=adaptive_step,
                adaptive_length=adaptive_length,
            )
            engine = AncAudioEngine(
                config,
                gain=gain,
                hp_hz=hp,
                lp_hz=lp,
                balance=balance,
                filters_enabled=filters_enabled,
            )
            engine.start()
        except Exception as exc:
            if engine is not None:
                try:
                    engine.stop(fade_wait_s=0.0)
                except Exception:
                    pass
            self._engine = None
            self._set_running_ui(False)
            self._reset_adaptive_metric()
            self._set_pill("● 启动失败", RED, "#431b22")
            self._set_status_detail("启动失败：" + friendly_audio_error(exc), RED)
            return

        self._engine = engine
        self._engine_started_at = time.monotonic()
        self._reported_status_events = 0
        self._quiet_since = None
        self._quiet_hint_shown = False
        self._buffer_warning_active = False
        self._buffer_warning_until = 0.0
        self._spec_smooth = None
        self._set_running_ui(True)
        if adaptive:
            self._set_pill("● 校准中", "#5eead4", "#0f3f3d")
            self._set_status_detail("正在校准次级路径 · 请保持安静（0%）", TEXT)
            self._set_adaptive_metric("正在校准次级路径 · 0% · 请保持安静", ACCENT)
        else:
            self._set_pill("● 降噪中", "#5eead4", "#0f3d33")
            self._set_status_detail(self._running_status_text(), TEXT)
        self._update_latency_label()

    def _stop(self) -> None:
        if self._engine is None:
            return
        engine = self._engine
        self._engine = None
        try:
            engine.stop()
        except Exception:
            pass
        self._spec_smooth = None
        self._quiet_since = None
        self._quiet_hint_shown = False
        self._buffer_warning_active = False
        self._buffer_warning_until = 0.0
        self._set_running_ui(False)
        self._set_pill("● 待机", "#9fb3ce", "#17263b")
        self._set_status_detail("已停止。耳机不再输出反相声波。", SUBTEXT)
        self._reset_adaptive_metric()
        self._show_idle_plots()
        self._reset_meters()
        self._update_latency_label()

    def _handle_runtime_failure(
        self,
        message: str,
        *,
        pill_text: str = "● 音频中断",
        pill_fg: str = "#fca5a5",
        pill_bg: str = "#431b22",
    ) -> None:
        engine = self._engine
        self._engine = None
        if engine is not None:
            try:
                engine.stop(fade_wait_s=0.05)
            except Exception:
                pass
        self._spec_smooth = None
        self._quiet_since = None
        self._quiet_hint_shown = False
        self._buffer_warning_active = False
        self._buffer_warning_until = 0.0
        self._set_running_ui(False)
        self._set_pill(pill_text, pill_fg, pill_bg)
        self._set_status_detail(message, RED)
        self._reset_adaptive_metric()
        self._show_idle_plots()
        self._reset_meters()
        self._update_latency_label()

    def _on_escape(self, _event: tk.Event | None = None) -> str:
        if self._engine is not None:
            self._stop()
        return "break"

    def _on_close(self) -> None:
        if self._tick_job is not None:
            try:
                self.after_cancel(self._tick_job)
            except tk.TclError:
                pass
            self._tick_job = None
        if self._filter_job is not None:
            try:
                self.after_cancel(self._filter_job)
            except tk.TclError:
                pass
            self._filter_job = None
        engine = self._engine
        self._engine = None
        if engine is not None:
            try:
                engine.stop(fade_wait_s=0.05)
            except Exception:
                pass
        self.destroy()

    # ------------------------------------------------------------------
    # 刷新与绘制
    # ------------------------------------------------------------------
    def _update_latency_label(self) -> None:
        engine = self._engine
        if engine is not None:
            sample_rate = engine.config.sample_rate
            block_size = engine.config.block_size
        else:
            sample_rate = self._parse_int_prefix(self.var_rate.get(), 48000)
            block_size = self._parse_int_prefix(self.var_block.get(), 128)
        text = f"采样率 {sample_rate} Hz · 缓冲块 {block_size} 样本（约 {block_size / sample_rate * 1000.0:.1f} ms）"
        if engine is not None:
            lat_in, lat_out = engine.stream_latency
            if lat_in is not None and lat_out is not None:
                text += f" · 设备回调延迟 {lat_in * 1000.0:.1f}/{lat_out * 1000.0:.1f} ms"
        self.latency_label.configure(text=text)

    def _ui_tick(self) -> None:
        try:
            engine = self._engine
            if engine is not None:
                error = engine.callback_error
                if error:
                    self._handle_runtime_failure("音频流异常中断：" + error)
                elif (
                    time.monotonic() - self._engine_started_at > 0.4
                    and not engine.stream_is_active()
                ):
                    self._handle_runtime_failure("音频流已中断：耳机或麦克风可能被拔出、被占用。")
                else:
                    mon_in, mon_out, stats = engine.get_monitor()
                    sample_rate = engine.config.sample_rate
                    self._draw_wave(mon_in, mon_out, sample_rate)
                    self._draw_spectrum(mon_in, sample_rate)
                    self._update_meters(stats)
                    self._update_adaptive_metric(stats)
                    if engine.is_adaptive and str(stats.get("adaptive_state", "")) == "failed":
                        self._handle_runtime_failure(
                            self._adaptive_failure_message(),
                            pill_text="● 校准失败",
                        )
                        self._set_adaptive_metric("校准失败：探测声过弱", RED)
                        return
                    if engine.is_adaptive and str(stats.get("adaptive_state", "")) == "unstable":
                        self._handle_runtime_failure(
                            "自适应发散保护已触发：误差异常增大，已停止自适应并静音输出。"
                            "请降低自适应速度（或改用更稳定的接口）后重新开始。",
                            pill_text="● 自适应保护",
                        )
                        self._set_adaptive_metric("发散保护已触发 · 自适应已停止", RED)
                        return
                    events = int(stats.get("status_events", 0))
                    if events > 0 and events != self._reported_status_events:
                        self._reported_status_events = events
                        self._buffer_warning_active = True
                        self._buffer_warning_until = time.monotonic() + 3.0
                    self._update_running_chrome(engine, stats)
        finally:
            self._tick_job = self.after(40, self._ui_tick)

    def _adaptive_failure_message(self) -> str:
        return (
            "校准失败：误差麦克风没有收到足够的探测声。请把麦克风靠近耳机出声口、"
            "确认系统音量和输出设备，或改用固定反相模式。"
        )

    def _update_quiet_tracking(self, input_rms: float) -> bool:
        now = time.monotonic()
        if input_rms < 1e-5:
            if self._quiet_since is None:
                self._quiet_since = now
            if now - self._quiet_since >= 1.5:
                self._quiet_hint_shown = True
        else:
            self._quiet_since = None
            self._quiet_hint_shown = False
        return self._quiet_hint_shown

    def _update_running_chrome(self, engine: AncAudioEngine, stats: dict) -> None:
        now = time.monotonic()
        if self._buffer_warning_active and now < self._buffer_warning_until:
            label = "● 自适应降噪中 · 缓冲警告" if engine.is_adaptive else "● 降噪中 · 缓冲警告"
            self._set_pill(label, YELLOW, "#3d3415")
            events = int(stats.get("status_events", 0))
            self._set_status_detail(
                f"音频缓冲报警 {events} 次；可尝试把缓冲块增大到 256/512，或切换接口。",
                YELLOW,
            )
            return
        if self._buffer_warning_active:
            self._buffer_warning_active = False

        if engine.is_adaptive:
            if str(stats.get("adaptive_state", "idle")) == "calibrating":
                pct = float(stats.get("calibration_progress", 0.0)) * 100.0
                self._set_pill("● 校准中", "#5eead4", "#0f3f3d")
                self._set_status_detail(f"正在校准次级路径 · 请保持安静（{pct:.0f}%）", TEXT)
                return
            pill_text = "● 自适应降噪中"
        else:
            pill_text = "● 降噪中"

        if self._update_quiet_tracking(float(stats.get("input_rms", 0.0))):
            self._set_pill(pill_text, "#5eead4", "#0f3d33")
            self._set_status_detail(
                "未检测到麦克风信号：请检查系统麦克风是否静音、应用麦克风权限是否已开启，"
                "并确认选对了输入设备。",
                YELLOW,
            )
            return
        self._set_pill(pill_text, "#5eead4", "#0f3d33")
        self._set_status_detail(self._running_status_text(stats), TEXT)

    def _running_status_text(self, stats: dict | None = None) -> str:
        engine = self._engine
        if engine is None:
            return ""
        config = engine.config
        if not engine.is_adaptive:
            return (
                f"正在输出反相声波 · 增益 {round(engine.processor.gain * 100)}% · "
                f"{config.sample_rate} Hz / {config.block_size} 样本"
            )
        data = stats if stats is not None else engine.get_monitor()[2]
        state = str(data.get("adaptive_state", "idle"))
        if state == "calibrating":
            pct = float(data.get("calibration_progress", 0.0)) * 100.0
            return f"正在校准次级路径 · 请保持安静（{pct:.0f}%）"
        if state == "failed":
            return "校准失败：探测声过弱"
        if state == "unstable":
            return "自适应发散保护已触发"
        length = int(data.get("filter_length", engine.processor.filter_length))
        atten = float(data.get("attenuation_db", 0.0))
        return f"FxLMS 自适应降噪中 · 估计衰减 {atten:+.1f} dB · {length} 点"

    def _on_canvas_configure(self, _event: tk.Event | None = None) -> None:
        if self._engine is None:
            self._show_idle_plots()
        else:
            self._draw_wave_grid()

    def _redraw_idle_if_needed(self) -> None:
        if self._engine is None:
            self._show_idle_plots()

    def _draw_wave_grid(self) -> None:
        canvas = self.wave_canvas
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        if width <= 2 or height <= 2:
            return
        canvas.delete("grid")
        for i in range(1, 8):
            x = width * i / 8.0
            canvas.create_line(x, 0, x, height, fill="#112035", width=1, tags="grid")
        for fraction in (0.2, 0.4, 0.5, 0.6, 0.8):
            y = height * fraction
            color = "#1f3652" if fraction == 0.5 else "#13233a"
            canvas.create_line(0, y, width, y, fill=color, width=1, tags="grid")
        canvas.tag_lower("grid")

    def _show_idle_plots(self) -> None:
        if not hasattr(self, "wave_canvas"):
            return
        canvas = self.wave_canvas
        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 1)
        canvas.delete("wave")
        canvas.delete("scale")
        canvas.delete("hint")
        if width > 10 and height > 10:
            self._draw_wave_grid()
            canvas.create_text(
                width / 2.0,
                height / 2.0,
                text="等待开始后显示实时波形",
                fill="#445b7b",
                font=(self.FONT, 10),
                tags="hint",
            )
            canvas.tag_raise("hint")
        self._spec_smooth = None
        self._draw_spectrum(None)

    def _draw_wave(self, mon_in: np.ndarray, mon_out: np.ndarray, sample_rate: int) -> None:
        canvas = self.wave_canvas
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        if width <= 20 or height <= 20:
            return
        canvas.delete("hint")
        canvas.delete("wave")
        canvas.delete("scale")
        window = min(len(mon_in), max(64, int(sample_rate * 0.030)))
        if window < 16:
            return
        x_in = np.asarray(mon_in[-window:], dtype=np.float64)
        x_out = np.asarray(mon_out[-window:], dtype=np.float64)
        peak = float(max(np.max(np.abs(x_in)), np.max(np.abs(x_out)), 1e-9))
        full_scale = 1.0
        for candidate in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            if candidate >= peak * 1.05:
                full_scale = candidate
                break
        points = int(min(760, max(220, width)))
        indices = np.linspace(0, window - 1, points).astype(np.int64)
        xs = np.linspace(0.0, float(width), points)
        mid = height / 2.0
        amplitude = max(mid - 7.0, 1.0)

        def coords(signal: np.ndarray) -> list[float]:
            clipped = np.clip(signal[indices], -full_scale, full_scale) / full_scale
            ys = mid - clipped * amplitude
            flat = np.empty(points * 2, dtype=np.float64)
            flat[0::2] = xs
            flat[1::2] = ys
            return flat.tolist()

        canvas.create_line(*coords(x_out), fill=ANTI, width=1.8, tags="wave")
        canvas.create_line(*coords(x_in), fill=ACCENT, width=1.3, tags="wave")
        canvas.create_text(
            9,
            7,
            text=f"垂直量程 ±{full_scale:g}",
            anchor="nw",
            fill="#5f7797",
            font=(self.FONT, 8),
            tags="scale",
        )

    def _draw_spectrum(self, mon_in: np.ndarray | None, sample_rate: int | None = None) -> None:
        canvas = self.spec_canvas
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        canvas.delete("spec")
        if width < 80 or height < 60:
            return
        x_left = 38.0
        x_right = width - 10.0
        y_top = 10.0
        y_bottom = height - 22.0
        if x_right - x_left < 30 or y_bottom - y_top < 20:
            return
        db_floor = -90.0
        for db_value in (0, -20, -40, -60, -80):
            y = y_top + (-db_value / -db_floor) * (y_bottom - y_top)
            canvas.create_line(x_left, y, x_right, y, fill="#132238", width=1, tags="spec")
            canvas.create_text(
                x_left - 6,
                y,
                text=str(db_value),
                anchor="e",
                fill="#5f7797",
                font=(self.FONT, 8),
                tags="spec",
            )
        f_min = 20.0
        f_max = min(12000.0, (sample_rate or 48000) * 0.475)
        log_span = math.log10(f_max / f_min)

        for freq in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000):
            if freq > f_max * 1.001:
                continue
            x = x_left + (math.log10(freq / f_min) / log_span) * (x_right - x_left)
            canvas.create_line(x, y_bottom, x, y_bottom + 4, fill="#2a3f5b", tags="spec")
            label = f"{freq / 1000:g}k" if freq >= 1000 else f"{freq:g}"
            canvas.create_text(
                x,
                y_bottom + 7,
                text=label,
                anchor="n",
                fill="#5f7797",
                font=(self.FONT, 8),
                tags="spec",
            )

        if mon_in is None or sample_rate is None:
            canvas.create_text(
                (x_left + x_right) / 2.0,
                (y_top + y_bottom) / 2.0,
                text="等待开始后显示误差麦克风频谱",
                fill="#445b7b",
                font=(self.FONT, 10),
                tags="spec",
            )
            return

        n = int(min(2048, mon_in.size))
        if n < 64:
            return
        data = np.asarray(mon_in[-n:], dtype=np.float64)
        window = np.hanning(n)
        spectrum = np.abs(np.fft.rfft(data * window)) * 2.0 / max(float(np.sum(window)), 1e-12)
        db = 20.0 * np.log10(np.maximum(spectrum, 1e-9))
        freqs = np.fft.rfftfreq(n, 1.0 / float(sample_rate))
        points = int(min(max((x_right - x_left) * 0.8, 80), 220))
        freq_grid = np.geomspace(f_min, f_max, points)
        db_grid = np.interp(freq_grid, freqs, db)
        if self._spec_smooth is not None and self._spec_smooth.size == points:
            smooth = 0.65 * self._spec_smooth + 0.35 * db_grid
        else:
            smooth = db_grid
        self._spec_smooth = smooth
        xs = x_left + (np.log10(freq_grid / f_min) / log_span) * (x_right - x_left)
        ys = y_top + np.clip((0.0 - smooth) / (-db_floor), 0.0, 1.0) * (y_bottom - y_top)
        flat = np.empty(points * 2, dtype=np.float64)
        flat[0::2] = xs
        flat[1::2] = ys
        canvas.create_line(*flat.tolist(), fill=ACCENT, width=1.8, tags="spec")

    def _draw_meter_bar(self, canvas: tk.Canvas, db: float, color: str) -> None:
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        if width <= 2 or height <= 2:
            return
        canvas.delete("all")
        canvas.create_rectangle(0, 0, width, height, fill="#08111f", outline="")
        fraction = min(max((db + 80.0) / 80.0, 0.0), 1.0)
        filled = int(width * fraction)
        if filled > 1:
            canvas.create_rectangle(0, 0, filled, height, fill=color, outline="")
        for marker in (0.25, 0.5, 0.75):
            x = width * marker
            canvas.create_line(x, 0, x, height, fill="#13233a")

    def _update_meters(self, stats: dict) -> None:
        now = time.monotonic()
        if stats.get("input_clipping"):
            self._clip_hold_until = now + 1.2
        if stats.get("limiter_active"):
            self._limit_hold_until = now + 1.2
        clip_active = now < self._clip_hold_until
        limit_active = now < self._limit_hold_until

        in_rms = float(stats.get("input_rms", 0.0))
        out_rms = float(stats.get("output_rms", 0.0))
        if in_rms > 1e-8:
            db_in = 20.0 * math.log10(max(in_rms, 1e-12))
        else:
            db_in = -100.0
        if out_rms > 1e-8:
            db_out = 20.0 * math.log10(max(out_rms, 1e-12))
        else:
            db_out = -100.0
        self._in_db = db_in if db_in >= self._in_db else max(db_in, self._in_db - 2.4)
        self._out_db = db_out if db_out >= self._out_db else max(db_out, self._out_db - 2.4)

        self.in_value.configure(text=self._format_level(self._in_db, in_rms))
        self.out_value.configure(text=self._format_level(self._out_db, out_rms))
        in_color = RED if clip_active else ACCENT
        out_color = YELLOW if limit_active else ANTI
        self._draw_meter_bar(self.in_bar, self._in_db, in_color)
        self._draw_meter_bar(self.out_bar, self._out_db, out_color)

        if clip_active and limit_active:
            self.level_warning.configure(text="输入满幅 · 输出限幅", fg=RED)
        elif clip_active:
            self.level_warning.configure(text="输入满幅", fg=RED)
        elif limit_active:
            self.level_warning.configure(text="输出限幅", fg=YELLOW)
        else:
            self.level_warning.configure(text="正常", fg=GREEN)

    @staticmethod
    def _format_level(display_db: float, rms: float) -> str:
        if rms <= 1e-8:
            return "-∞ dBFS"
        return f"{display_db:.1f} dBFS"

    def _reset_meters(self) -> None:
        self._in_db = -100.0
        self._out_db = -100.0
        self._clip_hold_until = 0.0
        self._limit_hold_until = 0.0
        self.in_value.configure(text="—")
        self.out_value.configure(text="—")
        self.level_warning.configure(text="待机", fg=MUTED)
        self._draw_meter_bar(self.in_bar, -100.0, ACCENT)
        self._draw_meter_bar(self.out_bar, -100.0, ANTI)


def main() -> None:
    app = AncApp()
    app.mainloop()


if __name__ == "__main__":
    main()
