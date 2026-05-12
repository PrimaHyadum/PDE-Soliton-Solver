"""
Графический интерфейс для численного решения солитонных уравнений
с запаздыванием (преддипломная практика, Пермяков И.С.).
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import csv
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from pde_models import SineGordonKinkModel, Phi4KinkModel, DoubleSineGordonKinkModel, PDEModel
from solver import DelayPDESolver

# ----------------------------------------------------------------------
# Константы по умолчанию (чтобы не разбрасывать числа по коду)
# ----------------------------------------------------------------------
DEFAULT_S = 0.3
DEFAULT_L = 10.0
DEFAULT_T = 5.0
DEFAULT_N = 50
DEFAULT_M = 50

# ----------------------------------------------------------------------
# Вспомогательная функция для вычисления M из условия устойчивости
# ----------------------------------------------------------------------
def compute_M(N, L, T, a, s):
    """Вычисляет минимальное допустимое количество узлов по времени M для заданных параметров."""
    h = L / (N - 1)
    if s > 0.25:
        min_ratio = np.sqrt(1.0 / (1.0 - 1.0/(4.0*s)))
    else:
        min_ratio = 1.0
    ratio = max(min_ratio, 1.0) + 0.1   # запас
    M = int(T / (ratio * h / a)) + 1 if a != 0 else 1
    return max(M, 3)

# ----------------------------------------------------------------------
# Вспомогательный класс для подсказок (ToolTip)
# ----------------------------------------------------------------------
class ToolTip:
    """Создаёт всплывающую подсказку при наведении на виджет."""
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip_window = None
        widget.bind('<Enter>', self.show_tip)
        widget.bind('<Leave>', self.hide_tip)

    def show_tip(self, event=None):
        x, y, _, _ = self.widget.bbox("insert") if hasattr(self.widget, "bbox") else (0, 0, 0, 0)
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 25
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(tw, text=self.text, justify=tk.LEFT,
                         background="#ffffe0", relief=tk.SOLID, borderwidth=1,
                         font=("tahoma", "8", "normal"))
        label.pack()

    def hide_tip(self, event=None):
        if self.tip_window:
            self.tip_window.destroy()
            self.tip_window = None

# ----------------------------------------------------------------------
# Вспомогательные диалоги и утилиты
# ----------------------------------------------------------------------
class CSVLoaderDialog(tk.Toplevel):
    """Окно выбора строки из CSV-файла с параметрами."""
    def __init__(self, parent, filepath):
        super().__init__(parent)
        self.title("Выберите строку с параметрами")
        self.geometry("800x400")
        self.result = None

        try:
            with open(filepath, 'r', newline='') as f:
                reader = csv.DictReader(f)
                self.data = list(reader)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось прочитать CSV:\n{e}")
            self.destroy()
            return

        if not self.data:
            messagebox.showinfo("Пусто", "Файл не содержит данных.")
            self.destroy()
            return

        columns = list(self.data[0].keys())
        tree = ttk.Treeview(self, columns=columns, show='headings')
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        for row in self.data:
            tree.insert('', tk.END, values=[row[c] for c in columns])

        tree.pack(fill=tk.BOTH, expand=True)

        btn_frame = ttk.Frame(self)
        btn_frame.pack(pady=5)
        ttk.Button(btn_frame, text="Выбрать", command=lambda: self.on_select(tree)).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Отмена", command=self.destroy).pack(side=tk.LEFT, padx=5)

    def on_select(self, tree):
        selection = tree.selection()
        if not selection:
            messagebox.showwarning("Не выбрано", "Выберите строку.")
            return
        item = tree.item(selection[0])['values']
        columns = list(self.data[0].keys())
        self.result = dict(zip(columns, item))
        self.destroy()

# ----------------------------------------------------------------------
# Фреймы параметров
# ----------------------------------------------------------------------
class ModelParamsFrame(ttk.LabelFrame):
    def __init__(self, parent):
        super().__init__(parent, text="Параметры модели")
        self.entries = {}

    def configure(self, model_cls):
        for widget in self.winfo_children():
            widget.destroy()
        self.entries.clear()
        for i, (name, default, tip) in enumerate(model_cls.param_info()):
            lbl = ttk.Label(self, text=name)
            lbl.grid(row=i, column=0, sticky=tk.W, padx=2, pady=2)
            ToolTip(lbl, tip)
            var = tk.StringVar(value=str(default))
            entry = ttk.Entry(self, textvariable=var, width=12)
            entry.grid(row=i, column=1, sticky=tk.EW, padx=2, pady=2)
            self.entries[name] = var

    def get_values(self):
        return {name: float(var.get()) for name, var in self.entries.items()}

    def set_values(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.entries:
                self.entries[k].set(str(v))

class SchemeParamsFrame(ttk.LabelFrame):
    def __init__(self, parent):
        super().__init__(parent, text="Параметры схемы")
        self.entries = {}
        fields = [
            ('s', str(DEFAULT_S), 'Весовой коэффициент (0 – явная, 1 – неявная)'),
            ('L', str(DEFAULT_L), 'Длина отрезка по x'),
            ('T', str(DEFAULT_T), 'Конечное время'),
            ('N', str(DEFAULT_N), 'Число узлов по пространству'),
            ('M', str(DEFAULT_M), 'Число узлов по времени')
        ]
        for i, (name, default, tip) in enumerate(fields):
            lbl = ttk.Label(self, text=name)
            lbl.grid(row=i, column=0, sticky=tk.W, padx=2, pady=2)
            ToolTip(lbl, tip)
            var = tk.StringVar(value=default)
            entry = ttk.Entry(self, textvariable=var, width=12)
            entry.grid(row=i, column=1, sticky=tk.EW, padx=2, pady=2)
            self.entries[name] = var

    def get_values(self):
        vals = {
            's': float(self.entries['s'].get()),
            'L': float(self.entries['L'].get()),
            'T': float(self.entries['T'].get()),
            'N': int(self.entries['N'].get()),
        }
        M_str = self.entries['M'].get().strip()
        if M_str:
            try:
                vals['M'] = int(M_str)
            except ValueError:
                raise ValueError("M должно быть целым числом.")
        else:
            vals['M'] = None
        return vals

    def set_values(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.entries:
                self.entries[k].set(str(v))

# ----------------------------------------------------------------------
# Окно визуализации
# ----------------------------------------------------------------------
class PlotWindow(tk.Toplevel):
    """Окно с 3D графиком решения и информацией о параметрах."""
    def __init__(self, parent, A, h, delta, M, N, model: PDEModel, L: float, T: float,
                 model_args, scheme_args, max_err, l2_err):
        super().__init__(parent)
        self.title("Визуализация решения")
        self.geometry("1100x700")

        self.model = model
        self.L = L
        self.T = T
        self.A = A
        self.h = h
        self.delta = delta
        self.M = M
        self.N = N
        self.model_args = model_args
        self.scheme_args = scheme_args
        self.max_err = max_err
        self.l2_err = l2_err

        main_frame = ttk.Frame(self)
        main_frame.pack(fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(7, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        info_frame = ttk.Frame(main_frame, width=300)
        info_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        info_frame.pack_propagate(False)

        ttk.Label(info_frame, text="Параметры модели", font=('', 10, 'bold')).pack(anchor=tk.W, pady=(0,5))
        model_text = "\n".join([f"{k} = {v}" for k, v in model_args.items()])
        ttk.Label(info_frame, text=model_text, justify=tk.LEFT).pack(anchor=tk.W, pady=(0,10))

        ttk.Label(info_frame, text="Параметры схемы", font=('', 10, 'bold')).pack(anchor=tk.W, pady=(0,5))
        # auto_M уже не используется, поэтому фильтровать нечего, но оставим, если вдруг осталось
        scheme_show = {k: v for k, v in scheme_args.items() if k not in ('auto_M',)}
        scheme_show['N'] = N
        scheme_show['M'] = M
        scheme_text = "\n".join([f"{k} = {v}" for k, v in scheme_show.items()])
        ttk.Label(info_frame, text=scheme_text, justify=tk.LEFT).pack(anchor=tk.W, pady=(0,10))

        ttk.Label(info_frame, text="Сетка", font=('', 10, 'bold')).pack(anchor=tk.W, pady=(0,5))
        dh_ratio = delta / h if h != 0 else 0
        MN_ratio = M / N if N != 0 else 0
        grid_text = (f"h = {h:.4f}\nΔ = {delta:.4f}\n"
                     f"Δ/h = {dh_ratio:.4f}\nM/N = {MN_ratio:.4f}")
        ttk.Label(info_frame, text=grid_text, justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(info_frame, text="Погрешность", font=('', 10, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        err_text = f"Максимальная ошибка = {max_err:.6g}\nL2 ошибка = {l2_err:.6g}"
        ttk.Label(info_frame, text=err_text, justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 10))

        btn_frame1 = ttk.Frame(info_frame)
        btn_frame1.pack(fill=tk.X, pady=(10, 2))
        ttk.Button(btn_frame1, text="Сохранить график (PNG)", command=self.save_figure).pack(side=tk.LEFT, padx=2)

        btn_frame2 = ttk.Frame(info_frame)
        btn_frame2.pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame2, text="Сохранить координаты (CSV)", command=self.save_solution_csv).pack(side=tk.LEFT, padx=2)

        btn_frame3 = ttk.Frame(info_frame)
        btn_frame3.pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame3, text="Сохранить параметры (CSV)", command=self.save_params_csv).pack(side=tk.LEFT, padx=2)

        self.update_plot()

    def update_plot(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111, projection='3d')

        x = np.linspace(0, self.L, self.N)
        t = np.linspace(0, self.T, self.M)
        X, T_grid = np.meshgrid(x, t)
        Z = self.A

        ax.scatter(X, T_grid, Z, c='red', s=5, label='Численное')

        xx = np.linspace(0, self.L, 100)
        tt = np.linspace(0, self.T, 100)
        Xg, Tg = np.meshgrid(xx, tt)
        Z_exact = self.model.exact_solution(Xg, Tg)
        ax.plot_wireframe(Xg, Tg, Z_exact, color='green', alpha=0.5,
                          linewidth=0.5, label='Точное')

        ax.set_xlabel('x')
        ax.set_ylabel('t')
        ax.set_zlabel('φ')
        ax.legend()
        self.canvas.draw()

    def save_figure(self):
        filepath = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("SVG files", "*.svg")]
        )
        if filepath:
            self.fig.savefig(filepath, dpi=150)
            messagebox.showinfo("Сохранено", f"График сохранён как {filepath}")

    def save_params_csv(self):
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not filepath:
            return
        rec = {
            **self.model_args,
            **self.scheme_args,
            'M': self.M,
            'h': self.h,
            'delta': self.delta,
            'max_err': self.max_err,
            'l2_err': self.l2_err
        }
        DelayPDESolver.save_all_results([rec], type(self.model), filepath)
        messagebox.showinfo("Готово", f"Параметры сохранены в {filepath}")

    def save_solution_csv(self):
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not filepath:
            return
        x = np.linspace(0, self.L, self.N)
        t = np.linspace(0, self.T, self.M)
        X, T_grid = np.meshgrid(x, t)
        Z = self.A

        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['x', 't', 'u'])
            for i in range(self.M):
                for j in range(self.N):
                    writer.writerow([X[i, j], T_grid[i, j], Z[i, j]])
        messagebox.showinfo("Готово", f"Координаты сохранены в {filepath}")

# ----------------------------------------------------------------------
# Окно перебора параметров
# ----------------------------------------------------------------------
class SweepWindow(tk.Toplevel):
    """Окно параметрического перебора."""
    def __init__(self, parent, model_cls, base_model_args, base_scheme_args):
        super().__init__(parent)
        self.title("Перебор параметров")
        self.geometry("1050x800")

        self.model_cls = model_cls
        self.base_model_args = base_model_args.copy()
        self.base_scheme_args = base_scheme_args.copy()

        # Если M не задано, ставим умолчание (хотя обычно приходит из полей)
        if 'M' not in self.base_scheme_args or self.base_scheme_args['M'] is None:
            self.base_scheme_args['M'] = DEFAULT_M

        # Полный список параметров с именами, категориями и значениями по умолчанию
        self.params_def = []
        self.model_param_set = set()
        self.scheme_param_set = set()
        for key, val in self.base_model_args.items():
            self.params_def.append((key, 'model', val))
            self.model_param_set.add(key)
        for key, val in self.base_scheme_args.items():
            self.params_def.append((key, 'scheme', val))
            self.scheme_param_set.add(key)

        # Блок с уравнением
        desc_frame = ttk.LabelFrame(self, text="Уравнение", padding=5)
        desc_frame.pack(fill=tk.X, padx=5, pady=(5, 0))
        desc_text = self.model_cls.description() if hasattr(self.model_cls, 'description') else "Уравнение не задано"
        ttk.Label(desc_frame, text=desc_text, font=('', 9)).pack(anchor=tk.W)

        # Основной контейнер с прокруткой
        outer_frame = ttk.Frame(self)
        outer_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        canvas = tk.Canvas(outer_frame)
        scrollbar = ttk.Scrollbar(outer_frame, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)

        self.scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Заголовки столбцов
        ttk.Label(self.scrollable_frame, text="Параметр", font=('', 9, 'bold')).grid(row=0, column=0, padx=5, pady=2, sticky="w")
        ttk.Label(self.scrollable_frame, text="Тип", font=('', 9, 'bold')).grid(row=0, column=1, padx=5, pady=2)
        ttk.Label(self.scrollable_frame, text="Значения", font=('', 9, 'bold')).grid(row=0, column=2, padx=5, pady=2, columnspan=3)

        # Хранилище данных для каждой строки
        self.param_rows = []
        for i, (name, category, default_val) in enumerate(self.params_def):
            self._create_param_row(i+1, name, category, default_val)

        # Таблица результатов
        table_frame = ttk.LabelFrame(self, text="Результаты")
        table_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.tree = ttk.Treeview(table_frame, show='headings')
        self.tree.pack(fill=tk.BOTH, expand=True)

        scroll_y = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scroll_y.set)

        # Панель управления
        ctrl_frame = ttk.Frame(self)
        ctrl_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(ctrl_frame, text="Запустить перебор", command=self.run_sweep).pack(side=tk.LEFT, padx=5)

        self.progress = ttk.Progressbar(ctrl_frame, mode='determinate', maximum=100, value=0)
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(20, 5))

        self.progress_label = ttk.Label(ctrl_frame, text="0 / 0", width=12)
        self.progress_label.pack(side=tk.LEFT, padx=5)

        self.stop_requested = False
        self.sweep_running = False

        self.stop_btn = ttk.Button(ctrl_frame, text="Остановить", command=self.stop_sweep, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        ttk.Button(ctrl_frame, text="Сохранить таблицу (CSV)", command=self.save_table).pack(side=tk.LEFT, padx=5)

        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        if self.sweep_running:
            if messagebox.askyesno("Подтверждение", "Идёт перебор. Закрыть окно перебора?"):
                self.stop_requested = True
                self.destroy()
        else:
            self.destroy()

    def _create_param_row(self, row_idx, name, category, default_val):
        lbl = ttk.Label(self.scrollable_frame, text=name)
        lbl.grid(row=row_idx, column=0, padx=5, pady=2, sticky="w")

        type_var = tk.StringVar(value="fixed")
        type_menu = ttk.OptionMenu(self.scrollable_frame, type_var, "fixed",
                                   "fixed", "range", "list",
                                   command=lambda val, r=row_idx: self._update_param_fields(r))
        type_menu.grid(row=row_idx, column=1, padx=5, pady=2)

        fields_frame = ttk.Frame(self.scrollable_frame)
        fields_frame.grid(row=row_idx, column=2, columnspan=3, sticky="ew", padx=5, pady=2)

        row_data = {
            'name': name,
            'category': category,
            'default_val': default_val,
            'type_var': type_var,
            'fields_frame': fields_frame,
            'entries': {},
        }
        self.param_rows.append(row_data)
        self._update_param_fields(row_idx)

    def _update_param_fields(self, row_idx):
        row = self.param_rows[row_idx - 1]
        frame = row['fields_frame']
        for widget in frame.winfo_children():
            widget.destroy()
        entries = {}
        typ = row['type_var'].get()
        default_val = row['default_val']

        if typ == "fixed":
            ttk.Label(frame, text="Значение:").pack(side=tk.LEFT, padx=2)
            var = tk.StringVar(value=str(default_val))
            entry = ttk.Entry(frame, textvariable=var, width=15)
            entry.pack(side=tk.LEFT, padx=2)
            entries['value'] = var
        elif typ == "range":
            ttk.Label(frame, text="Начало:").pack(side=tk.LEFT, padx=2)
            var_start = tk.StringVar(value=str(default_val))
            ttk.Entry(frame, textvariable=var_start, width=10).pack(side=tk.LEFT, padx=2)
            entries['start'] = var_start

            ttk.Label(frame, text="Конец:").pack(side=tk.LEFT, padx=2)
            var_end = tk.StringVar(value=str(default_val))
            ttk.Entry(frame, textvariable=var_end, width=10).pack(side=tk.LEFT, padx=2)
            entries['end'] = var_end

            ttk.Label(frame, text="Шагов:").pack(side=tk.LEFT, padx=2)
            var_steps = tk.StringVar(value="3")
            ttk.Entry(frame, textvariable=var_steps, width=5).pack(side=tk.LEFT, padx=2)
            entries['steps'] = var_steps
        elif typ == "list":
            ttk.Label(frame, text="Список:").pack(side=tk.LEFT, padx=2)
            var_list = tk.StringVar(value=str(default_val))
            ttk.Entry(frame, textvariable=var_list, width=20).pack(side=tk.LEFT, padx=2)
            entries['list'] = var_list

        row['entries'] = entries

    def generate_combinations(self):
        sweep = []
        for row in self.param_rows:
            name = row['name']
            typ = row['type_var'].get()
            entries = row['entries']
            try:
                if typ == "fixed":
                    val = float(entries['value'].get())
                    sweep.append({name: [val]})
                elif typ == "range":
                    start = float(entries['start'].get())
                    end = float(entries['end'].get())
                    num = int(float(entries['steps'].get()))
                    if num < 2:
                        raise ValueError("Число шагов должно быть >= 2")
                    vals = [round(v, 10) for v in np.linspace(start, end, num).tolist()]
                    sweep.append({name: vals})
                elif typ == "list":
                    text = entries['list'].get()
                    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
                    if not vals:
                        raise ValueError("Список пуст")
                    sweep.append({name: vals})
            except ValueError as e:
                messagebox.showerror("Ошибка", f"Некорректные данные для параметра '{name}': {e}")
                return []

        base_mod = dict(self.base_model_args)
        base_sch = dict(self.base_scheme_args)

        from itertools import product
        keys = [list(d.keys())[0] for d in sweep]
        value_lists = [list(d.values())[0] for d in sweep]
        combos = []
        for values in product(*value_lists):
            mod = base_mod.copy()
            sch = base_sch.copy()
            for k, v in zip(keys, values):
                if k in self.model_param_set:
                    mod[k] = v
                else:
                    sch[k] = v
            combos.append((mod, sch))
        return combos

    def run_sweep(self):
        combos = self.generate_combinations()
        if not combos:
            return

        self.stop_requested = False
        self.sweep_running = True
        self.stop_btn['state'] = tk.NORMAL
        # опционально деактивировать кнопку "Запустить перебор"
        # self.children['!button']['state'] = tk.DISABLED   # но проще оставить
        self.tree.delete(*self.tree.get_children())

        all_cols = [p[0] for p in self.params_def]
        cols = list(dict.fromkeys(all_cols))  # сохраняет порядок, убирает дубликаты
        cols += ['max_err', 'l2_err', 'M/N', 'h/delta']
        self.tree['columns'] = cols
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, minwidth=70, width=80, stretch=True)
        self.tree.delete(*self.tree.get_children())

        total = len(combos)
        self.progress['maximum'] = total
        self.progress['value'] = 0
        self.progress_label['text'] = f"0 / {total}"

        threading.Thread(target=self._sweep_thread, args=(combos, cols, total), daemon=True).start()

    def _build_result_row(self, model_args, scheme_args, N, M, h, delta, max_err, l2_err, cols):
        row = []
        for c in cols:
            if c in model_args:
                row.append(model_args[c])
            elif c in scheme_args:
                if c in ('N', 'M'):
                    row.append(int(scheme_args[c]))
                else:
                    row.append(scheme_args[c])
            elif c == 'max_err':
                row.append(f"{max_err:.6f}")
            elif c == 'l2_err':
                row.append(f"{l2_err:.6f}")
            elif c == 'M/N':
                row.append(f"{M/N:.4f}" if N != 0 else "")
            elif c == 'h/delta':
                row.append(f"{h/delta:.4f}" if delta != 0 else "")
            else:
                row.append("")
        return row

    def _sweep_thread(self, combos, cols, total):
        try:
            for i, (model_args, scheme_args) in enumerate(combos):
                if self.stop_requested:
                    self.after(0, lambda: messagebox.showinfo("Остановлено",
                                                              f"Перебор остановлен. Выполнено {i} из {total}."))
                    break
                model = self.model_cls(**model_args)
                L = scheme_args['L']
                T = scheme_args['T']
                s = scheme_args['s']
                N = scheme_args['N']
                M = scheme_args['M']
                N = int(N)
                M = int(M)

                solver = DelayPDESolver(model, s=s, L=L, T=T)
                A, h, delta = solver.solve(N, M, verbose=False)
                max_err, l2_err = solver.compute_error(A, h, delta, M, N)

                row = self._build_result_row(model_args, scheme_args, N, M, h, delta, max_err, l2_err, cols)
                self.after(0, self._add_result_row, row)
                self.after(0, self._update_progress, i + 1)
        except Exception as e:
            self.after(0, messagebox.showerror, "Ошибка перебора", str(e))
        finally:
            self.after(0, self._on_sweep_finished)

    def _on_sweep_finished(self):
        self.sweep_running = False
        self.stop_btn['state'] = tk.DISABLED
        self.progress.stop()

    def stop_sweep(self):
        self.stop_requested = True
        self.stop_btn['state'] = tk.DISABLED

    def _update_progress(self, value):
        self.progress['value'] = value
        total = self.progress['maximum']
        self.progress_label['text'] = f"{value} / {total}"

    def _add_result_row(self, row):
        self.tree.insert('', tk.END, values=row)

    def save_table(self):
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if not filepath:
            return
        columns = self.tree['columns']
        rows = [self.tree.item(child)['values'] for child in self.tree.get_children()]
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)
        messagebox.showinfo("Сохранено", f"Таблица сохранена в {filepath}")

# ----------------------------------------------------------------------
# Главное окно приложения
# ----------------------------------------------------------------------
class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Солитонный решатель")
        self.geometry("900x700")

        self.models = {
            "Sine-Gordon (кинк)": SineGordonKinkModel,
            "Phi-4 (кинк)": Phi4KinkModel,
            "Double Sine-Gordon": DoubleSineGordonKinkModel,
        }
        self.models_by_class = {cls.__name__: cls for cls in self.models.values()}
        self.current_model_cls = SineGordonKinkModel
        self.current_model_obj = None

        # Меню
        menubar = tk.Menu(self)
        self.config(menu=menubar)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Загрузить CSV...", command=self.load_csv)
        file_menu.add_command(label="Сохранить результат в CSV", command=self.save_single_result)
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.quit)
        menubar.add_cascade(label="Файл", menu=file_menu)

        # Верхняя панель
        top_frame = ttk.Frame(self, padding=5)
        top_frame.pack(fill=tk.X)
        ttk.Label(top_frame, text="Модель:").pack(side=tk.LEFT)
        self.model_var = tk.StringVar(value=list(self.models.keys())[0])
        model_cb = ttk.Combobox(top_frame, textvariable=self.model_var,
                                values=list(self.models.keys()), state="readonly")
        model_cb.pack(side=tk.LEFT, padx=5)
        model_cb.bind("<<ComboboxSelected>>", self.on_model_change)

        ttk.Button(top_frame, text="Загрузить CSV", command=self.load_csv).pack(side=tk.RIGHT, padx=5)

        # Блок с уравнением и аналитическим решением
        eq_frame = ttk.LabelFrame(self, text="Уравнение и решение", padding=5)
        eq_frame.pack(fill=tk.X, padx=5, pady=5)
        eq_text = self.current_model_cls.description()
        self.eq_label = ttk.Label(eq_frame, text=eq_text, font=('', 9))
        self.eq_label.pack(anchor=tk.W)

        if os.path.exists("formula.png"):
            try:
                img = tk.PhotoImage(file="formula.png")
                img_label = ttk.Label(eq_frame, image=img)
                img_label.image = img
                img_label.pack(anchor=tk.CENTER, pady=5)
            except Exception:
                pass

        # Параметры
        param_frame = ttk.Frame(self, padding=5)
        param_frame.pack(fill=tk.BOTH, expand=True)

        self.model_params = ModelParamsFrame(param_frame)
        self.model_params.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.scheme_params = SchemeParamsFrame(param_frame)
        self.scheme_params.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        self.model_params.configure(self.current_model_cls)

        # Нижняя панель
        bottom_frame = ttk.Frame(self, padding=5)
        bottom_frame.pack(fill=tk.X)
        ttk.Button(bottom_frame, text="Решить", command=self.solve).pack(side=tk.LEFT, padx=5)
        ttk.Button(bottom_frame, text="Перебор параметров...", command=self.open_sweep).pack(side=tk.LEFT, padx=5)
        self.progress = ttk.Progressbar(bottom_frame, mode='indeterminate')
        self.progress.pack(side=tk.LEFT, padx=20, fill=tk.X, expand=True)

        self.results_storage = []

        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        if messagebox.askyesno("Подтверждение", "Вы действительно хотите закрыть программу?"):
            self.destroy()

    def on_model_change(self, event=None):
        name = self.model_var.get()
        self.current_model_cls = self.models[name]
        self.model_params.configure(self.current_model_cls)
        if hasattr(self.current_model_cls, 'description'):
            self.eq_label.config(text=self.current_model_cls.description())

    def load_csv(self):
        filepath = filedialog.askopenfilename(
            title="Выберите CSV с параметрами",
            filetypes=[("CSV files", "*.csv")]
        )
        if not filepath:
            return
        dialog = CSVLoaderDialog(self, filepath)
        self.wait_window(dialog)
        if dialog.result:
            res = dialog.result
            # Определяем модель по сохранённому имени
            model_name = res.get('model', None)
            if model_name:
                for name, cls in self.models.items():
                    if cls.__name__ == model_name:
                        if self.current_model_cls != cls:
                            self.model_var.set(name)
                            self.on_model_change()   # здесь configure уже выполнится
                        break
            else:
                # Не указана модель – убедимся, что поля текущей модели есть
                self.model_params.configure(self.current_model_cls)

            # Заполняем параметры модели динамически
            param_info = self.current_model_cls.param_info()
            model_dict = {}
            for name, default, _ in param_info:
                val_str = res.get(name, str(default))
                try:
                    val = float(val_str)
                except (ValueError, TypeError):
                    val = default
                model_dict[name] = val
            self.model_params.set_values(**model_dict)

            # Параметры схемы
            try:
                N_val = int(float(res.get('N', str(DEFAULT_N))))
            except (ValueError, TypeError):
                N_val = DEFAULT_N

            M_str = str(res.get('M', '')).strip()
            M_val = None
            if M_str:
                try:
                    M_val = int(float(M_str))
                except (ValueError, TypeError):
                    pass

            self.scheme_params.set_values(
                s=float(res.get('s', DEFAULT_S)),
                L=float(res.get('L', DEFAULT_L)),
                T=float(res.get('T', DEFAULT_T)),
                N=N_val
            )
            if M_val is not None:
                self.scheme_params.entries['M'].set(str(M_val))
            else:
                self.scheme_params.entries['M'].set('')

    def save_single_result(self):
        if not self.results_storage:
            messagebox.showinfo("Нет данных", "Сначала выполните расчёт.")
            return
        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if filepath:
            DelayPDESolver.save_all_results(self.results_storage, self.current_model_cls, filepath)

    def solve(self):
        try:
            model_args = self.model_params.get_values()
            scheme_args = self.scheme_params.get_values()
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", f"Некорректные данные:\n{e}")
            return

        model = self.current_model_cls(**model_args)
        self.current_model_obj = model
        s = scheme_args['s']
        L = scheme_args['L']
        T = scheme_args['T']
        N = scheme_args['N']
        M = scheme_args.get('M')

        if M is None:
            M = compute_M(N, L, T, model.a, s)

        solver = DelayPDESolver(model, s=s, L=L, T=T)
        self.progress.start()
        threading.Thread(target=self._solve_thread, args=(solver, N, M, model_args, scheme_args), daemon=True).start()

    def _solve_thread(self, solver, N, M, model_args, scheme_args):
        try:
            A, h, delta = solver.solve(N, M, verbose=False)
            max_err, l2_err = solver.compute_error(A, h, delta, M, N)
            L = solver.L
            T = solver.T

            rec = {
                **model_args,
                **scheme_args,
                'M': M,
                'h': h,
                'delta': delta,
                'max_err': max_err,
                'l2_err': l2_err
            }
            self.results_storage.append(rec)
            self.after(0, self._on_solve_success, A, h, delta, M, N, max_err, l2_err,
                       L, T, model_args, scheme_args)
        except Exception as e:
            self.after(0, messagebox.showerror, "Ошибка расчёта", str(e))
        finally:
            self.after(0, self.progress.stop)

    def _on_solve_success(self, A, h, delta, M, N, max_err, l2_err, L, T, model_args, scheme_args):
        PlotWindow(self, A, h, delta, M, N, self.current_model_obj, L, T,
                   model_args, scheme_args, max_err, l2_err)

    def open_sweep(self):
        try:
            model_args = self.model_params.get_values()
            scheme_args = self.scheme_params.get_values()
        except ValueError as e:
            messagebox.showerror("Ошибка", f"Некорректные параметры: {e}")
            return
        SweepWindow(self, self.current_model_cls, model_args, scheme_args)

if __name__ == "__main__":
    app = Application()
    app.mainloop()