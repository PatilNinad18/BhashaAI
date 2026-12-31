"""Local Tkinter workspace for bilingual review batches."""

import argparse
import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from .dataset_review import CHECKS, ERROR_CATEGORIES
from .review_dashboard import ROOTS, next_batch, progress, reconcile_legacy, scan
from .review_session import DECISIONS, ReviewSession

FILTERS = ("All records", "Pending", "Reconciliation holds", "Completed", "Suggested edits", "Rejected", "Quality flags")
TITLE = "BhashaAI bilingual review"
MODE_CHECKS = {
    "translate": ("Full meaning", "No added or lost facts", "Entities", "Amounts and units",
                  "Dates and limits", "Natural Hindi", "Tone and intent", "Privacy"),
    "simplify": ("All material meaning", "Conditions kept", "Entities", "Amounts and units",
                 "Dates and limits", "Everyday Hindi", "Clear short phrasing", "Privacy"),
    "explain": ("Grounded meaning", "No unsupported advice", "Entities", "Amounts and units",
                "Deadlines and actions", "Natural Hindi", "Missing details handled", "Privacy"),
}


def _label(value: str) -> str:
    return value.replace("_", " ").capitalize()


def _work_area(window):
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MonitorInfo(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("monitor", wintypes.RECT),
                        ("work", wintypes.RECT), ("flags", wintypes.DWORD)]

        monitor_from_window = ctypes.windll.user32.MonitorFromWindow
        monitor_from_window.argtypes = (wintypes.HWND, wintypes.DWORD)
        monitor_from_window.restype = wintypes.HANDLE
        get_monitor_info = ctypes.windll.user32.GetMonitorInfoW
        get_monitor_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(MonitorInfo))
        get_monitor_info.restype = wintypes.BOOL
        monitor = monitor_from_window(window.winfo_id(), 2)  # MONITOR_DEFAULTTONEAREST
        info = MonitorInfo(size=ctypes.sizeof(MonitorInfo))
        if monitor and get_monitor_info(monitor, ctypes.byref(info)):
            return info.work.left, info.work.top, info.work.right, info.work.bottom

    return 0, 0, window.winfo_screenwidth(), window.winfo_screenheight()


def _size_review_window(window):
    anchor = window.master if isinstance(window, tk.Toplevel) else window
    left, top, right, bottom = _work_area(anchor)
    scale = window.winfo_fpixels("1i") / 96
    # Leave room for the title bar and resize borders outside the Tk client area.
    available_width = max(1, right - left - round(24 * scale))
    available_height = max(1, bottom - top - round(56 * scale))
    width = min(round(1200 * scale), available_width)
    height = min(round(820 * scale), available_height)
    x = left + (right - left - width) // 2
    y = top + (available_height - height) // 2 + round(6 * scale)
    window.resizable(True, True)
    window.minsize(min(width, round(510 * scale)), min(height, round(310 * scale)))
    window.geometry(f"{width}x{height}+{x}+{y}")


def _wrap_controls(widgets, width, first_column=0):
    row, column, used = 0, first_column, 0
    for widget in widgets:
        size = widget.winfo_reqwidth() + 8
        if used and used + size > width:
            row, column, used = row + 1, first_column, 0
        widget.grid(row=row, column=column, sticky="w", padx=(0, 8), pady=1)
        column += 1
        used += size


class Reviewer:
    def __init__(self, root: tk.Tk | tk.Toplevel, session: ReviewSession, alias_path: Path | None = None) -> None:
        self.root, self.session = root, session
        self.current = None
        self.visible_ids = []
        self.baseline = None
        self.alias_path = alias_path
        self.last_reviewer = (
            alias_path.read_text(encoding="utf-8").strip() if alias_path and alias_path.is_file() else ""
        )
        self.remember_alias = tk.BooleanVar(value=bool(self.last_reviewer))
        self.filter = tk.StringVar(value="Pending")
        self.mode = tk.StringVar()
        self.domain = tk.StringVar()
        self.decision = tk.StringVar()
        self.reviewer = tk.StringVar()
        self.status = tk.StringVar()
        self.progress = tk.StringVar()
        self.checks = {key: tk.BooleanVar() for key in CHECKS}
        self.notes = tk.StringVar()
        self.record_title = tk.StringVar()
        self.ai_title = tk.StringVar()

        root.title(TITLE)
        _size_review_window(root)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        header = ttk.Frame(root, padding=(12, 6))
        header.grid(sticky="ew")
        ttk.Label(header, text=TITLE, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        progress = ttk.Label(header, textvariable=self.progress)
        progress.pack(fill="x")
        header.bind("<Configure>", lambda event: progress.configure(wraplength=max(1, event.width - 24)))

        main = ttk.Panedwindow(root, orient="horizontal")
        main.grid(row=1, column=0, sticky="nsew", padx=12)
        sidebar = ttk.Frame(main, padding=(4, 4, 8, 4))
        sidebar.columnconfigure(0, weight=1)
        main.add(sidebar, weight=0)
        selector = ttk.Combobox(sidebar, values=FILTERS, textvariable=self.filter, state="readonly", width=20)
        selector.grid(sticky="ew", pady=(0, 6))
        selector.bind("<<ComboboxSelected>>", self._change_filter)
        self.active_filters = (self.filter.get(), "", "")
        for index, (field, variable) in enumerate((("mode", self.mode), ("domain", self.domain)), 1):
            values = sorted({row[field] for row in self.session.records.values() if row.get(field)})
            box = ttk.Combobox(sidebar, values=("", *values), textvariable=variable, state="readonly", width=20)
            ttk.Label(sidebar, text=f"{_label(field)} filter (blank for all)").grid(
                row=index * 2 - 1, sticky="w",
            )
            box.grid(row=index * 2, sticky="ew", pady=(0, 6))
            box.bind("<<ComboboxSelected>>", self._change_filter)
        sidebar.rowconfigure(5, weight=1)
        self.listbox = tk.Listbox(sidebar, width=24, height=1, exportselection=False)
        self.listbox.grid(row=5, sticky="nsew")
        list_scroll = ttk.Scrollbar(sidebar, command=self.listbox.yview)
        list_scroll.grid(row=5, column=1, sticky="ns")
        self.listbox.configure(yscrollcommand=list_scroll.set)
        self.listbox.bind("<<ListboxSelect>>", self._select)

        viewport_frame = ttk.Frame(main)
        main.add(viewport_frame, weight=1)
        viewport_frame.columnconfigure(0, weight=1)
        viewport_frame.rowconfigure(0, weight=1)
        self.viewport = tk.Canvas(viewport_frame, width=1, height=1, highlightthickness=0, borderwidth=0,
                                  background=ttk.Style(root).lookup("TFrame", "background"),
                                  yscrollincrement=root.winfo_pixels("0.16i"))
        self.viewport.grid(sticky="nsew")
        viewport_scroll = ttk.Scrollbar(viewport_frame, orient="vertical", command=self.viewport.yview)
        viewport_scroll.grid(row=0, column=1, sticky="ns")
        self.viewport.configure(yscrollcommand=viewport_scroll.set)
        work = ttk.Frame(self.viewport, padding=(8, 4, 4, 4))
        self.work = work
        self.work_item = self.viewport.create_window(0, 0, anchor="nw", window=work)
        self.layout_job = None
        for column in (0, 1):
            work.columnconfigure(column, weight=1, uniform="pairs")
        for row in (1, 3, 5):
            work.rowconfigure(row, weight=1)
        self.record_heading = ttk.Label(work, textvariable=self.record_title)
        self.record_heading.grid(columnspan=2, sticky="w")
        self.source = self._text_panel(work, 1, 0, "English source")
        self.target = self._text_panel(work, 1, 1, "Original Hindi")
        ttk.Label(work, textvariable=self.ai_title, font=("Segoe UI", 10, "bold")).grid(
            row=2, columnspan=2, sticky="w", pady=(8, 0)
        )
        self.suggestion = self._text_panel(work, 3, 0, "AI suggested Hindi")
        self.ai_notes = self._text_panel(work, 3, 1, "AI review notes")

        actions = ttk.Frame(work)
        actions.grid(row=4, columnspan=2, sticky="ew", pady=(8, 2))
        action_widgets = [ttk.Label(actions, text="Human decision")]
        self.radios = {}
        for value in DECISIONS:
            button = ttk.Radiobutton(actions, text=_label(value), variable=self.decision, value=value)
            action_widgets.append(button)
            self.radios[value] = button
        self.copy_button = ttk.Button(actions, text="Copy suggested Hindi into edit", command=self._copy_suggestion)
        action_widgets.append(self.copy_button)
        self.correction = self._text_panel(work, 5, 0, "Corrected Hindi (for Edit)", editable=True)
        categories = ttk.LabelFrame(work, text="Human error categories", padding=4)
        categories.grid(row=5, column=1, sticky="nsew", padx=3)
        categories.rowconfigure(0, weight=1)
        categories.columnconfigure(0, weight=1)
        self.categories = tk.Listbox(categories, selectmode="multiple", exportselection=False, height=4)
        for key in ERROR_CATEGORIES:
            self.categories.insert("end", _label(key))
        self.categories.grid(sticky="nsew")
        category_scroll = ttk.Scrollbar(categories, command=self.categories.yview)
        category_scroll.grid(row=0, column=1, sticky="ns")
        self.categories.configure(yscrollcommand=category_scroll.set)

        checks = ttk.LabelFrame(work, text="Human checks (required for Accept or Edit)", padding=4)
        checks.grid(row=6, columnspan=2, sticky="ew", pady=5)
        self.check_buttons = {}
        for key in CHECKS:
            button = ttk.Checkbutton(checks, text=_label(key), variable=self.checks[key])
            self.check_buttons[key] = button
        confirm = ttk.Button(checks, text="Confirm all eight", command=self._confirm_checks)

        details = ttk.Frame(work)
        details.grid(row=7, columnspan=2, sticky="ew")
        details.columnconfigure(0, weight=1)
        ttk.Label(details, text="Reviewer alias").grid(row=0, column=0, sticky="w")
        alias = ttk.Frame(details)
        alias.grid(row=1, column=0, sticky="ew")
        alias_widgets = [ttk.Entry(alias, textvariable=self.reviewer, width=22),
                         ttk.Button(alias, text="Use last alias", command=self._use_last_alias)]
        if alias_path is not None:
            alias_widgets.append(ttk.Checkbutton(alias, text="Remember alias", variable=self.remember_alias))
        ttk.Label(details, text="Human notes").grid(row=2, column=0, sticky="w")
        self.notes_entry = ttk.Entry(details, textvariable=self.notes)
        self.notes_entry.grid(row=3, column=0, sticky="ew")

        self.flow_groups = ((action_widgets, 0), ([*self.check_buttons.values(), confirm], 8), (alias_widgets, 0))
        for widget in (self.viewport, work, self.record_heading, actions, checks, alias):
            widget.bind("<Configure>", self._schedule_layout)
        # Preserve native wheel scrolling inside text/list widgets until they reach an edge.
        widgets = [self.viewport]
        x11 = root.tk.call("tk", "windowingsystem") == "x11"
        while widgets:
            widget = widgets.pop()
            widgets.extend(widget.winfo_children())
            widget.bind("<MouseWheel>", self._scroll_review)
            if x11:
                widget.bind("<Button-4>", self._scroll_review)
                widget.bind("<Button-5>", self._scroll_review)
        root.bind("<FocusIn>", self._reveal_focus, add=True)
        root.bind("<Destroy>", self._cancel_layout, add=True)

        footer = ttk.Frame(root, padding=(12, 6))
        footer.grid(row=2, sticky="ew")
        status_area = ttk.Frame(footer, height=root.winfo_pixels("0.40i"))
        status_area.pack(fill="x")
        status_area.pack_propagate(False)
        status_label = ttk.Label(status_area, textvariable=self.status, anchor="w")
        status_label.pack(fill="both", expand=True)
        status_area.bind("<Configure>", lambda event: status_label.configure(wraplength=max(1, event.width)))
        buttons = ttk.Frame(footer)
        buttons.pack(fill="x")
        buttons.columnconfigure(0, weight=1)
        save = ttk.Button(buttons, text="Save", command=lambda: self._save(advance=False))
        save_next = ttk.Button(buttons, text="Save & next", command=self._save)
        self.export_button = ttk.Button(buttons, text="Export completed decisions", command=self._export)
        controls = (save, save_next, self.export_button)
        _wrap_controls(controls, float("inf"), first_column=1)
        buttons.bind("<Configure>", lambda event: _wrap_controls(controls, event.width, first_column=1))
        for key, action in (
            ("<Control-Shift-A>", lambda: self._choose("accept")),
            ("<Control-Shift-E>", lambda: self._choose("edit")),
            ("<Control-Shift-R>", lambda: self._choose("reject")),
            ("<Control-s>", lambda: self._save(advance=False)),
            ("<Control-Return>", self._save),
            ("<Control-Down>", self._next),
        ):
            root.bind(key, lambda _event, callback=action: self._shortcut(callback))
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._refresh()

    def _schedule_layout(self, _event=None):
        if self.layout_job is None:
            self.layout_job = self.root.after_idle(self._layout_work)

    def _cancel_layout(self, event):
        if event.widget == self.root and self.layout_job is not None:
            self.root.after_cancel(self.layout_job)
            self.layout_job = None

    def _layout_work(self):
        self.layout_job = None
        width, height = self.viewport.winfo_width(), self.viewport.winfo_height()
        if width <= 1:
            return
        self.record_heading.configure(wraplength=max(1, width - 12))
        for widgets, padding in self.flow_groups:
            _wrap_controls(widgets, width - 12 - padding)
        height = max(height, self.work.winfo_reqheight())
        self.viewport.itemconfigure(self.work_item, width=width, height=height)
        self.viewport.configure(scrollregion=(0, 0, width, height))

    def _scroll_review(self, event):
        if event.num == 4 or event.delta > 0:
            direction = -1
        elif event.num == 5 or event.delta < 0:
            direction = 1
        else:
            return None
        if isinstance(event.widget, (tk.Text, tk.Listbox)):
            first, last = event.widget.yview()
            if (direction < 0 and first > 0) or (direction > 0 and last < 1):
                return None
        self.viewport.yview_scroll(direction * max(1, abs(event.delta) // 120) * 3, "units")
        return "break"

    def _reveal_focus(self, event):
        widget = event.widget
        ancestor = widget
        while ancestor not in (None, self.work):
            ancestor = ancestor.master
        if ancestor is None:
            return
        top = widget.winfo_rooty() - self.work.winfo_rooty()
        start = self.viewport.canvasy(0)
        height = self.viewport.winfo_height()
        if top < start:
            self.viewport.yview_moveto(top / self.work.winfo_height())
        elif top + widget.winfo_height() > start + height:
            offset = min(top, top + widget.winfo_height() - height)
            self.viewport.yview_moveto((offset + 16) / self.work.winfo_height())

    def _text_panel(self, parent, row, column, title, editable=False):
        panel = ttk.LabelFrame(parent, text=title, padding=4)
        panel.grid(row=row, column=column, sticky="nsew", padx=3, pady=2)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)
        field = tk.Text(panel, width=1, height=4, wrap="word", font=("Nirmala UI", 11),
                        undo=editable, takefocus=True)
        field.grid(sticky="nsew")
        scroll = ttk.Scrollbar(panel, command=field.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        field.configure(yscrollcommand=scroll.set)
        if not editable:
            field.configure(state="disabled")
        return field

    @staticmethod
    def _set_text(field, value, editable=False):
        field.configure(state="normal")
        field.delete("1.0", "end")
        field.insert("1.0", value)
        field.edit_reset()
        if not editable:
            field.configure(state="disabled")

    def _form(self):
        return {
            "id": self.current, "reviewer": self.reviewer.get() or None,
            "decision": self.decision.get() or None,
            "error_categories": [ERROR_CATEGORIES[i] for i in self.categories.curselection()],
            "checks": {key: value.get() or None for key, value in self.checks.items()},
            "notes": self.notes.get() or None,
            "corrected_target_hi": self.correction.get("1.0", "end-1c") or None,
        }

    def _can_leave(self):
        return self.current is None or self._form() == self.baseline or messagebox.askokcancel(
            TITLE, "Discard the unsaved changes to this record?", parent=self.root
        )

    def _change_filter(self, _event):
        if self._can_leave():
            self.active_filters = (self.filter.get(), self.mode.get(), self.domain.get())
            self._refresh(self.current)
        else:
            for variable, value in zip((self.filter, self.mode, self.domain), self.active_filters):
                variable.set(value)

    def _select(self, _event):
        selection = self.listbox.curselection()
        if selection:
            key = self.visible_ids[selection[0]]
            if key != self.current:
                if self._can_leave():
                    self._load(key)
                else:
                    self._mark(self.current)

    def _mark(self, key):
        self.listbox.selection_clear(0, "end")
        if key in self.visible_ids:
            index = self.visible_ids.index(key)
            self.listbox.selection_set(index)
            self.listbox.see(index)

    def _refresh(self, preferred=None):
        self.visible_ids = self.session.filtered_ids(*self.active_filters)
        conflicts = self.session.unresolved_conflicts()
        if self.active_filters[0] == "Pending" and conflicts:
            self.visible_ids.sort(key=lambda key: key not in conflicts)
        self.listbox.delete(0, "end")
        for key in self.visible_ids:
            status = "review again" if key in conflicts else self.session.decisions.get(key, {}).get("decision", "pending")
            self.listbox.insert("end", f"{key}  ·  {status}")
        key = preferred if preferred in self.visible_ids else next(iter(self.visible_ids), None)
        self._mark(key)
        self._load(key)
        self._update_counts()

    def _update_counts(self):
        counts = self.session.counts()
        self.progress.set("   ·   ".join([
            f"Saved {len(self.session.decisions)}/{len(self.session.records)}",
            *(f"{_label(key)} {counts[key]}" for key in ("pending", *DECISIONS)),
        ]))
        blocked = counts["pending"] or self.session.unresolved_conflicts() or self.session.output_path.exists()
        self.export_button.configure(state="disabled" if blocked else "normal")

    def _load(self, key):
        self.current = key
        self.viewport.yview_moveto(0)
        row = self.session.records.get(key, {})
        saved = self.session.decisions.get(key, {})
        forced = row.get("required_decision") == "quarantine"
        conflict = key in self.session.unresolved_conflicts()
        flags = ", ".join(_label(flag) for flag in row.get("review_flags", []))
        privacy = ", ".join(_label(flag) for flag in row.get("privacy_categories", []))
        self.record_title.set(" · ".join(
            part for part in (key, row.get("mode"), row.get("domain"), flags, privacy) if part
        ) or "No records in this filter")
        self.ai_title.set(
            "AI audit · Evaluate the Hindi shown above" if row.get("is_ai_audit") else
            f"AI suggestion · {_label(row['suggested_decision'])}"
            if row.get("suggested_decision") else "No AI suggestion"
        )
        self._set_text(self.source, "Withheld" if forced else row.get("source_en", ""))
        self.target.master.configure(text="Hindi to verify" if row.get("is_ai_audit") else "Original Hindi")
        self._set_text(self.target, "Withheld" if forced else row.get("target_hi", ""))
        self._set_text(self.suggestion, row.get("suggested_corrected_target_hi") or "")
        notes = row.get("ai_notes", "")
        facts = row.get("required_facts", [])
        self._set_text(self.ai_notes, notes + ("\n\nRequired facts\n" + "\n".join(facts) if facts else ""))
        editable = bool(row) and not forced and not self.session.output_path.exists()
        self._set_text(self.correction, saved.get("corrected_target_hi") or "", editable=editable)
        self.reviewer.set("" if conflict else saved.get("reviewer") or "")
        self.decision.set(saved.get("decision") or "")
        self.notes.set(saved.get("notes") or "")
        for name, variable in self.checks.items():
            variable.set(not conflict and saved.get("checks", {}).get(name) is True)
        mode_checks = MODE_CHECKS.get(row.get("mode"), tuple(_label(item) for item in CHECKS))
        for name, label in zip(CHECKS, mode_checks):
            self.check_buttons[name].configure(text=label, state="normal" if row and not forced else "disabled")
        self._schedule_layout()
        self.categories.selection_clear(0, "end")
        for category in saved.get("error_categories", []):
            self.categories.selection_set(ERROR_CATEGORIES.index(category))
        for decision, button in self.radios.items():
            button.configure(state="normal" if row and (not forced or decision == "quarantine") else "disabled")
        self.copy_button.configure(state="normal" if editable and row.get("suggested_corrected_target_hi") else "disabled")
        self.baseline = self._form()
        if self.session.output_path.exists():
            self.status.set("Completed export is read-only.")
        elif conflict:
            self.status.set("Earlier and current decisions differ. Review this pair again and save your decision.")
        else:
            self.status.set("Choose Quarantine and save a human decision." if forced else "")

    def _copy_suggestion(self):
        correction = self.session.records[self.current]["suggested_corrected_target_hi"]
        if self.correction.get("1.0", "end-1c").strip() and not messagebox.askokcancel(
            TITLE, "Replace the current correction with the AI suggestion?", parent=self.root
        ):
            return
        self._set_text(self.correction, correction, editable=True)
        self.correction.focus_set()

    def _use_last_alias(self):
        if self.last_reviewer:
            self.reviewer.set(self.last_reviewer)
        else:
            self.status.set("Save a decision with a reviewer alias to use it again.")

    def _confirm_checks(self):
        if self.current and self.session.records[self.current]["required_decision"] is None:
            for check in self.checks.values():
                check.set(True)

    @staticmethod
    def _shortcut(callback):
        callback()
        return "break"

    def _choose(self, decision):
        if self.current and self.session.records[self.current]["required_decision"] is None:
            self.decision.set(decision)

    def _next(self):
        if self.current is None or not self._can_leave():
            return
        index = self.visible_ids.index(self.current) + 1
        if index < len(self.visible_ids):
            self._mark(self.visible_ids[index])
            self._load(self.visible_ids[index])

    def _save(self, advance=True):
        if self.current is None:
            return
        row = self._form()
        try:
            self.session.save(row)
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))
            return
        self.last_reviewer = row["reviewer"]
        alias_warning = ""
        if self.alias_path is not None:
            try:
                if self.remember_alias.get():
                    self.alias_path.write_text(self.last_reviewer, encoding="utf-8")
                else:
                    self.alias_path.unlink(missing_ok=True)
            except OSError:
                alias_warning = " Could not update the alias preference."
        key = self.current
        remaining = self.session.filtered_ids(*self.active_filters)
        after = self.visible_ids[self.visible_ids.index(key) + 1:]
        preferred = next((candidate for candidate in after if candidate in remaining), None)
        if advance:
            self._refresh(preferred or (key if key in remaining else None))
        else:
            # Keep the saved record visible even though it no longer matches Pending.
            index = self.visible_ids.index(key)
            self.listbox.delete(index)
            self.listbox.insert(index, f"{key}  ·  {row['decision']}")
            self._mark(key)
            self.baseline = self._form()
            self._update_counts()
        self.status.set(f"Saved human decision for {key}.{alias_warning}")

    def _export(self):
        if self.current is not None and self._form() != self.baseline:
            self.status.set("Save the current human decision before exporting.")
            return
        try:
            path = self.session.export()
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))
            return
        self.status.set(f"Exported {path.name}. Run the final review validator next.")

    def _close(self):
        if self._can_leave():
            self.root.destroy()


class Dashboard:
    def __init__(self, root: tk.Tk, data_root: Path, scope: str) -> None:
        self.root, self.data_root, self.scope = root, data_root, scope
        self.alias_path = data_root / "review" / ROOTS[scope] / ".reviewer-alias.txt"
        root.title(f"BhashaAI {scope} review dashboard")
        root.geometry("1040x640")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        ttk.Label(root, padding=12, text=f"{scope.title()} review", font=("Segoe UI", 16, "bold")).grid(sticky="w")
        self.summary = tk.StringVar()
        ttk.Label(root, textvariable=self.summary, padding=(12, 0, 12, 8), wraplength=995).grid(row=1, sticky="ew")
        body = ttk.Frame(root, padding=(12, 0))
        body.grid(row=2, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(body, columns=("batch", "status", "saved", "total"), show="headings",
                                  selectmode="browse")
        for key, width in (("batch", 360), ("status", 175), ("saved", 95), ("total", 95)):
            self.table.heading(key, text=_label(key))
            self.table.column(key, width=width, stretch=key == "batch")
        self.table.grid(sticky="nsew")
        scroll = ttk.Scrollbar(body, command=self.table.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind("<Double-1>", lambda _event: self._open_selected())
        controls = ttk.Frame(root, padding=12)
        controls.grid(row=3, sticky="ew")
        self.next_button = ttk.Button(controls, text="Open next unfinished", command=self._open_next)
        self.next_button.pack(side="left")
        ttk.Button(controls, text="Open selected", command=self._open_selected).pack(side="left", padx=8)
        ttk.Button(controls, text="Refresh progress", command=self._refresh).pack(side="right")
        self._refresh()

    def _refresh(self):
        try:
            self.batches = scan(self.data_root, self.scope)
            state = progress(self.data_root, self.scope, self.batches)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.batches = []
            self.table.delete(*self.table.get_children())
            self.next_button.configure(state="disabled")
            self.summary.set(f"Progress could not be verified. {exc}")
            return
        self.table.delete(*self.table.get_children())
        for index, batch in enumerate(self.batches):
            self.table.insert("", "end", iid=str(index), values=(
                f"{batch.path.parent.name}/{batch.path.name}", batch.status,
                len(batch.session.decisions), len(batch.candidates),
            ))
        next_item = next_batch(self.batches)
        self.next_button.configure(state="normal" if next_item else "disabled")
        if next_item:
            entry = str(self.batches.index(next_item))
            self.table.selection_set(entry)
            self.table.see(entry)
        counts = state["saved_decisions"]
        message = [
            f"{state['batches']} batches · {state['pending_records']} candidates without a saved decision · "
            + " · ".join(f"{_label(key)} {value}" for key, value in counts.items()),
            "Validated toward targets · " + " · ".join(
                f"{_label(key)} {value['validated']} ({value['remaining']} left)"
                for key, value in state["mode"].items()
            ),
        ]
        if state["translate_cohorts"]:
            message.append("Translate · " + " · ".join(
                f"{_label(key)} {value['validated']} ({value['remaining']} left)"
                for key, value in state["translate_cohorts"].items()
            ))
            message.append(
                f"{state['inherited_approvals']} inherited approvals · {state['eligibility_holds']} on hold"
                f" · {state['secondary_pending']} secondary decisions pending"
            )
            if state["reconciliation_holds"]:
                message.append(f"{state['reconciliation_holds']} conflicting decisions need another human review.")
        self.summary.set("\n".join(message))

    def _open_next(self):
        batch = next_batch(self.batches)
        if batch is not None:
            self._open(batch)

    def _open_selected(self):
        items = self.table.selection()
        if items:
            self._open(self.batches[int(items[0])])

    def _open(self, batch):
        try:
            session = ReviewSession(batch.path / "queue")
            editor = tk.Toplevel(self.root)
            Reviewer(editor, session, self.alias_path)
            # A normal toplevel keeps native maximize controls while the grab keeps the editor modal.
            editor.update_idletasks()
            editor.grab_set()
            self.root.wait_window(editor)
            self._refresh()
        except (OSError, KeyError, TypeError, ValueError) as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    locations = parser.add_mutually_exclusive_group(required=True)
    locations.add_argument("--review-dir", type=Path)
    locations.add_argument("--data-root", type=Path, help="BhashaAI dataset root for the review dashboard")
    parser.add_argument("--scope", choices=tuple(ROOTS), default="training")
    parser.add_argument("--reconcile-legacy", action="store_true", help="Import verified prior training decisions")
    parser.add_argument("--suggestions", type=Path, help="Optional exact-ID AI suggestion JSONL for this batch")
    parser.add_argument("--check-inputs", action="store_true", help="Verify files and print counts without a window")
    args = parser.parse_args(argv)
    try:
        if args.reconcile_legacy:
            if args.data_root is None or args.scope != "training":
                parser.error("--reconcile-legacy requires the training dashboard and --data-root")
            count, conflicts = reconcile_legacy(args.data_root)
            print(f"Carried forward {count} existing human decisions. Recorded {conflicts} reconciliation holds.")
            return 0
        if args.data_root:
            if args.suggestions:
                parser.error("--suggestions is supported with --review-dir")
            if args.check_inputs:
                print(json.dumps(progress(args.data_root, args.scope, scan(args.data_root, args.scope)), indent=2))
                return 0
            root = tk.Tk()
            Dashboard(root, args.data_root, args.scope)
            root.mainloop()
            return 0
        session = ReviewSession(args.review_dir, args.suggestions)
        if args.check_inputs:
            counts = session.counts()
            print(f"Matched {len(session.records)} IDs. Saved {len(session.decisions)} human decisions."
                  f" Pending {counts['pending']}.")
            return 0
        root = tk.Tk()
        Reviewer(root, session)
        root.mainloop()
    except (OSError, ValueError, KeyError, TypeError, tk.TclError) as exc:
        print(f"BhashaAI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
