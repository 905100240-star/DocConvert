"""Local Windows desktop entry point. No background services or network clients."""

import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from flowdoc.__main__ import convert
from flowdoc.quality import locate_office
from flowdoc.word_render import available as has_word


def available_path(folder, name, details):
    for index in range(10000):
        stem = name if index == 0 else f"{name} ({index})"
        out = folder / (stem + ".docx")
        if not out.exists() and not (details and out.with_suffix(".json").exists()):
            return out
    raise FileExistsError("无法分配输出文件名")


class Window:
    def __init__(self, root):
        self.root = root
        self.files = []
        self.busy = False
        self.events = queue.Queue()
        self.folder = tk.StringVar()
        self.details = tk.BooleanVar(value=False)
        self.unirec = tk.BooleanVar(value=False)
        self.paddle_vl = tk.BooleanVar(value=False)
        self.fit = tk.StringVar(value="none")
        root.title("FlowDoc 10.4  ·  PDF 转 Word")
        root.geometry("795x600")
        root.minsize(695, 540)
        root.configure(bg="#f4f6f8")
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            ".",
            font=("Microsoft YaHei UI", 10),
            background="#f4f6f8",
            foreground="#173247",
        )
        style.configure("TButton", padding=(13, 7), borderwidth=0, background="#dce6ed")
        style.map("TButton", background=[("active", "#ccdbe3")])
        style.configure("Convert.TButton", background="#006955", foreground="white")
        style.map(
            "Convert.TButton",
            background=[("disabled", "#718b88"), ("active", "#005342")],
        )
        style.configure(
            "Treeview",
            rowheight=30,
            background="white",
            fieldbackground="white",
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading", padding=(7, 5), background="#e2eaf0", borderwidth=0
        )
        f = ttk.Frame(root, padding=(26, 20))
        f.pack(fill="both", expand=True)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(2, weight=1)
        ttk.Label(f, text="PDF 转 Word", font=("Microsoft YaHei UI", 20, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            f,
            text="本机离线处理  ·  自动识别扫描文字、表格和公式",
            foreground="#486375",
        ).grid(row=1, column=0, sticky="w", pady=(4, 15))
        self.add = ttk.Button(f, text="选择 PDF…", command=self.pick)
        self.add.grid(row=0, column=1, rowspan=2, sticky="e")
        self.rows = ttk.Treeview(
            f, columns=("name", "status"), show="headings", height=6
        )
        self.rows.heading("name", text="文件", anchor="w")
        self.rows.heading("status", text="转换结果", anchor="w")
        self.rows.column("name", width=315, minwidth=140)
        self.rows.column("status", width=270, minwidth=180)
        self.rows.grid(row=2, column=0, columnspan=2, sticky="nsew")
        scroll = ttk.Scrollbar(f, orient="vertical", command=self.rows.yview)
        scroll.grid(row=2, column=2, sticky="ns")
        self.rows.configure(yscrollcommand=scroll.set)
        self.rows.bind("<Double-1>", self.inspect)
        self.logs = {}
        self.location = ttk.Label(
            f, text="默认保存到原文件所在目录，重名文件自动编号。"
        )
        self.location.grid(row=3, column=0, sticky="w")
        self.select = ttk.Button(f, text="输出目录…", command=self.choose)
        self.select.grid(row=3, column=1, sticky="e", pady=12)
        checks = ttk.Frame(f)
        checks.grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Label(checks, text="分页与扫描对齐").pack(side="left", padx=(0, 14))
        self.checks = []
        for value, label in [
            ("none", "不回渲"),
            ("lo", "LibreOffice"),
            ("word", "本机 Microsoft Word"),
        ]:
            radio = ttk.Radiobutton(checks, text=label, value=value, variable=self.fit)
            radio.pack(side="left", padx=(0, 14))
            self.checks.append(radio)
        try:
            locate_office()
            self.fit.set("lo")
        except FileNotFoundError:
            self.checks[1].configure(state="disabled")
        if not has_word():
            self.checks[2].configure(state="disabled")
        from flowdoc.unirec import FILES, MODEL_DIR

        extra = ttk.Checkbutton(f, text="UniRec 局部公式复识", variable=self.unirec)
        extra.grid(row=5, column=1, sticky="e")
        if not all((MODEL_DIR / name).is_file() for name in FILES):
            extra.configure(state="disabled")
        else:
            self.unirec.set(True)
        self.checks.append(extra)
        from flowdoc.paddle_vl import runtime_files

        vl = ttk.Checkbutton(
            f,
            text="PaddleOCR-VL-1.8 疑难公式复识（较慢，每页最多 4 处）",
            variable=self.paddle_vl,
        )
        vl.grid(row=6, column=0, columnspan=2, sticky="w")
        if self.unirec.get() and all(p.is_file() for p in runtime_files()):
            self.paddle_vl.set(True)

            def set_vl():
                if self.paddle_vl.get():
                    self.unirec.set(True)

            def set_unirec():
                if not self.unirec.get():
                    self.paddle_vl.set(False)

            extra.configure(command=set_unirec)
            vl.configure(command=set_vl)
        else:
            vl.configure(state="disabled")
        self.checks.append(vl)
        self.audit = ttk.Checkbutton(
            f, text="另存校对用 JSON（含原文、坐标和识别结果）", variable=self.details
        )
        self.audit.grid(row=5, column=0, columnspan=1, sticky="w", pady=6)
        self.info = ttk.Label(
            f,
            text="支持多选。扫描件、数字和复杂公式请对照原文复核。",
            foreground="#486375",
        )
        self.info.grid(row=7, column=0, sticky="w", pady=(12, 0))
        self.run = ttk.Button(
            f,
            text="开始转换",
            style="Convert.TButton",
            command=self.start,
            state="disabled",
        )
        self.run.grid(row=7, column=1, sticky="e", pady=(12, 0))
        root.after(120, self.poll)

    def inspect(self, event):
        key = self.rows.identify_row(event.y)
        if key in self.logs:
            messagebox.showinfo("转换详情", self.logs[key], parent=self.root)

    def close(self):
        if self.busy:
            messagebox.showinfo("正在转换", "请等待本批次完成后再关闭。")
        else:
            self.root.destroy()

    def pick(self):
        names = filedialog.askopenfilenames(
            title="选择一个或多个 PDF", filetypes=[("PDF 文档", "*.pdf")]
        )
        if not names:
            return
        self.files = [Path(n) for n in names]
        self.logs.clear()
        self.rows.delete(*self.rows.get_children())
        for i, path in enumerate(self.files):
            self.rows.insert("", "end", iid=str(i), values=(path.name, "等待转换"))
        self.run.configure(state="normal")
        self.info.configure(text=f"已选 {len(names)} 份 PDF。双击结果可查看详情。")

    def choose(self):
        value = filedialog.askdirectory(title="选择输出目录")
        if value:
            self.folder.set(value)
            self.location.configure(text=("…" if len(value) > 44 else "") + value[-44:])

    def start(self):
        self.busy = True
        self.controls = [
            w
            for w in [self.run, self.add, self.select, *self.checks, self.audit]
            if not w.instate(["disabled"])
        ]
        for w in self.controls:
            w.configure(state="disabled")
        self.info.configure(text="正在本机处理，请稍候。")
        threading.Thread(
            target=self.worker,
            args=(
                self.folder.get(),
                self.details.get(),
                self.unirec.get(),
                self.paddle_vl.get(),
                {"none": False, "lo": True, "word": "word"}[self.fit.get()],
            ),
            daemon=True,
        ).start()

    def worker(self, folder, details, unirec, paddle_vl, fit):
        for i, path in enumerate(self.files):
            self.events.put((i, "处理中…", ""))
            try:
                out = available_path(
                    Path(folder) if folder else path.parent, path.stem, details
                )
                result = convert(
                    path,
                    out,
                    ir_path=out.with_suffix(".json") if details else None,
                    fit=fit,
                    unirec=unirec,
                    paddle_vl=paddle_vl,
                )
                issues = result["issues"]
                status = "已完成" if not issues else "已生成，建议复核"
                count = len(result["pages"])
                marked = sorted(set(it["page"] for it in issues if "page" in it))
                info = f"{out}\n\n原稿共 {count} 页。"
                q = result["quality"]
                info += f" 识别到 {q['source_tables']} 张数据表，写入 {q['math']} 个 Word 公式。"
                layers = q.get("source_layers", {})
                if layers.get("signature"):
                    info += "\n签名和日期仅保留 PDF 中可见的外观。请在原始 PDF 中核对数字签名。"
                if layers.get("ink"):
                    info += "\n已保留与印色交叠的手写笔迹，请核对笔画完整性。"
                if q.get("coverage_review"):
                    status = "已生成，内容待核验"
                    info += "\n存在未核实的原稿区域，涉及页码 " + ", ".join(
                        map(str, q["coverage_review"])
                    )
                if q.get("inline_tokens"):
                    info += (
                        f"\n局部核验后写入 {q['inline_tokens']} 处行内符号或上下标。"
                    )
                if q.get("confirmed_cells"):
                    info += f"\n双路复识修正 {q['confirmed_cells']} 个单元格。"
                if q.get("layer_visibility"):
                    visibility = q["layer_visibility"]
                    info += f"\n回渲水印确认可见 {visibility['visible']}/{visibility['total']}。"
                    if visibility["review_pages"]:
                        status = "已生成，内容待核验"
                for page in result["pages"]:
                    details = page.get("coverage", {}).get("details", [])
                    if not details:
                        continue
                    cells = sorted(
                        {
                            (d["row"] + 1, d["column"] + 1)
                            for d in details
                            if "row" in d and "column" in d
                        }
                    )
                    info += f"\n原稿第 {page['number']} 页有 {len(details)} 处数值、符号或残余笔画待核对。"
                    if cells:
                        info += (
                            " 表格位置按原网格计，"
                            + "、".join(f"第{r}行第{c}列" for r, c in cells)
                            + "。"
                        )
                if unirec:
                    calls = result["specialist_calls"].get(
                        "unirec/unirec_encoder.onnx", 0
                    )
                    accepted = sum(i.get("reason") == "unirec" for i in issues)
                    info += f"\nUniRec 复识 {calls} 次，其中整行采纳 {accepted} 行。"
                if paddle_vl:
                    report = result["paddle_vl"]
                    info += f"\nPaddleOCR-VL 检查 {report['calls']} 处，采纳 {report['accepted']} 处，识别耗时 {report['recognition_s']:.1f} 秒。"
                    if report["failed"]:
                        info += "\nPaddleOCR-VL 未能完成识别，已保留原识别结果。请检查模型完整性与可用内存。"
                if q["equation_systems"]:
                    info += f" 其中有 {q['equation_systems']} 组带大括号的多行公式。"
                if q["logical_paragraphs"]:
                    info += f"\n已合并 {q['logical_paragraphs']} 个跨行段落。"
                if q["diagram_text_rows"] or q["inline_icons"]:
                    info += f"\n已恢复 {q['diagram_text_rows']} 行图下标注和 {q['inline_icons']} 个行内图形。"
                if q.get("det6_pages"):
                    info += f"\n双路文字检测覆盖 {q['det6_pages']} 页，第二路发现 {q['det6_regions']} 个候选区域。"
                if q["verified_math"] or q["recovered_lines"]:
                    info += f"\n局部复识后更新 {q['verified_math']} 个算式，补回 {q['recovered_lines']} 行内容。"
                if q["numbered_slots"]:
                    info += f"\n保留了 {q['numbered_slots']} 处带圈号的答题横线。"
                if q["paired_diagrams"]:
                    info += f"\n已将 {q['paired_diagrams']} 个选项字母与对应题图放在同一段。"
                aligned = sum(bool(p.get("aligned")) for p in result["pages"])
                if aligned:
                    info += f"\n已按原稿位置对齐 {aligned} 页扫描件。"
                    if any(r.get("accepted") for r in result.get("renders", [])):
                        info += " 已根据本地回渲结果微调段距。"
                if fit:
                    info += f" {result['renderer']} 回渲共 {result['quality']['rendered_pages']} 页。"
                if marked:
                    info += "\n建议复核原稿页码 " + ", ".join(map(str, marked))
                for codes, label in (
                    (
                        {
                            "exercise_conflict",
                            "math_conflict",
                            "math_uncertain",
                            "formula_as_text",
                            "marker_uncertain",
                        },
                        "算符、题号或公式结构待核对",
                    ),
                    ({"diagram_annotation"}, "部分标注随插图保留"),
                    ({"detector_missing"}, "第二路文字检测模型未安装"),
                    ({"layer_visibility_review"}, "水印可见性待核对"),
                    ({"coverage_uncertain", "coverage_limit"}, "原稿可能有未识别区域"),
                    (
                        {"recovered_line", "verified_math", "margin_strip"},
                        "建议核对自动补识内容",
                    ),
                    ({"table_as_text"}, "部分疑似表格按文字保留"),
                ):
                    pages = sorted(
                        {
                            it["page"]
                            for it in issues
                            if it["code"] in codes and "page" in it
                        }
                    )
                    if pages:
                        info += (
                            "\n"
                            + label
                            + "，见原稿第 "
                            + "、".join(map(str, pages))
                            + " 页。"
                        )
                if any(i["code"] == "pagination" for i in issues):
                    info += "\n导出文件与原稿页数不同。"
                if issues:
                    info += "\n请检查扫描文字、图表和公式。"
                self.events.put((i, f"{status} · {count} 页", info))
            except Exception as exc:
                self.events.put((i, "转换失败，双击查看原因", str(exc)))
        self.events.put((None, "", ""))

    def poll(self):
        while not self.events.empty():
            i, status, info = self.events.get()
            if i is None:
                self.busy = False
                for w in self.controls:
                    w.configure(state="normal")
                self.info.configure(text="处理结束。双击结果可查看保存位置和复核提示。")
            else:
                self.rows.set(str(i), "status", status)
                self.rows.see(str(i))
                self.logs[str(i)] = info
        self.root.after(120, self.poll)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--convert":
        # Headless acceptance test and scripted use of the same packaged engine.
        try:
            if len(sys.argv) < 4:
                raise ValueError("Expected input.pdf output.docx")
            target = Path(sys.argv[3])
            convert(
                Path(sys.argv[2]),
                target,
                ir_path=target.with_suffix(".json") if "--ir" in sys.argv else None,
                unirec="--unirec" in sys.argv,
                paddle_vl="--paddle-vl" in sys.argv,
                fit="word" if "--fit-word" in sys.argv else "--fit" in sys.argv,
            )
        except Exception as exc:
            # The windowed bootloader has no console. Never block automation
            # on an exception dialog or save original text to an extra log.
            if sys.stderr is not None:
                print(exc, file=sys.stderr)
            raise SystemExit(1) from None
    else:
        root = tk.Tk()
        Window(root)
        root.mainloop()
