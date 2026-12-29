"""A local user-operated token entry window; credentials never go to the chat."""
from pathlib import Path
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from settings import ROOT, CONFIG, write_json, STATE, now
from ls_credentials import save, normalize


def verify(token, kind):
    # Use the existing project environment without importing any annotation-platform internals.
    import json
    import subprocess
    code = "import json,sys; from label_studio import LabelStudio; c=json.load(sys.stdin); client=LabelStudio(c['token'],c['kind']); client.request('GET','/api/projects/',params={'page_size':1}); print('connected')"
    result = subprocess.run([CONFIG["python"], "-c", code], cwd=ROOT,
                            input=json.dumps({"token": token, "kind": kind}),
                            text=True, encoding="utf-8", capture_output=True, creationflags=0x08000000,
                            timeout=90)
    if result.returncode:
        raise RuntimeError("连接未通过。请核对平台已启动、令牌完整且有效，以及所选令牌类型。")


def main():
    window = tk.Tk()
    window.title("连接期末项目与标注平台")
    window.geometry("660x390")
    window.resizable(False, False)
    window.attributes("-topmost", True)
    window.after(1200, lambda: window.attributes("-topmost", False))
    frame = ttk.Frame(window, padding=22)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="请粘贴 Label Studio 访问令牌", font=("Microsoft YaHei", 14)).pack(anchor="w")
    ttk.Label(frame, text="平台右上角头像 → Account & Settings → Legacy Tokens 或 Personal Access Tokens", wraplength=600).pack(anchor="w", pady=(14,10))
    ttk.Label(frame, text="令牌只用于本机平台API连接，保存时由当前Windows用户加密。\n不会显示在聊天、训练日志或交付ZIP中。", wraplength=600).pack(anchor="w", pady=(0,12))
    entry = ttk.Entry(frame, show="●", width=77)
    entry.pack(fill="x", pady=(0,10))
    kind = tk.StringVar(value="自动识别")
    dropdown = ttk.Combobox(frame, textvariable=kind, values=["自动识别", "Legacy Token", "Personal Access Token"], state="readonly", width=28)
    dropdown.pack(anchor="w")
    status = tk.StringVar(value="连接后，我将创建一条带模型预测的联调任务。")
    ttk.Label(frame, textvariable=status, wraplength=600).pack(anchor="w", pady=(16,12))

    def done(error=None):
        button.config(state="normal")
        if error:
            status.set("连接失败，请核对令牌后重试。")
            messagebox.showerror("连接失败", str(error), parent=window)
        else:
            entry.delete(0, "end")
            status.set("连接成功，凭据已加密保存。可以关闭此窗口，返回聊天。")
            messagebox.showinfo("连接成功", "已连接。后续项目与标注平台通过公开API交互。", parent=window)

    def connect():
        try:
            value = normalize(entry.get(), {"自动识别":"auto", "Legacy Token":"legacy", "Personal Access Token":"personal"}[kind.get()])
        except ValueError as error:
            messagebox.showerror("令牌格式", str(error), parent=window)
            return
        button.config(state="disabled")
        status.set("正在连接本机标注平台……")

        def work():
            try:
                verify(value["token"], value["kind"])
                save(value["token"], value["kind"])
                write_json(STATE / "label_studio_connection.json", {"connected_at": now(), "url": CONFIG["label_studio_url"], "token_kind": value["kind"], "public_api_authenticated": True})
            except Exception as error:
                window.after(0, lambda problem=error: done(problem))
            else:
                window.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    button = ttk.Button(frame, text="连接并保存", command=connect)
    button.pack(anchor="e")
    entry.focus_set()
    window.mainloop()


if __name__ == "__main__":
    main()
