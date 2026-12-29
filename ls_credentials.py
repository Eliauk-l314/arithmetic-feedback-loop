"""User-supplied Label Studio credentials, encrypted for the current Windows user."""
from pathlib import Path
import base64
import ctypes
from ctypes import wintypes
import json
import os
from settings import STATE, now, write_json

PATH = STATE / "label_studio.secret"


class Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _transform(content, decrypt=False):
    if os.name != "nt":
        raise RuntimeError("此凭据文件使用Windows用户加密；其他系统请设置环境变量")
    buffer = ctypes.create_string_buffer(content)
    source = Blob(len(content), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    destination = Blob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    function = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    function.restype = wintypes.BOOL
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(destination)):
        raise RuntimeError("Windows凭据加密或解密失败，请用当前登录用户重新连接")
    try:
        return ctypes.string_at(destination.pbData, destination.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(destination.pbData, ctypes.c_void_p))


def normalize(token, kind="auto"):
    token = token.strip()
    for prefix in ["Token ", "Bearer "]:
        if token.lower().startswith(prefix.lower()):
            token = token[len(prefix):].strip()
    if not token or any(character.isspace() for character in token):
        raise ValueError("请粘贴完整的访问令牌，令牌中不应包含空格或换行")
    if kind == "auto":
        kind = "personal" if token.count(".") == 2 else "legacy"
    if kind not in {"personal", "legacy"}:
        raise ValueError("令牌类型无效")
    return {"token": token, "kind": kind}


def save(token, kind="auto"):
    value = normalize(token, kind)
    encrypted = _transform(json.dumps(value).encode("utf-8"))
    write_json(PATH, {"protection": "Windows DPAPI current user", "saved_at": now(),
                      "payload": base64.b64encode(encrypted).decode("ascii")})


def load():
    token = os.environ.get("LABEL_STUDIO_API_TOKEN")
    if token:
        return normalize(token)
    if not PATH.exists():
        raise RuntimeError("尚未连接标注平台，请运行 connect_label_studio.py")
    record = json.loads(PATH.read_text("utf-8"))
    return json.loads(_transform(base64.b64decode(record["payload"]), decrypt=True))


def available():
    return bool(os.environ.get("LABEL_STUDIO_API_TOKEN")) or PATH.is_file()
