"""开关接线审计（2026-11-30）：查「标志设在一个对象上、前向却在另一个对象上读」这类静默失效。

起因：fgr_cross 设在 VisionTransformer 上，而 DecoderCup.forward 读的是 decoder 自己的
同名属性（__init__ 里初始化 False 后从未赋值），导致 Cross 在 R50 上从未真正运行。
本脚本对 networks/*.py 做静态普查，只读不改，不上卡。

判据：某属性 A 满足
  ① 在某个 Decoder 类的 __init__ 里被初始化（说明前向会读 self.A）
  ② 在 VisionTransformer/宿主类里存在 self.A = ...（无 decoder 前缀）
  ③ 却不存在 self.decoder.A = ...
则 A 为可疑；再人工核对前向是否真的读它。
用法：.\\venv\\Scripts\\python.exe scripts\\audit_flag_wiring.py
"""
import ast
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["networks/vit_seg_modeling.py", "networks/unet.py"]


def assigned_names(node):
    """收集 self.X = ... 的 X（不含 self.foo.X）。"""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in tgts:
                if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                        and t.value.id == "self"):
                    out.add(t.attr)
    return out


def sub_assigned(node, holder):
    """收集 self.<holder>.X = ... 的 X。"""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in tgts:
                if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Attribute)
                        and t.value.attr == holder and isinstance(t.value.value, ast.Name)
                        and t.value.value.id == "self"):
                    out.add(t.attr)
    return out


def read_names(fn):
    """前向里读到的 self.X（含 getattr(self,'X')）。"""
    out = set()
    for n in ast.walk(fn):
        if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                and n.value.id == "self" and isinstance(n.ctx, ast.Load)):
            out.add(n.attr)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "getattr" and len(n.args) >= 2
                and isinstance(n.args[0], ast.Name) and n.args[0].id == "self"
                and isinstance(n.args[1], ast.Constant)):
            out.add(n.args[1].value)
    return out


def main():
    total = 0
    for rel in FILES:
        path = os.path.join(BASE, rel)
        tree = ast.parse(open(path, encoding="utf-8").read())
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        # 宿主类：持有 self.decoder 或 self.<sub> 的那一层
        hosts = [c for c in classes.values()
                 if any(isinstance(m, ast.FunctionDef) and m.name == "__init__"
                        for m in c.body)]
        decs = [c for c in classes.values()
                if "Decoder" in c.name or c.name in ("UNet", "PlainUNet")]
        print("\n== %s ==" % rel)
        for dec in decs:
            ini = next((m for m in dec.body
                        if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None)
            fwd = [m for m in dec.body
                   if isinstance(m, ast.FunctionDef) and m.name == "forward"]
            if ini is None or not fwd:
                continue
            own = assigned_names(ini)
            reads = set().union(*[read_names(f) for f in fwd])
            cand = own & reads
            for host in hosts:
                if host is dec:
                    continue
                hini = next((m for m in host.body
                             if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None)
                if hini is None:
                    continue
                direct = assigned_names(hini)
                # 该宿主是否真的持有这个 decoder
                holds = any(
                    isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                    and n.value.id == "self" and n.attr in ("decoder",)
                    for n in ast.walk(hini))
                via = sub_assigned(hini, "decoder") if holds else set()
                if not holds:
                    continue
                bad = sorted((cand & direct) - via)
                for name in bad:
                    print("  [可疑] %-16s 宿主 %s 设 self.%s，但未设 self.decoder.%s；"
                          "%s.forward 读 self.%s" % (name, host.name, name, name,
                                                     dec.name, name))
                    total += 1
    print("\n可疑项 %d（需人工核对前向是否真读；不读则无害）" % total)
    return 0


if __name__ == "__main__":
    sys.exit(main())