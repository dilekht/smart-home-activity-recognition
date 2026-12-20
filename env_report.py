"""Print and save the software and hardware environment (environment.txt)."""
import platform, sys, importlib, os
lines = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}", f"machine {platform.machine()}", f"cpu_count {os.cpu_count()}"]
for m in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "lightgbm", "matplotlib"):
    try: lines.append(f"{m} {importlib.import_module(m).__version__}")
    except Exception as e: lines.append(f"{m} not installed ({type(e).__name__})")
open("environment.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
