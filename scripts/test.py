import os
from datetime import datetime

print("nihao")
print("nihao1")

print("nihao2")

print("云端有个师妹")

print("真的吗")

out_dir = os.path.join("job_results", "demo")
os.makedirs(out_dir, exist_ok=True)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = os.path.join(out_dir, f"created_{stamp}.txt")

with open(out_path, "w", encoding="utf-8") as f:
    f.write(f"由 test.py 生成 {datetime.now():%Y-%m-%d %H:%M:%S}\n")

print(f"已生成 {out_path}")
