"""为本地 Compose 生成随机凭据；不打印、不覆盖已有配置。"""
from pathlib import Path
import os
import secrets

path = Path(__file__).resolve().parent / ".env"
try:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except FileExistsError:
    raise SystemExit(".env 已存在，保留原配置。")
with os.fdopen(fd, "w", encoding="utf-8") as f:
    f.write(f"POSTGRES_PASSWORD={secrets.token_urlsafe(32)}\n")
    f.write(f"APP_DB_PASSWORD={secrets.token_urlsafe(32)}\n")
    f.write(f"ADMIN_TOKEN={secrets.token_urlsafe(48)}\nAPI_PORT=8000\n")
print("已生成本地 .env；请勿提交或分享。")
