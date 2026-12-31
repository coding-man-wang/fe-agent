#!/usr/bin/env sh
(
set -eu
# 使用 psql 变量安全引用密码，而非拼接 SQL；只在新数据卷初始化时执行。
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
\getenv app_password APP_DB_PASSWORD
CREATE ROLE weavefe_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'app_password';
ALTER DATABASE weavefe OWNER TO weavefe_app;
ALTER SCHEMA public OWNER TO weavefe_app;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
SQL

)
