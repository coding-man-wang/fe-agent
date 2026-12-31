"""V0.10.1 业务 API。真实 Agent 运行接口将在下一阶段实现。"""
from contextlib import asynccontextmanager
from hmac import compare_digest
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import create_engine, func, or_, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session
from weavefe_api.config import Settings
from weavefe_api.manage import REVISION
from weavefe_api.models import Customer, Order
from weavefe_api.schemas import (
    CustomerCreate, CustomerRead, CustomersPage, OrderCreate, OrderRead,
    OrdersPage, OrderStatus, StatusUpdate,
)

def create_app(settings: Settings | None = None, *, engine: Engine | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    owned = engine is None
    engine = engine or create_engine(settings.database_url, pool_pre_ping=True, pool_size=5, max_overflow=2)

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            if owned:
                engine.dispose()

    app = FastAPI(
        title="WeaveFE Live API", version="0.10.1", lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None, openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    bearer = HTTPBearer(auto_error=False)

    def db():
        with Session(engine) as session:
            yield session

    def admin(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if not credentials or not compare_digest(credentials.credentials.encode(), settings.admin_token.encode()):
            raise HTTPException(401, "需要有效的管理员凭据", headers={"WWW-Authenticate": "Bearer"})
        return {"role": "admin"}

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_request, _exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=503, content={"detail": "数据库暂不可用"})

    @app.get("/healthz/live")
    def live():
        return {"status": "alive"}

    @app.get("/healthz/ready")
    def ready():
        try:
            with engine.connect() as conn:
                revisions = conn.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
                if revisions != [REVISION]:
                    raise HTTPException(503, "数据库版本尚未就绪")
        except SQLAlchemyError:
            raise HTTPException(503, "数据库尚未就绪")
        return {"status": "ready", "revision": REVISION}

    @app.get("/api/auth/me")
    def me(user=Depends(admin)):
        return user

    def write(session: Session):
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            raise HTTPException(409, "记录已存在或违反数据约束")

    def order_read(row: Order, name: str):
        return OrderRead(id=row.id, customer=name, amount=row.amount, status=row.status)

    def get_order(session: Session, order_id: str):
        found = session.execute(select(Order, Customer.name).join(Customer).where(Order.id == order_id)).one_or_none()
        if found is None:
            raise HTTPException(404, "订单不存在")
        return order_read(found[0], found[1])

    @app.get("/api/orders", response_model=OrdersPage)
    def list_orders(
        session: Session = Depends(db),
        keyword: Annotated[str, Query(max_length=100)] = "",
        status: OrderStatus | None = None,
        page: Annotated[int, Query(ge=1, le=100000)] = 1,
        page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    ):
        conditions = []
        if status is not None:
            conditions.append(Order.status == status)
        q = keyword.strip().lower()
        if q:
            conditions.append(or_(func.lower(Order.id).contains(q, autoescape=True), func.lower(Customer.name).contains(q, autoescape=True)))
        # 单个 SQL 查询快照，分页数据和总数不会因两次独立查询出现不一致。
        filtered = select(Order.id, Customer.name.label("customer"), Order.amount, Order.status).join(Customer).where(*conditions).cte("filtered")
        paged = select(filtered).order_by(filtered.c.id).offset((page-1)*page_size).limit(page_size).cte("paged")
        count = select(func.count()).select_from(filtered).scalar_subquery()
        # LEFT JOIN 确保越界页也返回正确 total。
        from sqlalchemy import true
        total_row = select(count.label("total")).subquery()
        rows = session.execute(select(total_row.c.total, paged).select_from(total_row.outerjoin(paged, true())).order_by(paged.c.id)).all()
        return OrdersPage(items=[OrderRead(id=r.id, customer=r.customer, amount=r.amount, status=r.status) for r in rows if r.id is not None], total=rows[0].total, page=page, page_size=page_size)

    @app.get("/api/orders/{order_id}", response_model=OrderRead)
    def order_detail(order_id: str, session: Session = Depends(db)):
        return get_order(session, order_id)

    @app.get("/api/customers", response_model=CustomersPage)
    def list_customers(
        session: Session = Depends(db),
        keyword: Annotated[str, Query(max_length=100)] = "",
        page: Annotated[int, Query(ge=1, le=100000)] = 1,
        page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    ):
        q = keyword.strip().lower()
        query = select(Customer)
        if q:
            query = query.where(or_(func.lower(Customer.id).contains(q, autoescape=True), func.lower(Customer.name).contains(q, autoescape=True)))
        total = session.scalar(select(func.count()).select_from(query.subquery()))
        items = session.scalars(query.order_by(Customer.id).offset((page-1)*page_size).limit(page_size)).all()
        return CustomersPage(items=[CustomerRead.model_validate(c) for c in items], total=total or 0, page=page, page_size=page_size)

    @app.get("/api/customers/{customer_id}", response_model=CustomerRead)
    def customer_detail(customer_id: str, session: Session = Depends(db)):
        customer = session.get(Customer, customer_id)
        if customer is None:
            raise HTTPException(404, "客户不存在")
        return CustomerRead.model_validate(customer)

    @app.post("/api/customers", response_model=CustomerRead, status_code=201, dependencies=[Depends(admin)])
    def create_customer(body: CustomerCreate, response: Response, session: Session = Depends(db)):
        session.add(Customer(**body.model_dump()))
        write(session)
        response.headers["Location"] = "/api/customers/" + body.id
        return CustomerRead(**body.model_dump())

    @app.post("/api/orders", response_model=OrderRead, status_code=201, dependencies=[Depends(admin)])
    def create_order(body: OrderCreate, response: Response, session: Session = Depends(db)):
        customer = session.get(Customer, body.customer_id)
        if customer is None:
            raise HTTPException(404, "客户不存在")
        session.add(Order(**body.model_dump()))
        write(session)
        response.headers["Location"] = "/api/orders/" + body.id
        return get_order(session, body.id)

    @app.patch("/api/orders/{order_id}/status", response_model=OrderRead, dependencies=[Depends(admin)])
    def update_status(order_id: str, body: StatusUpdate, session: Session = Depends(db)):
        order = session.get(Order, order_id)
        if order is None:
            raise HTTPException(404, "订单不存在")
        order.status = body.status
        write(session)
        return get_order(session, order_id)

    return app
