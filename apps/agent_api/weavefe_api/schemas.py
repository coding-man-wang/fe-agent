from decimal import Decimal
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_serializer

OrderStatus = Literal["已完成", "处理中", "待支付"]
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Amount = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2, allow_inf_nan=False)]

class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")

class CustomerCreate(Input):
    id: Identifier
    name: Name

class CustomerRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str

class OrderCreate(Input):
    id: Identifier
    customer_id: Identifier
    amount: Amount
    status: OrderStatus

class StatusUpdate(Input):
    status: OrderStatus

class OrderRead(BaseModel):
    id: str
    customer: str
    amount: Decimal
    status: OrderStatus

    @field_serializer("amount", when_used="json")
    def serialize_amount(self, value: Decimal) -> float:
        # 对齐已有 Vue Order.amount:number；数据库仍采用精确小数。
        return float(value)

class OrdersPage(BaseModel):
    items: list[OrderRead]
    total: int
    page: int
    page_size: int

class CustomersPage(BaseModel):
    items: list[CustomerRead]
    total: int
    page: int
    page_size: int
