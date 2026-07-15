"""Auth and user schemas."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.user import Role


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserCreate(BaseModel):
    # Plain str (not EmailStr): on-prem appliances use internal domains such as
    # ``admin@avap.local`` which strict deliverability checks reject.
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=8)
    full_name: str | None = None
    role: Role = Role.VIEWER


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str | None
    role: Role
    is_active: bool
    last_login_at: datetime | None
