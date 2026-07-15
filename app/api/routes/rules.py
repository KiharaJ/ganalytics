"""Alert rules CRUD and alert acknowledgement."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_role
from app.database import get_db
from app.models.event import Alert, Severity
from app.models.rule import Rule
from app.models.user import Role, User
from app.services.ai.rules import get_rule_engine

router = APIRouter(prefix="/api", tags=["rules"])


class RuleIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    enabled: bool = True
    object_type: str | None = None        # vehicle/human/animal/object or None=any
    label_contains: str | None = None
    min_dwell_seconds: int = 0
    min_count: int = 0
    severity: Severity = Severity.WARNING
    cooldown_seconds: int = 60
    notify: str = "none"                   # none | webhook
    webhook_url: str | None = None


class RuleOut(RuleIn):
    model_config = ConfigDict(from_attributes=True)
    id: int


@router.get("/rules", response_model=list[RuleOut])
def list_rules(db: Session = Depends(get_db), _: User = Depends(get_current_user)) -> list[Rule]:
    return db.query(Rule).order_by(Rule.id).all()


@router.post("/rules", response_model=RuleOut, status_code=status.HTTP_201_CREATED)
def create_rule(
    payload: RuleIn,
    db: Session = Depends(get_db),
    _: User = Depends(require_role(Role.OPERATOR)),
) -> Rule:
    rule = Rule(**payload.model_dump())
    db.add(rule)
    db.commit()
    db.refresh(rule)
    get_rule_engine().mark_dirty()
    return rule


@router.patch("/rules/{rule_id}", response_model=RuleOut)
def update_rule(
    rule_id: int,
    payload: RuleIn,
    db: Session = Depends(get_db),
    _: User = Depends(require_role(Role.OPERATOR)),
) -> Rule:
    rule = db.get(Rule, rule_id)
    if rule is None:
        raise HTTPException(status_code=404, detail="Rule not found")
    for field, value in payload.model_dump().items():
        setattr(rule, field, value)
    db.commit()
    db.refresh(rule)
    get_rule_engine().mark_dirty()
    return rule


@router.delete("/rules/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_rule(
    rule_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_role(Role.OPERATOR)),
) -> None:
    rule = db.get(Rule, rule_id)
    if rule is None:
        raise HTTPException(status_code=404, detail="Rule not found")
    db.delete(rule)
    db.commit()
    get_rule_engine().mark_dirty()


@router.post("/alerts/{alert_id}/ack")
def acknowledge_alert(
    alert_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_role(Role.OPERATOR)),
) -> dict:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    alert.acknowledged_at = datetime.now(timezone.utc)
    alert.acknowledged_by = user.id
    db.commit()
    return {"id": alert.id, "acknowledged": True}
