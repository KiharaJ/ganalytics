"""Role-based access control: a simple ordered role hierarchy."""
from __future__ import annotations

from app.models.user import Role

# Higher number == more privilege. A user satisfies a requirement if their
# role rank is >= the required role's rank.
_RANK: dict[Role, int] = {
    Role.VIEWER: 10,
    Role.ANALYST: 20,
    Role.OPERATOR: 30,
    Role.ADMIN: 40,
}


def role_rank(role: Role) -> int:
    return _RANK.get(role, 0)


def has_at_least(role: Role, required: Role) -> bool:
    return role_rank(role) >= role_rank(required)
