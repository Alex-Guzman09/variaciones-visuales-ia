"""Registro estructurado de decisiones del usuario.

Este esquema es el **contrato central** del sistema: lo produce la interfaz
(Integrante 3) y lo consumen el agente y la evaluación (Integrante 4).
"""
from __future__ import annotations

import datetime
import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

DECISIONS = {"accepted", "rejected", "pending"}
N_VARIATIONS = 5


@dataclass
class Variation:
    """Una de las 5 variaciones generadas."""

    id: int
    params: dict
    image_path: str = ""
    decision: str = "pending"  # accepted | rejected | pending
    reason: str = ""  # motivo opcional que escribe la persona; vacío = no indicado


@dataclass
class DecisionLog:
    """Registro de una sesión: imagen de entrada, 5 variaciones y resumen del agente."""

    input_image: str
    variations: list[Variation] = field(default_factory=list)
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    summary: str | None = None

    # --- mutación ---------------------------------------------------------
    def set_decision(self, var_id: int, decision: str) -> None:
        if decision not in DECISIONS:
            raise ValueError(f"decisión inválida: {decision!r}")
        for v in self.variations:
            if v.id == var_id:
                v.decision = decision
                return
        raise KeyError(f"la variación {var_id} no existe")

    # --- consultas --------------------------------------------------------
    def accepted(self) -> list[Variation]:
        return [v for v in self.variations if v.decision == "accepted"]

    def rejected(self) -> list[Variation]:
        return [v for v in self.variations if v.decision == "rejected"]

    def validate(self) -> None:
        """Garantiza el contrato: exactamente 5 variaciones y decisiones válidas."""
        if len(self.variations) != N_VARIATIONS:
            raise ValueError(
                f"se requieren exactamente {N_VARIATIONS} variaciones; hay {len(self.variations)}"
            )
        ids = [v.id for v in self.variations]
        if len(set(ids)) != len(ids):
            raise ValueError(f"ids de variación duplicados: {ids}")
        for v in self.variations:
            if v.decision not in DECISIONS:
                raise ValueError(f"decisión inválida en variación {v.id}: {v.decision!r}")

    # --- serialización ----------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "DecisionLog":
        variations = [Variation(**v) for v in d.get("variations", [])]
        return cls(
            input_image=d["input_image"],
            variations=variations,
            session_id=d.get("session_id", str(uuid.uuid4())),
            timestamp=d.get("timestamp", ""),
            summary=d.get("summary"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "DecisionLog":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
