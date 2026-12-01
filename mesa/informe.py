"""El informe que el Líder devuelve al cerrar, validado por `--json-schema`.

Es la declaración del equipo; la verdad de qué se envió está en el registro
del servidor (contexto.registro) y en la base. Al cierre se cruzan.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


EjeDeDescarte = Literal["muestra", "parametros", "meseta", "memoria", "medianoche", "sesion",
                        "costes", "ejecutabilidad", "tesis", "otro"]

LARGO_REGLA = 300


class ReglaCandidata(BaseModel):
    """Una regla que el forense propone. Se guarda y se mide; no entra sola en
    la memoria (decisions/0154).

    El largo se recorta al validar en vez de declararse como `max_length`: el
    esquema va al CLI por `--json-schema`, y un `maxLength` invalidaría el
    informe entero por una sola regla de 301 caracteres."""
    pattern: str
    scope: dict[str, str] = Field(default_factory=dict)

    @field_validator("pattern")
    @classmethod
    def _recortar(cls, v: str) -> str:
        return v[:LARGO_REGLA]


class DiagnosticoForense(BaseModel):
    """El JSON del protocolo del forense (mesa/agentes.py, _FORENSE)."""
    etapa: Literal["coder", "optimizador", "evaluacion"]
    causa: str
    ajuste: Literal["solido", "debil", "intermedio", "no_aplica"] = "no_aplica"
    recomendacion: Literal["iterar", "cambiar_de_celda"]
    reformulacion: str | None = None
    regla_candidata: ReglaCandidata | None = None
    evidencia: list[str] = Field(default_factory=list)


class EnvioDeclarado(BaseModel):
    strategy_id: str
    hipotesis: str
    origen: Literal["nueva", "iteracion"]
    iteracion_de: str | None = None
    puntaje_estadistico: int = Field(ge=0, le=10)
    puntaje_operativo: int = Field(ge=0, le=10)
    revisada: bool
    # El texto libre del humo; se conserva para que los informes viejos validen.
    diagnostico_forense: str | None = None
    celda: str | None = None                     # "familia timeframe instrumento"
    forense: DiagnosticoForense | None = None


class Descartada(BaseModel):
    hipotesis: str
    objecion_decisiva: str
    eje: EjeDeDescarte = "otro"
    descartada_por: Literal["lider", "investigador", "esceptico_estadistico",
                            "esceptico_operativo"] = "lider"


class InformeMesa(BaseModel):
    plan_inicial: str
    resumen: str
    envios: list[EnvioDeclarado]
    descartadas_antes_del_laboratorio: list[Descartada]
    parada: Literal["presupuesto_agotado", "sin_hipotesis", "decision_propia"]
    reglas_candidatas: list[ReglaCandidata] = Field(default_factory=list)
    # Categoría del reparto -> envíos, según el Líder. La verdad está en
    # ContextoMesa.celdas_enviadas; el cruce mide si el Líder sabe lo que hizo.
    reparto_declarado: dict[str, int] = Field(default_factory=dict)


JSON_SCHEMA = InformeMesa.model_json_schema()


def reglas_candidatas_de(informe: InformeMesa | None) -> list[dict] | None:
    """Las reglas que el Forense propuso en la sesión, para el Aprendiz.

    Salen de `informe.reglas_candidatas` y del diagnóstico de cada envío
    (`envio.forense.regla_candidata`), sin repetir patrón y en ese orden. Son
    contexto: `cerrar_memoria` las ofrece al Aprendiz y solo entra lo que él
    devuelva y pase sus filtros (decisions/0154). `None` si no hay ninguna,
    para que el prompt del Aprendiz quede como siempre."""
    if informe is None:
        return None
    reglas = list(informe.reglas_candidatas) + [
        e.forense.regla_candidata for e in informe.envios
        if e.forense is not None and e.forense.regla_candidata is not None]
    vistas: set[str] = set()
    salida = []
    for r in reglas:
        if r.pattern in vistas:
            continue
        vistas.add(r.pattern)
        salida.append(r.model_dump())
    return salida or None
