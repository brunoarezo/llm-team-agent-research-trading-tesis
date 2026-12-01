"""Las estrategias que sobrevivieron, con lo justo para presentarlas juntas.

POR QUÉ UN MÓDULO Y NO UNA COLUMNA MÁS EN `panorama.estrategias`
    Esa función sirve las 977 y el catálogo se las descarga enteras. Añadirle
    una tesis y sesenta puntos de curva por fila lo inflaría por un dato que
    usan 24. Y que la galería pidiera las 24 `curvas.json` que ya existen son
    2,2 MB para una pantalla: cada una pesa 93 KB porque lleva los dos tramos.

POR QUÉ LA REFERENCIA SE MUESTREA Y NO SE DECIMA APARTE
    El gráfico empareja las series por posición. Decimadas por separado quedan
    con largos distintos y en escalas de tiempo distintas, así que la
    comparación sale falsa. Ya pasó con la ficha: sobre el mismo periodo,
    decimar por separado daba 1476 puntos contra 2000. Se decima la chispa y la
    referencia se muestrea en sus marcas.

POR QUÉ EL RECORTE MIRA LAS ABREVIATURAS
    El fundamento real trae cosas como "índices de EE. UU.". Cortar en el primer
    punto daría "…sobre índices de EE.", que no dice nada. El corte descarta
    los puntos que cierran una palabra de tres letras o menos, que casi nunca
    terminan una frase y casi siempre abren una abreviatura.

POR QUÉ ":" NO ES UN LÍMITE DE FRASE
    El fundamento real usa mucho la forma "etiqueta: desarrollo" — "Prima
    estructural documentada: la volatilidad realizada del S&P revierte a la
    media más rápido de lo que implica la opcionalidad". Tratar ":" como final
    de frase corta ahí y deja la tesis en una promesa sin cumplir ("Prima
    estructural documentada:"), no en una afirmación evaluable. Solo ".", "!"
    y "?" cierran una frase; un ":" de por medio —incluido el de
    "…EE. UU.: dentro de…"— se pasa de largo.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from team_agent.analysis.carga import cargar, fuente_de_datos
from team_agent.analysis.referencia_curva import curva_de_referencia
from team_agent.analysis.series import decimar, serie_en
from team_agent.persistence.db import connect

# Sesenta puntos bastan para la forma de una curva en una tarjeta de ~300px de
# ancho. Con 24 tarjetas, subirlo multiplica por 24 lo que pesa la pantalla.
PUNTOS_CHISPA = 60

_LIMITE = re.compile(r"(?<=[.!?])\s+")


def primera_frase(texto: str | None) -> str:
    """La primera frase de un texto, o el texto entero si no tiene ninguna."""
    t = " ".join((texto or "").split())
    if not t:
        return ""
    for m in _LIMITE.finditer(t):
        corte = m.start()
        palabras = t[:corte].rstrip(".!?").split()
        if palabras and len(palabras[-1]) <= 3:
            continue          # "EE.", "UU.", "cf." — abreviatura, no final
        return t[:corte]
    return t


@dataclass
class Aprobada:
    """Una estrategia viva, tal como se presenta en la galería."""

    id: str
    nombre: str
    equipo: str
    simbolo: str
    timeframe: str
    # La primera frase del fundamento económico. El texto completo vive en la
    # ficha; aquí solo entra el gancho.
    tesis: str
    sharpe_oos: float | None
    retorno_oos: float | None
    dd_oos: float | None
    n_trades_oos: int | None
    # Qué fracción del tramo estuvo la estrategia dentro del mercado. Sin esto
    # la tarjeta invita a leer mal su propio gráfico: la estrategia típica está
    # fuera el 73% del tiempo, y algo que toma exposición una fracción del
    # tiempo no puede igualar a un activo que subió estando comprado siempre.
    # Sale del mismo campo que usa la ficha, para que las dos no discrepen.
    tiempo_en_mercado: float | None = None
    chispa: list[dict] = field(default_factory=list)
    referencia: list[dict] = field(default_factory=list)


def _num(v):
    return None if v is None else float(v)


def _ids_activas(base: Path) -> list[str]:
    if not (base / "experiment.db").exists():
        return []
    with connect(base / "experiment.db") as c:
        return [f[0] for f in c.execute(
            "SELECT id FROM strategies WHERE status = 'ACTIVE'").fetchall()]


def aprobadas(directorios: Iterable[str | Path],
              puntos: int = PUNTOS_CHISPA) -> list[Aprobada]:
    """Una fila por estrategia aprobada, ordenada por Sharpe fuera de muestra.

    El orden es una afirmación y por eso se dice en la pantalla; lo que no se
    puede es no tener ninguno.
    """
    salida: list[Aprobada] = []
    for d in directorios:
        base = Path(d)
        for sid in _ids_activas(base):
            e = cargar(sid, base)
            idea = e.idea or {}
            tramo = e.tramos.get("outsample")
            m = tramo.metricas if tramo else {}

            chispa: list[dict] = []
            referencia: list[dict] = []
            if tramo is not None and not tramo.retornos.empty:
                chispa = decimar(tramo.equity, puntos)
                ref = curva_de_referencia(
                    e.simbolo, e.timeframe, tramo.inicio, tramo.fin,
                    fuente_de_datos(sid, base))
                referencia = serie_en(ref, chispa)

            salida.append(Aprobada(
                id=sid, nombre=e.nombre, equipo=e.equipo, simbolo=e.simbolo,
                timeframe=e.timeframe,
                tesis=primera_frase(idea.get("rationale")
                                    or idea.get("description")),
                sharpe_oos=_num(m.get("sharpe")),
                retorno_oos=_num(m.get("total_return")),
                dd_oos=_num(m.get("max_dd")),
                n_trades_oos=None if m.get("n_trades") is None
                else int(m["n_trades"]),
                tiempo_en_mercado=_num(e.validacion.get("tiempo_en_mercado")),
                chispa=chispa, referencia=referencia))

    # Las que no tienen Sharpe van al final: intercalarlas fingiría una
    # comparación que no existe.
    salida.sort(key=lambda a: (a.sharpe_oos is None, -(a.sharpe_oos or 0.0)))
    return salida
