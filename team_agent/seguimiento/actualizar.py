"""Actualiza los parquets del universo desde el terminal de MT5.

Hace dos cosas, según exista o no el parquet del símbolo:

  · Si existe, anexa las barras nuevas con `datos.anexar_parquet`: el prefijo
    queda idéntico y una revisión del histórico frena el anexado
    (decisions/0128).
  · Si no existe, hace la primera carga: M5 desde 2015 hasta hoy.

`seguimiento.correr` descarga solo los símbolos de las estrategias aprobadas;
esto cubre el universo entero, incluida la ampliación (decisions/0131).

LA ÚLTIMA BARRA DESCARGADA SE DESCARTA SIEMPRE
    Puede estar en formación (crypto cotiza 24/7, y un lunes por la mañana
    también las divisas). Guardada a medias, el solapamiento de la vez
    siguiente la vería "revisada" y el anexado quedaría bloqueado. Descartarla
    no pierde nada: la próxima descarga la trae ya cerrada.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from team_agent.config.universe import UNIVERSE
from team_agent.data.market_data import DATA_ROOT
from team_agent.seguimiento.datos import anexar_parquet
from team_agent.seguimiento.descarga import SIMBOLOS_AMPLIACION, barras_m5

# `barras_m5` resta 7 días de solapamiento: esto pide desde 2015-01-01.
DESDE_PRIMERA_CARGA = pd.Timestamp("2015-01-08")

Pedir = Callable[[object, str, pd.Timestamp], pd.DataFrame]


@dataclass
class Resultado:
    simbolo: str
    accion: str  # primera_carga | anexado | revisado | sin_novedad | error
    barras: int
    ultima_barra: pd.Timestamp | None
    detalle: str = ""


def simbolos_objetivo() -> list[str]:
    """Universo + ampliación, sin repetir y en orden estable."""
    return list(dict.fromkeys([i.symbol for i in UNIVERSE] + list(SIMBOLOS_AMPLIACION)))


def cerradas(barras: pd.DataFrame) -> pd.DataFrame:
    """Sin la última barra descargada: puede estar en formación (ver el docstring del módulo)."""
    return barras.iloc[:-1]


def _escribir_atomico(ruta: Path, barras: pd.DataFrame) -> None:
    temporal = ruta.with_name(ruta.name + ".tmp")
    barras.to_parquet(temporal)
    if not pd.read_parquet(temporal).equals(barras):
        temporal.unlink()
        raise RuntimeError(f"{ruta.stem}: el parquet releído no coincide con lo descargado")
    os.replace(temporal, ruta)


def actualizar_simbolo(t, simbolo: str, carpeta: Path, pedir: Pedir | None = None,
                       forzar: bool = False) -> Resultado:
    """`forzar` anexa aunque el proveedor haya revisado barras del solapamiento.

    Las barras viejas no se pisan igual (`anexar` solo agrega posteriores): forzar solo
    acepta que la historia nueva viene de una descarga que difiere en alguna barra vieja.
    """
    pedir = pedir or barras_m5
    ruta = Path(carpeta) / f"{simbolo}.parquet"

    if not ruta.exists():
        nuevas = cerradas(pedir(t, simbolo, DESDE_PRIMERA_CARGA))
        if nuevas.empty:
            raise RuntimeError(f"{simbolo}: el terminal no devolvió barras para la primera carga")
        _escribir_atomico(ruta, nuevas)
        return Resultado(simbolo, "primera_carga", len(nuevas), nuevas.index[-1])

    ultima = pd.read_parquet(ruta, columns=["close"]).index[-1]
    nuevas = cerradas(pedir(t, simbolo, ultima))
    informe = anexar_parquet(ruta, nuevas, anexar_aunque_revisado=forzar)
    if informe.revisado and informe.anexadas == 0:
        return Resultado(simbolo, "revisado", 0, informe.ultima_barra, informe.resumen())
    if informe.anexadas == 0:
        return Resultado(simbolo, "sin_novedad", 0, informe.ultima_barra,
                         informe.resumen() if informe.revisadas_recientes else "")
    if informe.revisado:
        return Resultado(simbolo, "anexado_forzado", informe.anexadas, informe.ultima_barra, informe.resumen())
    return Resultado(simbolo, "anexado", informe.anexadas, informe.ultima_barra,
                     informe.resumen() if informe.revisadas_recientes else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--terminal", required=True,
                    help="nombre de la instalación de MT5 (terminal.terminales_instalados())")
    ap.add_argument("--solo", nargs="*", default=None, help="símbolos a actualizar (por defecto, todos)")
    ap.add_argument("--carpeta", type=Path, default=DATA_ROOT / "broker")
    ap.add_argument("--anexar-aunque-revisado", action="store_true",
                    help="anexar aunque el proveedor haya revisado barras viejas; exige --solo")
    a = ap.parse_args(argv)
    if a.anexar_aunque_revisado and not a.solo:
        print("!! --anexar-aunque-revisado exige nombrar los símbolos con --solo: forzar todo el universo es el error caro")
        return 2

    from team_agent.mt5 import terminal as T

    t = T.elegir(a.terminal)
    objetivo = a.solo if a.solo else simbolos_objetivo()
    problemas = 0
    for simbolo in objetivo:
        try:
            r = actualizar_simbolo(t, simbolo, a.carpeta, forzar=a.anexar_aunque_revisado)
        except Exception as exc:  # noqa: BLE001 — se informa por símbolo y se sigue
            r = Resultado(simbolo, "error", 0, None, f"{type(exc).__name__}: {exc}")
        marca = "!!" if r.accion in ("revisado", "error") else "  "
        print(f"{marca} {r.simbolo:8s} {r.accion:13s} +{r.barras:>7} barras  hasta {r.ultima_barra}  {r.detalle}")
        problemas += r.accion in ("revisado", "error")
    return 1 if problemas else 0


if __name__ == "__main__":
    raise SystemExit(main())
