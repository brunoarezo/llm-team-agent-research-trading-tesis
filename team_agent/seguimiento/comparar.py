"""Comparar las series de un export con las del anterior, prefijo a prefijo.

Lo que puede pasarle a una serie de una semana a la siguiente:

    crecio          el prefijo es idéntico y hay barras nuevas al final
    cola_corregida  igual que `crecio`, salvo el último punto del export anterior:
                    el parquet de aprobación terminó a mitad de barra y al
                    completarse esa barra cambió (solo se admite si la
                    re-ejecución ya lo confirmó como `solo_ultima_barra`)
    sin_novedades   idéntica y del mismo largo (una serie broker sin re-correr)
    distinta        el prefijo cambió: la cartera que la fijó queda no_comparable
    desde_movido    cambió `outsample.desde`: se movió el inicio del tramo
    mas_corta       la nueva es más corta que la anterior
    desaparecida    el id estaba y ya no está: una cartera queda incompleta
    nueva           el id no estaba (una aprobada nueva)

`distinta`, `desde_movido`, `mas_corta` y `desaparecida` son las que impiden
publicar: el export anterior sigue siendo el bueno hasta que alguien decida.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from team_agent.seguimiento.indice import CARPETAS

BLOQUEAN = ("distinta", "desde_movido", "mas_corta", "desaparecida")


@dataclass(frozen=True)
class Cambio:
    id: str
    fuente: str
    estado: str
    barras_nuevas: int = 0
    posicion: int | None = None      # primer índice del prefijo que difiere

    @property
    def bloquea(self) -> bool:
        return self.estado in BLOQUEAN


def comparar_serie(id_: str, fuente: str, anterior: dict | None, nueva: dict | None,
                   tolerar_ultimo: bool = False) -> Cambio:
    """`tolerar_ultimo`: el último punto de la serie anterior puede haber cambiado.

    Una barra original cambia un solo punto horario (la grilla suma por hora), así
    que la excepción es exactamente un índice, nunca un tramo.
    """
    if anterior is None:
        return Cambio(id_, fuente, "nueva", barras_nuevas=len(nueva["outsample"]["r"]))
    if nueva is None:
        return Cambio(id_, fuente, "desaparecida")
    a, n = anterior["outsample"], nueva["outsample"]
    if a["desde"] != n["desde"]:
        return Cambio(id_, fuente, "desde_movido")
    ra, rn = a["r"], n["r"]
    if len(rn) < len(ra):
        return Cambio(id_, fuente, "mas_corta", barras_nuevas=len(rn) - len(ra))
    cola_cambiada = False
    for i, (x, y) in enumerate(zip(ra, rn)):
        if x != y:
            if tolerar_ultimo and i == len(ra) - 1:
                cola_cambiada = True
                continue
            return Cambio(id_, fuente, "distinta", posicion=i)
    nuevas = len(rn) - len(ra)
    if cola_cambiada:
        return Cambio(id_, fuente, "cola_corregida", barras_nuevas=nuevas)
    return Cambio(id_, fuente, "crecio" if nuevas else "sin_novedades", barras_nuevas=nuevas)


def comparar(anterior: dict[str, dict], nuevo: dict[str, dict], fuente: str,
             toleradas: frozenset[str] | set[str] = frozenset()) -> list[Cambio]:
    """`anterior` y `nuevo`: id -> serie (el JSON de `series/<id>.json`).
    `toleradas`: ids cuyo último punto anterior puede haber cambiado."""
    return [comparar_serie(i, fuente, anterior.get(i), nuevo.get(i), tolerar_ultimo=i in toleradas)
            for i in sorted(set(anterior) | set(nuevo))]


def cargar_series(destino: Path, fuente: str) -> dict[str, dict]:
    d = Path(destino) / CARPETAS[fuente]
    if not d.is_dir():
        return {}
    return {unquote(f.stem): json.loads(f.read_text("utf-8")) for f in d.glob("*.json")}
