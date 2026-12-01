"""`series.json`: un índice de todas las series del export, para no bajar 229 archivos.

Una fila por serie con lo que hace falta para saber cuáles crecieron y hasta
dónde llegan, sin abrir ninguna:

    { "id", "fuente", "origen", "paso", "largo", "ultima_barra", "corte"? }

`fuente` es `python` (motor de la tesis, `series/`) o `broker` (etapa 2 de
MT5, `series-broker/`). `ultima_barra` es la etiqueta de la última hora con
retorno publicado, en horario bróker: `origen + (desde + largo - 1) * paso`.
`corte`, solo si la serie lo declara, es la primera hora posterior al tramo fuera de muestra
con el que se aprobó: lo que sigue es el tramo gris que el seguimiento fue sumando.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote

import pandas as pd

CARPETAS = {"python": "series", "broker": "series-broker"}
NOMBRE = "series.json"


def entrada(id_: str, fuente: str, serie: dict) -> dict:
    tramo = serie["outsample"]
    largo = len(tramo["r"])
    paso = pd.Timedelta(serie["paso"])
    origen = pd.Timestamp(serie["origen"])
    ultima = origen + (tramo["desde"] + largo - 1) * paso if largo else None
    fila = {
        "id": id_, "fuente": fuente, "origen": serie["origen"], "paso": serie["paso"],
        "largo": largo, "ultima_barra": ultima.isoformat() if ultima is not None else None,
    }
    if "corte" in tramo:
        fila["corte"] = (origen + tramo["corte"] * paso).isoformat()
    return fila


def indice_series(destino: Path) -> list[dict]:
    """Recorre `series/` y `series-broker/` del export. El id sale del nombre del
    archivo (deshaciendo la codificación de URL de decisions/0124), porque la
    serie no lo lleva dentro."""
    destino = Path(destino)
    filas = []
    for fuente, carpeta in CARPETAS.items():
        d = destino / carpeta
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            serie = json.loads(f.read_text("utf-8"))
            filas.append(entrada(unquote(f.stem), fuente, serie))
    return filas


def escribir_indice(destino: Path) -> Path:
    destino = Path(destino)
    salida = destino / NOMBRE
    salida.write_text(json.dumps(indice_series(destino), ensure_ascii=False, separators=(",", ":")),
                      encoding="utf-8")
    return salida
