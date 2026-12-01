"""Registro de progreso del experimento.

POR QUÉ HACE FALTA
    Una sesión tarda decenas de minutos y el experimento completo, semanas. Sin
    traza no se puede saber si algo avanza, dónde se atascó, ni por qué una
    idea se cayó — y menos aún en una corrida desatendida.

    Los conteos finales de `SessionResult` dicen *qué* pasó; el registro dice
    *cuándo* y *cuánto tardó*, que es lo que hace falta para diagnosticar.

A DÓNDE VA
    A consola y, si se indica, a un archivo por sesión. El archivo es el que
    sirve durante una corrida larga: queda junto al resto de artefactos del
    experimento y se puede revisar después.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

FORMATO = "%(asctime)s  %(levelname)-7s  %(name)-22s  %(message)s"
FECHA = "%H:%M:%S"


def setup_logging(
    level: int = logging.INFO,
    log_file: str | Path | None = None,
) -> None:
    """Configura el registro. Idempotente: llamarlo dos veces no duplica salida."""
    root = logging.getLogger("team_agent")
    root.setLevel(level)
    root.handlers.clear()
    root.propagate = False

    formato = logging.Formatter(FORMATO, datefmt=FECHA)

    consola = logging.StreamHandler(sys.stdout)
    consola.setFormatter(formato)
    root.addHandler(consola)

    if log_file:
        ruta = Path(log_file)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        archivo = logging.FileHandler(ruta, encoding="utf-8")
        archivo.setFormatter(formato)
        root.addHandler(archivo)

    # Las librerías de terceros son ruidosas en DEBUG y no aportan nada aquí.
    for ruidosa in ("httpx", "httpcore", "openai", "anthropic", "urllib3"):
        logging.getLogger(ruidosa).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Logger bajo el espacio de nombres del proyecto."""
    return logging.getLogger(f"team_agent.{name}")
