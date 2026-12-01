"""Comprobaciones mecánicas sobre los ports en MQL5.

POR QUÉ ESTE ARCHIVO EXISTE
    `INTR_sp500_4h_ee5d88b8.mq5` se escribió sin `OnInit` ni `OnDeinit`. MQL5
    los considera opcionales, así que **MetaEditor compiló con 0 errores**, el
    tester arrancó y "terminó con éxito" en 82 milisegundos: sin `Inicio()` la
    ventana de fechas nunca se abre, y sin `Fin()` nadie escribe el CSV.

    El resultado habría sido "0 operaciones" —indistinguible de una estrategia
    que no opera— si no hubiese estado la guarda de decisions/0103.

    El compilador no puede detectarlo y la conciliación tampoco. Un test sí.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

EXPERTS = Path(__file__).resolve().parents[2] / "mql5" / "Experts"

# No usan el arnés: no tienen que inicializarlo ni volcar nada.
EXENTOS = {"ComprobarIndicadores", "ComprobarArnesPar"}


def _ports() -> list[Path]:
    return sorted(p for p in EXPERTS.glob("*.mq5") if p.stem not in EXENTOS)


def test_hay_ports_que_revisar():
    """Si el glob deja de encontrar nada, el resto de tests pasaría en vacío."""
    assert len(_ports()) >= 20


@pytest.mark.parametrize("port", _ports(), ids=lambda p: p.stem)
class TestCicloDeVida:
    """Todo port que declara el arnés tiene que arrancarlo y cerrarlo."""

    def test_declara_oninit(self, port):
        assert re.search(r"\bint\s+OnInit\s*\(", port.read_text(encoding="utf-8")), (
            f"{port.name} no define OnInit: el arnés nunca recibe Inicio() y la "
            "ventana de fechas queda cerrada, así que no opera ninguna barra"
        )

    def test_declara_ondeinit(self, port):
        assert re.search(r"\bvoid\s+OnDeinit\s*\(", port.read_text(encoding="utf-8")), (
            f"{port.name} no define OnDeinit: nadie llama a Fin() y el CSV de "
            "operaciones no se escribe nunca"
        )

    def test_oninit_arranca_el_arnes(self, port):
        texto = port.read_text(encoding="utf-8")
        assert "arnes.Inicio(" in texto, (
            f"{port.name} define OnInit pero no llama a arnes.Inicio()"
        )

    def test_ondeinit_vuelca_el_csv(self, port):
        texto = port.read_text(encoding="utf-8")
        assert "arnes.Fin(" in texto, (
            f"{port.name} define OnDeinit pero no llama a arnes.Fin()"
        )

    def test_no_usa_indicadores_nativos(self, port):
        """iATR e iRSI usan Wilder y no coinciden con las definiciones del repo.

        Ni siquiera en el port cuyo fuente SÍ usa Wilder: `iATR` siembra con la
        media simple de los primeros n True Ranges y pandas siembra con el
        primero (decisions/0059).
        """
        texto = port.read_text(encoding="utf-8")
        # Se ignoran los comentarios, que hablan de ellos precisamente para
        # advertir de que no se usan.
        codigo = re.sub(r"//.*", "", texto)
        for nativo in ("iATR(", "iRSI("):
            assert nativo not in codigo, (
                f"{port.name} llama a {nativo[:-1]}, que usa suavizado de Wilder "
                "y no reproduce la definición del fuente"
            )
