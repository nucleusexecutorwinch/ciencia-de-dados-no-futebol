"""Leitura do openfootball (no repositório) e da StatsBomb (baixada na hora)."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from datetime import date

from .models import Partida

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_DADOS = os.path.join(RAIZ, "data")
PASTA_CACHE = os.path.join(RAIZ, ".cache", "statsbomb")

TEMPORADAS_PREMIER = [
    "2015-16", "2016-17", "2017-18", "2018-19", "2019-20",
    "2020-21", "2021-22", "2022-23", "2023-24", "2024-25",
]

STATSBOMB = "https://raw.githubusercontent.com/hudl/open-data/master/data"
COPA_2022 = (43, 106)  # competition_id, season_id no competitions.json


def _placar(jogo: dict):
    """openfootball usa dois formatos: {"ft": [2, 1]} e [2, 1]."""
    s = jogo.get("score")
    if isinstance(s, dict):
        s = s.get("ft")
    if not s or len(s) != 2:
        return None
    return int(s[0]), int(s[1])


def nome_time(nome: str) -> str:
    """Tira o sufixo FC/AFC: o openfootball escreve "Chelsea" em umas
    temporadas e "Chelsea FC" em outras, e o Elo trataria como dois times."""
    return re.sub(r"\s+A?FC$", "", nome.strip())


def ler_openfootball(caminho: str, temporada: str = "") -> list:
    with open(caminho, encoding="utf-8") as f:
        bruto = json.load(f)
    partidas = []
    for j in bruto["matches"]:
        placar = _placar(j)
        if placar is None:
            continue
        partidas.append(Partida(
            data=date.fromisoformat(j["date"]),
            mandante=nome_time(j["team1"]), visitante=nome_time(j["team2"]),
            gols_m=placar[0], gols_v=placar[1], temporada=temporada,
        ))
    partidas.sort(key=lambda p: p.data)
    return partidas


def premier_league(temporadas=None) -> list:
    """Partidas da Premier League, em ordem de data, com a temporada marcada."""
    saida = []
    for t in temporadas or TEMPORADAS_PREMIER:
        saida += ler_openfootball(os.path.join(PASTA_DADOS, f"en.1-{t}.json"), t)
    return saida


def brasileirao_2025() -> list:
    return ler_openfootball(os.path.join(PASTA_DADOS, "br.1-2025.json"), "2025")


# --------------------------------------------------------------------------
# StatsBomb Open Data: nada disso vai para o repositório
# --------------------------------------------------------------------------

def _baixar(caminho: str, cache: str = PASTA_CACHE):
    destino = os.path.join(cache, caminho.replace("/", "-"))
    if not os.path.exists(destino):
        os.makedirs(cache, exist_ok=True)
        with urllib.request.urlopen(f"{STATSBOMB}/{caminho}", timeout=120) as r:
            conteudo = r.read()
        with open(destino, "wb") as f:
            f.write(conteudo)
    with open(destino, encoding="utf-8") as f:
        return json.load(f)


def chutes_do_evento(eventos: list) -> list:
    """Separa os chutes de uma partida, sem disputa de pênaltis (período 5)."""
    chutes = []
    for e in eventos:
        if e["type"]["name"] != "Shot" or e.get("period", 0) >= 5:
            continue
        s = e["shot"]
        chutes.append({
            "x": e["location"][0],
            "y": e["location"][1],
            "cabeca": s["body_part"]["name"] == "Head",
            "tipo": s["type"]["name"],
            "gol": 1 if s["outcome"]["name"] == "Goal" else 0,
            "xg_statsbomb": s.get("statsbomb_xg", 0.0),
            "time": e["team"]["name"],
        })
    return chutes


def chutes_copa_2022(cache: str = PASTA_CACHE, progresso=None) -> list:
    """Baixa (uma vez) os 64 jogos da Copa 2022 e devolve os chutes.

    Cada chute leva a fase do jogo, para separar treino (fase de grupos)
    de teste (mata-mata). São cerca de 190 MB na primeira execução,
    guardados em .cache/, que o .gitignore deixa fora do repositório.
    """
    comp, temp = COPA_2022
    jogos = _baixar(f"matches/{comp}/{temp}.json", cache)
    jogos.sort(key=lambda m: (m["match_date"], m["match_id"]))
    chutes = []
    for i, m in enumerate(jogos, 1):
        if progresso:
            progresso(i, len(jogos))
        for c in chutes_do_evento(_baixar(f"events/{m['match_id']}.json", cache)):
            c["fase"] = m["competition_stage"]["name"]
            c["jogo"] = m["match_id"]
            chutes.append(c)
    return chutes
