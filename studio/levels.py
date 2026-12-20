"""Levels tab: a game's levels as saved by its bot (game_solutions/<game>/level.py writes
levels/<n>.json at each level's start), to look at, fix and replay by hand. The game's level
module does the work: simulate(board, moves), plan(board)."""
import importlib
import json
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

router = APIRouter(prefix="/api/games/{game}/levels")


def _module(game: str):
    try:
        return importlib.import_module(f"game_solutions.{game}.level")
    except ModuleNotFoundError:
        raise HTTPException(404, f"{game} has no level files")


def _file(game: str, n: int, ext: str = "json"):
    p = _module(game).LEVELS / f"{int(n)}.{ext}"
    if not p.exists():
        raise HTTPException(404, f"Level {n} not saved yet")
    return p


@router.get("")
def levels(game: str) -> List[int]:
    try:
        d = _module(game).LEVELS
    except HTTPException:
        return []  # a game without level files
    return sorted((int(p.stem) for p in d.glob("*.json") if p.stem.isdigit()), reverse=True) if d.exists() else []


@router.get("/{n}")
def get_level(game: str, n: int):
    return json.loads(_file(game, n).read_text())


@router.put("/{n}")
def put_level(game: str, n: int, body: Dict[str, Any]):
    if not isinstance(body.get("boards"), list):
        raise HTTPException(400, "A level needs its boards")
    m = _module(game)
    body = m.tidy(body) if hasattr(m, "tidy") else body  # e.g. a box's layers from its painted picture
    (m.LEVELS / f"{int(n)}.json").write_text(json.dumps(body, indent=1))
    return body


@router.get("/{n}/image")
def level_image(game: str, n: int):
    return FileResponse(_file(game, n, "png"))


@router.get("/{n}/video")
def level_video(game: str, n: int):
    """The level's latest try on video (the bot films each try)."""
    return FileResponse(_file(game, n, "webm"), media_type="video/webm")


class Replay(BaseModel):
    board: Dict[str, Any]
    moves: List[Dict[str, Any]] = []


@router.post("/{n}/simulate")
def simulate(game: str, n: int, body: Replay):
    try:
        return _module(game).simulate(body.board, body.moves)
    except (KeyError, ValueError, TypeError, IndexError) as e:
        raise HTTPException(400, f"Board can't be read: {type(e).__name__}: {e}")


@router.post("/{n}/plan")
def plan(game: str, n: int, body: Replay):
    try:
        return _module(game).plan(body.board)
    except (KeyError, ValueError, TypeError, IndexError) as e:
        raise HTTPException(400, f"Board can't be read: {type(e).__name__}: {e}")
