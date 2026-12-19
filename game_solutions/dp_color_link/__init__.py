"""Color Links (Daily Logic Puzzles): connect same-coloured dots so the paths fill the grid."""
from .detect import read_board
from .solver import solve_color_links

__all__ = ["read_board", "solve_color_links"]
