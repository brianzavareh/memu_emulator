"""
Crowns game automation package.

- detect: reads the board (position, grid size, regions) from a screenshot
- solver: constraint solver for the puzzle
- automation: reads, solves and taps the crowns in BlueStacks
"""

from .solver import solve_crowns_puzzle
from .detect import read_board

__all__ = ['solve_crowns_puzzle', 'read_board']
