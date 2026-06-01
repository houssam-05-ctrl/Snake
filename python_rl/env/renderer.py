"""
Pygame-based renderer for LavaEscapeEnv.

Only imported when render_mode='human' or 'rgb_array'.
Pygame is optional — the env works headlessly without it.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

CELL_COLORS = {
    0: (30,  30,  30),    # EMPTY  — dark grey
    1: (80,  80,  80),    # WALL   — grey
    2: (255, 100,   0),   # LAVA   — orange
    3: (220,  50,  50),   # FOOD   — red
    4: (50,  255, 100),   # EXIT   — bright green
    5: (0,   200,  80),   # SNAKE  — green
    6: (180,  80,  20),   # COOLED — dark orange
}
BG_COLOR    = (10, 10, 10)
GRID_COLOR  = (40, 40, 40)


class GridRenderer:
    """Renders the grid to a pygame window or rgb_array."""

    def __init__(self, rows: int, cols: int, tile: int = 30) -> None:
        import pygame
        self._pygame = pygame
        self.rows    = rows
        self.cols    = cols
        self.tile    = tile
        self.W_px    = cols * tile
        self.H_px    = rows * tile

        pygame.init()
        self.screen  = pygame.display.set_mode((self.W_px, self.H_px))
        pygame.display.set_caption("Lava Escape RL")
        self.clock   = pygame.time.Clock()

    def render(
        self,
        grid: np.ndarray,
        snake_head: Tuple[int, int],
        exit_pos: Tuple[int, int],
    ) -> Optional[np.ndarray]:
        pygame = self._pygame
        self.screen.fill(BG_COLOR)

        # Draw grid cells
        for r in range(self.rows):
            for c in range(self.cols):
                cell  = int(grid[r, c])
                color = CELL_COLORS.get(cell, BG_COLOR)
                rect  = (c * self.tile, r * self.tile, self.tile - 1, self.tile - 1)
                pygame.draw.rect(self.screen, color, rect)

        # Highlight snake head
        hr, hc = snake_head
        rect = (hc * self.tile, hr * self.tile, self.tile - 1, self.tile - 1)
        pygame.draw.rect(self.screen, (150, 255, 150), rect)

        # Grid lines
        for r in range(self.rows + 1):
            pygame.draw.line(self.screen, GRID_COLOR,
                             (0, r * self.tile), (self.W_px, r * self.tile))
        for c in range(self.cols + 1):
            pygame.draw.line(self.screen, GRID_COLOR,
                             (c * self.tile, 0), (c * self.tile, self.H_px))

        pygame.display.flip()
        self.clock.tick(10)

        # Return RGB array for 'rgb_array' mode
        surface_array = pygame.surfarray.array3d(self.screen)
        return np.transpose(surface_array, (1, 0, 2))

    def close(self) -> None:
        self._pygame.quit()
