import java.awt.Graphics;
import java.awt.event.KeyEvent;

// The actual gameplay screen. Ticks the shared GameSession's rules each
// frame and renders it via GameRenderer; dying hands control to GAME_OVER.
// Arrow keys steer the snake, P pauses.
public class PlayingScreen implements Screen {
    private final GameSession gameSession;
    private final GameRenderer renderer;

    PlayingScreen(GameSession gameSession, GameRenderer renderer) {
        this.gameSession = gameSession;
        this.renderer = renderer;
    }

    @Override
    public GameState tick() {
        gameSession.tick();
        return gameSession.isGameOver() ? GameState.GAME_OVER : null;
    }

    @Override
    public void render(Graphics g, Board board) {
        renderer.draw(g, gameSession);
    }

    @Override
    public GameState handleKeyPress(int keyCode) {
        if (keyCode == KeyEvent.VK_P) {
            return GameState.PAUSED;
        }
        if (keyCode == KeyEvent.VK_UP) {
            gameSession.snake.setDirection(0, -1);
        } else if (keyCode == KeyEvent.VK_DOWN) {
            gameSession.snake.setDirection(0, 1);
        } else if (keyCode == KeyEvent.VK_LEFT) {
            gameSession.snake.setDirection(-1, 0);
        } else if (keyCode == KeyEvent.VK_RIGHT) {
            gameSession.snake.setDirection(1, 0);
        }
        return null;
    }
}
