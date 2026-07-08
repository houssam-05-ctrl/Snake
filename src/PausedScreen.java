import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.event.KeyEvent;

// Shown when the player pauses mid-game. tick() is a no-op, so gameplay is
// fully frozen while this screen is active. Its own distinct background
// keeps it visually separate from the live PLAYING screen behind it.
public class PausedScreen implements Screen {
    private static final Color BACKGROUND_COLOR = new Color(30, 30, 30);
    private static final Color TITLE_COLOR = Color.yellow;
    private static final Color TEXT_COLOR = Color.white;
    private static final Font TITLE_FONT = new Font("Arial", Font.BOLD, 40);
    private static final Font TEXT_FONT = new Font("Arial", Font.PLAIN, 20);

    private final GameSession gameSession;

    PausedScreen(GameSession gameSession) {
        this.gameSession = gameSession;
    }

    @Override
    public GameState tick() {
        return null; // frozen: no gameplay logic advances while paused
    }

    @Override
    public void render(Graphics g, Board board) {
        g.setColor(BACKGROUND_COLOR);
        g.fillRect(0, 0, board.width, board.height);

        g.setFont(TITLE_FONT);
        g.setColor(TITLE_COLOR);
        FontMetrics titleMetrics = g.getFontMetrics();
        String title = "PAUSED";
        int centerY = board.height / 2;
        g.drawString(title, (board.width - titleMetrics.stringWidth(title)) / 2, centerY - 20);

        g.setFont(TEXT_FONT);
        g.setColor(TEXT_COLOR);
        FontMetrics textMetrics = g.getFontMetrics();
        String score = "Score: " + gameSession.score();
        g.drawString(score, (board.width - textMetrics.stringWidth(score)) / 2, centerY + 20);

        String resume = "Press P to resume";
        g.drawString(resume, (board.width - textMetrics.stringWidth(resume)) / 2, centerY + 50);
    }

    @Override
    public GameState handleKeyPress(int keyCode) {
        if (keyCode == KeyEvent.VK_P) {
            return GameState.PLAYING;
        }
        return null;
    }
}
