import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.event.KeyEvent;

// Shown after the snake dies. Keeps the original taunt message on its own
// distinct background, plus the final score. SPACE starts a fresh game
// straight away; ESCAPE backs out to the main menu instead.
public class GameOverScreen implements Screen {
    private static final Color BACKGROUND_COLOR = new Color(40, 0, 0);
    private static final Color TAUNT_COLOR = Color.red;
    private static final Color TEXT_COLOR = Color.white;
    private static final Font TAUNT_FONT = new Font("Arial", Font.BOLD, 40);
    private static final Font TEXT_FONT = new Font("Arial", Font.PLAIN, 20);
    private static final String TAUNT_LINE_1 = "SIR TMOT ";
    private static final String TAUNT_LINE_2 = "LOSERRRRRR";

    private final GameSession gameSession;

    GameOverScreen(GameSession gameSession) {
        this.gameSession = gameSession;
    }

    @Override
    public GameState tick() {
        return null; // static until the player acts
    }

    @Override
    public void render(Graphics g, Board board) {
        g.setColor(BACKGROUND_COLOR);
        g.fillRect(0, 0, board.width, board.height);

        g.setFont(TAUNT_FONT);
        g.setColor(TAUNT_COLOR);
        FontMetrics tauntMetrics = g.getFontMetrics();
        int centerY = board.height / 2;
        g.drawString(TAUNT_LINE_1, (board.width - tauntMetrics.stringWidth(TAUNT_LINE_1)) / 2, centerY - 10);
        g.drawString(TAUNT_LINE_2, (board.width - tauntMetrics.stringWidth(TAUNT_LINE_2)) / 2, centerY + 40);

        g.setFont(TEXT_FONT);
        g.setColor(TEXT_COLOR);
        FontMetrics textMetrics = g.getFontMetrics();
        String score = "Final score: " + gameSession.score();
        g.drawString(score, (board.width - textMetrics.stringWidth(score)) / 2, centerY + 80);

        String instructions = "SPACE: play again   ESC: main menu";
        g.drawString(instructions, (board.width - textMetrics.stringWidth(instructions)) / 2, centerY + 110);
    }

    @Override
    public GameState handleKeyPress(int keyCode) {
        if (keyCode == KeyEvent.VK_SPACE) {
            gameSession.reset();
            return GameState.PLAYING;
        }
        if (keyCode == KeyEvent.VK_ESCAPE) {
            return GameState.MAIN_MENU;
        }
        return null;
    }
}
