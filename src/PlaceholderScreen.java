import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.event.KeyEvent;

// Generic "not built yet" screen for menu destinations (Profil,
// Statistiques, ...) that don't have a real feature behind them yet.
// Reuses the same dark/starfield atmosphere as the main menu so it doesn't
// feel like a dead end. ESCAPE always returns to the main menu.
public class PlaceholderScreen implements Screen {
    private static final Color BACKGROUND_COLOR = new Color(10, 10, 30);
    private static final Color TITLE_COLOR = Color.green;
    private static final Color TEXT_COLOR = Color.white;
    private static final Font TITLE_FONT = new Font("Arial", Font.BOLD, 36);
    private static final Font TEXT_FONT = new Font("Arial", Font.PLAIN, 18);

    private final String title;
    private final String message;
    private final Starfield starfield;

    PlaceholderScreen(String title, String message, Board board) {
        this.title = title;
        this.message = message;
        this.starfield = new Starfield(board.width, board.height);
    }

    @Override
    public GameState tick() {
        return null; // nothing to animate
    }

    @Override
    public void render(Graphics g, Board board) {
        g.setColor(BACKGROUND_COLOR);
        g.fillRect(0, 0, board.width, board.height);
        starfield.render(g);

        g.setFont(TITLE_FONT);
        g.setColor(TITLE_COLOR);
        FontMetrics titleMetrics = g.getFontMetrics();
        int centerY = board.height / 2;
        g.drawString(title, (board.width - titleMetrics.stringWidth(title)) / 2, centerY - 20);

        g.setFont(TEXT_FONT);
        g.setColor(TEXT_COLOR);
        FontMetrics textMetrics = g.getFontMetrics();
        g.drawString(message, (board.width - textMetrics.stringWidth(message)) / 2, centerY + 20);

        String back = "ESC: retour au menu";
        g.drawString(back, (board.width - textMetrics.stringWidth(back)) / 2, centerY + 50);
    }

    @Override
    public GameState handleKeyPress(int keyCode) {
        if (keyCode == KeyEvent.VK_ESCAPE) {
            return GameState.MAIN_MENU;
        }
        return null;
    }
}
