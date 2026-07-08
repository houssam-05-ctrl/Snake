import java.awt.Color;
import java.awt.Graphics;
import java.util.Arrays;

// The very first screen the player sees: a starry, dark backdrop with a
// thin decorative border, a pulsing ASCII-art "SNAKE" logo, and a Menu of
// choices navigated with the arrow keys. Starting a game always resets the
// shared GameSession so every run begins from a clean slate.
public class MainMenuScreen implements Screen {
    private static final Color BACKGROUND_COLOR = new Color(10, 10, 30);
    private static final Color BORDER_COLOR = new Color(0, 120, 60);
    private static final int BORDER_INSET = 14;

    private static final String ITEM_PLAY = "Jouer";
    private static final String ITEM_PROFILE = "Profil";
    private static final String ITEM_STATS = "Statistiques";
    private static final String ITEM_QUIT = "Quitter";

    private final GameSession gameSession;
    private final Starfield starfield;
    private final AsciiLogo logo = new AsciiLogo();
    private final Menu menu = new Menu(Arrays.asList(ITEM_PLAY, ITEM_PROFILE, ITEM_STATS, ITEM_QUIT));

    MainMenuScreen(GameSession gameSession, Board board) {
        this.gameSession = gameSession;
        this.starfield = new Starfield(board.width, board.height);
    }

    @Override
    public GameState tick() {
        logo.tick();
        menu.tick();
        return null; // the menu never transitions on its own
    }

    @Override
    public void render(Graphics g, Board board) {
        g.setColor(BACKGROUND_COLOR);
        g.fillRect(0, 0, board.width, board.height);
        starfield.render(g);

        g.setColor(BORDER_COLOR);
        g.drawRect(BORDER_INSET, BORDER_INSET, board.width - 2 * BORDER_INSET, board.height - 2 * BORDER_INSET);
        g.drawRect(BORDER_INSET + 4, BORDER_INSET + 4, board.width - 2 * (BORDER_INSET + 4), board.height - 2 * (BORDER_INSET + 4));

        int logoBottom = logo.render(g, board.width / 2, board.height / 4);
        menu.render(g, board.width / 2, logoBottom + 60, 40);
    }

    @Override
    public GameState handleKeyPress(int keyCode) {
        boolean activated = menu.handleKeyPress(keyCode);
        if (!activated) {
            return null;
        }

        switch (menu.selectedItem()) {
            case ITEM_PLAY:
                gameSession.reset();
                return GameState.PLAYING;
            case ITEM_PROFILE:
                return GameState.PROFILE;
            case ITEM_STATS:
                return GameState.STATISTICS;
            case ITEM_QUIT:
                System.exit(0);
                return null;
            default:
                return null;
        }
    }
}
