import java.awt.*;
import java.awt.event.*;
import javax.swing.*;
import java.util.EnumMap;
import java.util.Map;

// Thin Swing wrapper around the state machine: owns the Timer and forwards
// each tick, paint, and key press to whichever Screen the current GameState
// points at. Contains no gameplay rules or menu logic of its own.
public class SnakeGame extends JPanel implements ActionListener, KeyListener {
    private static final int MENU_DELAY_MS = 100;

    Board board;
    GameSession gameSession;
    Timer gameLoop;

    GameState currentState;
    Map<GameState, Screen> screens;

    SnakeGame(int boardWidth, int boardHeight) {
        board = new Board(boardWidth, boardHeight);
        setPreferredSize(new Dimension(board.width, board.height));
        setBackground(Color.black);

        // add key listener for controls
        addKeyListener(this);
        setFocusable(true);

        gameSession = new GameSession(board);
        GameRenderer renderer = new GameRenderer();

        screens = new EnumMap<>(GameState.class);
        screens.put(GameState.MAIN_MENU, new MainMenuScreen(gameSession, board));
        screens.put(GameState.PLAYING, new PlayingScreen(gameSession, renderer));
        screens.put(GameState.PAUSED, new PausedScreen(gameSession));
        screens.put(GameState.GAME_OVER, new GameOverScreen(gameSession));
        screens.put(GameState.PROFILE, new PlaceholderScreen("PROFIL", "Bientôt disponible", board));
        screens.put(GameState.STATISTICS, new PlaceholderScreen("STATISTIQUES", "Bientôt disponible", board));

        currentState = GameState.MAIN_MENU;

        gameLoop = new Timer(MENU_DELAY_MS, this);
        gameLoop.start();
    }

    private Screen activeScreen() {
        return screens.get(currentState);
    }

    // PLAYING ticks at the game's own speed curve; every other screen ticks
    // at a fixed, animation-friendly rate.
    private void switchTo(GameState next) {
        currentState = next;
        gameLoop.setDelay(currentState == GameState.PLAYING ? gameSession.delay() : MENU_DELAY_MS);
    }

    public void paintComponent(Graphics g) {
        super.paintComponent(g);
        activeScreen().render(g, board);
    }

    @Override
    public void actionPerformed(ActionEvent e) {
        GameState next = activeScreen().tick();
        if (currentState == GameState.PLAYING) {
            gameLoop.setDelay(gameSession.delay());
        }
        if (next != null) {
            switchTo(next);
        }
        repaint();
    }

    @Override
    public void keyPressed(KeyEvent e) {
        GameState next = activeScreen().handleKeyPress(e.getKeyCode());
        if (next != null) {
            switchTo(next);
        }
    }

    // Required KeyListener methods
    @Override
    public void keyTyped(KeyEvent e) {}

    @Override
    public void keyReleased(KeyEvent e) {}
}
