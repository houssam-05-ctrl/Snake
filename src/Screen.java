import java.awt.Graphics;

// Common contract for every screen (main menu, playing, paused, game over).
// The main loop talks only to this interface, so each screen is free to own
// its own background, message, and colors without SnakeGame knowing which
// concrete screen is currently active.
public interface Screen {

    // Advances this screen's own logic/animation by one frame.
    // Returns the GameState to transition to, or null to stay on this screen.
    GameState tick();

    // Draws this screen's background, message, and any relevant HUD.
    void render(Graphics g, Board board);

    // Reacts to a key press.
    // Returns the GameState to transition to, or null to stay on this screen.
    GameState handleKeyPress(int keyCode);
}
