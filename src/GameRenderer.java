import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics;

// Draws one frame of live gameplay (grid, food, lava, snake, HUD). Game over
// is its own dedicated GameOverScreen now, so this never needs to render a
// "you lost" overlay itself.
public class GameRenderer {
    private static final Color GRID_COLOR = Color.darkGray;
    private static final Color FOOD_COLOR = Color.red;
    private static final Color LAVA_COLOR = Color.orange;
    private static final Color SNAKE_HEAD_COLOR = Color.green;
    private static final Color HUD_TEXT_COLOR = Color.white;
    private static final Color SPEED_TEXT_COLOR = Color.yellow;

    private static final Font HUD_FONT = new Font("Arial", Font.PLAIN, 16);

    void draw(Graphics g, GameSession gameSession) {
        Board board = gameSession.board;
        Snake snake = gameSession.snake;
        Food food = gameSession.food;
        LavaField lava = gameSession.lava;
        int tileSize = Board.TILE_SIZE;
        int boardWidth = board.width;
        int boardHeight = board.height;

        // Draw grid
        g.setColor(GRID_COLOR);
        for (int i = 0; i < boardWidth / tileSize; i++) {
            g.drawLine(i * tileSize, 0, i * tileSize, boardHeight);
            g.drawLine(0, i * tileSize, boardWidth, i * tileSize);
        }

        // Draw food
        g.setColor(FOOD_COLOR);
        g.fillRect(food.position.x * tileSize, food.position.y * tileSize, tileSize, tileSize);

        // Draw lava cubes if active
        if (lava.active) {
            g.setColor(LAVA_COLOR);
            for (Position cube : lava.cubes) {
                g.fillRect(cube.x * tileSize, cube.y * tileSize, tileSize, tileSize);
            }
        }

        // Draw snake head
        g.setColor(SNAKE_HEAD_COLOR);
        g.fillRect(snake.head.x * tileSize, snake.head.y * tileSize, tileSize, tileSize);

        // Draw snake body
        for (int i = 0; i < snake.body.size(); i++) {
            // Gradient color for snake body
            float ratio = (float) i / snake.body.size();
            int green = (int) (255 * (1 - ratio));
            int blue = (int) (255 * ratio);
            g.setColor(new Color(0, green, blue));
            g.fillRect(snake.body.get(i).x * tileSize, snake.body.get(i).y * tileSize, tileSize, tileSize);
        }

        // Draw score
        g.setColor(HUD_TEXT_COLOR);
        g.setFont(HUD_FONT);
        g.drawString("Score: " + gameSession.score(), 10, 20);

        // Draw speed indicator if faster
        if (gameSession.speedPercent() > 0) {
            g.setColor(SPEED_TEXT_COLOR);
            g.drawString("Speed: " + gameSession.speedPercent() + "%", 10, 40);
        }
    }
}
