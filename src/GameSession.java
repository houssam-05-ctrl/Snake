import java.util.Random;

// Holds the live data for one round of play (snake, food, lava, score, speed)
// and the pure rule logic that advances it one frame at a time. Deliberately
// has no AWT/Swing imports: it is driven by PlayingScreen, not the UI directly.
public class GameSession {
    static final int BASE_DELAY_MS = 100; // base speed (higher = slower)
    static final int MIN_DELAY_MS = 50;
    static final int DELAY_STEP_MS = 5;
    static final int SPEED_UP_THRESHOLD = 5;
    static final int LAVA_UNLOCK_SCORE = 15;

    final Board board;
    final Snake snake;
    final Food food;
    final LavaField lava;
    final Random random;

    boolean gameOver = false;
    int delay = BASE_DELAY_MS;

    GameSession(Board board) {
        this.board = board;
        random = new Random();
        snake = new Snake(new Position(5, 5), 1, 0);
        food = new Food();
        lava = new LavaField();
        placeFood();
    }

    void tick() {
        if (gameOver) return;

        // Add current head position to body before moving, then move head
        snake.advance();

        // Check if snake ate food
        if (collision(snake.head, food.position)) {
            snake.grow(); // don't remove tail segment
            placeFood(); // place new food

            // Increase speed when score > threshold
            if (snake.bodySize() > SPEED_UP_THRESHOLD) {
                delay = Math.max(MIN_DELAY_MS, BASE_DELAY_MS - (snake.bodySize() - SPEED_UP_THRESHOLD) * DELAY_STEP_MS);
            }

            // Generate lava when score > threshold
            if (snake.bodySize() > LAVA_UNLOCK_SCORE && !lava.active) {
                lava.generate(board, random, snake.head, snake.body, food.position);
            }
        } else {
            // Remove tail segment if no food was eaten
            snake.removeTail();
        }

        // Check for wall collisions (wrap around)
        board.wrap(snake.head);

        // Check for self-collision
        if (snake.selfCollision()) {
            gameOver = true;
        }

        // Check for lava collision
        if (lava.active) {
            for (Position cube : lava.cubes) {
                if (collision(snake.head, cube)) {
                    gameOver = true;
                    break;
                }
            }
        }
    }

    void reset() {
        snake.reset(new Position(5, 5), 1, 0);
        lava.reset();
        placeFood();
        gameOver = false;
        delay = BASE_DELAY_MS;
    }

    private void placeFood() {
        food.place(board, random, snake.head, snake.body, lava.cubes);
    }

    private boolean collision(Position a, Position b) {
        return a.x == b.x && a.y == b.y;
    }

    boolean isGameOver() {
        return gameOver;
    }

    int score() {
        return snake.bodySize();
    }

    int delay() {
        return delay;
    }

    int speedPercent() {
        return BASE_DELAY_MS - delay;
    }
}
