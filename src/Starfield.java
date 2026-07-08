import java.awt.Color;
import java.awt.Graphics;
import java.util.Random;

// A fixed field of small dots used as a decorative backdrop for non-gameplay
// screens (menu, placeholders, ...). Positions are generated once from a
// fixed seed so the stars stay put — no re-randomizing/flicker frame to frame.
public class Starfield {
    private static final int STAR_COUNT = 80;
    private static final int STAR_SIZE = 2;
    private static final Color STAR_COLOR = new Color(200, 200, 220);
    private static final long FIXED_SEED = 42;

    private final int[] starX;
    private final int[] starY;

    Starfield(int width, int height) {
        Random random = new Random(FIXED_SEED);
        starX = new int[STAR_COUNT];
        starY = new int[STAR_COUNT];
        for (int i = 0; i < STAR_COUNT; i++) {
            starX[i] = random.nextInt(width);
            starY[i] = random.nextInt(height);
        }
    }

    void render(Graphics g) {
        g.setColor(STAR_COLOR);
        for (int i = 0; i < STAR_COUNT; i++) {
            g.fillRect(starX[i], starY[i], STAR_SIZE, STAR_SIZE);
        }
    }
}
