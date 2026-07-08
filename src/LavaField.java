import java.util.ArrayList;
import java.util.Random;

public class LavaField {
    static final int MIN_CUBES = 5;
    static final int MAX_CUBES = 10;

    ArrayList<Position> cubes = new ArrayList<>();
    boolean active = false;

    void generate(Board board, Random random, Position snakeHead, ArrayList<Position> snakeBody, Position foodPosition) {
        cubes.clear();
        int lavaCount = MIN_CUBES + random.nextInt(MAX_CUBES - MIN_CUBES + 1);

        for (int i = 0; i < lavaCount; i++) {
            ArrayList<Position> occupied = new ArrayList<>();
            occupied.add(snakeHead);
            occupied.add(foodPosition);
            occupied.addAll(snakeBody);
            occupied.addAll(cubes);
            Position lava = SpawnPlacer.randomFreePosition(board, random, occupied);
            cubes.add(lava);
        }
        active = true;
    }

    void reset() {
        cubes.clear();
        active = false;
    }
}
