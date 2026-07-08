import java.util.ArrayList;
import java.util.Random;

public class Food {
    Position position;

    void place(Board board, Random random, Position snakeHead, ArrayList<Position> snakeBody, ArrayList<Position> lavaCubes) {
        ArrayList<Position> occupied = new ArrayList<>();
        occupied.add(snakeHead);
        occupied.addAll(snakeBody);
        occupied.addAll(lavaCubes);
        position = SpawnPlacer.randomFreePosition(board, random, occupied);
    }
}
