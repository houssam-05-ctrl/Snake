import java.util.Collection;
import java.util.Random;

public class SpawnPlacer {
    static Position randomFreePosition(Board board, Random random, Collection<Position> occupied) {
        while (true) {
            int x = random.nextInt(board.columns());
            int y = random.nextInt(board.rows());
            Position candidate = new Position(x, y);
            if (!occupied.contains(candidate)) {
                return candidate;
            }
        }
    }
}
