public class Board {
    static final int TILE_SIZE = 25;

    final int width;
    final int height;

    Board(int width, int height) {
        this.width = width;
        this.height = height;
    }

    int columns() {
        return width / TILE_SIZE;
    }

    int rows() {
        return height / TILE_SIZE;
    }

    void wrap(Position position) {
        if (position.x < 0) {
            position.x = columns() - 1;
        } else if (position.x >= columns()) {
            position.x = 0;
        }

        if (position.y < 0) {
            position.y = rows() - 1;
        } else if (position.y >= rows()) {
            position.y = 0;
        }
    }
}
