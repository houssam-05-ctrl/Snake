import java.util.ArrayList;

public class Snake {
    Position head;
    ArrayList<Position> body;
    int velocityX;
    int velocityY;

    Snake(Position start, int initialVelocityX, int initialVelocityY) {
        head = start;
        body = new ArrayList<>();
        velocityX = initialVelocityX;
        velocityY = initialVelocityY;
    }

    void advance() {
        // Add current head position to body before moving
        body.add(new Position(head.x, head.y));

        // Move head
        head.x += velocityX;
        head.y += velocityY;
    }

    void grow() {
        // head was already pushed onto body in advance(); leaving the tail in place grows the snake
    }

    void removeTail() {
        if (body.size() > 0) {
            body.remove(0);
        }
    }

    int bodySize() {
        return body.size();
    }

    boolean selfCollision() {
        for (Position segment : body) {
            if (segment.x == head.x && segment.y == head.y) {
                return true;
            }
        }
        return false;
    }

    void setDirection(int dx, int dy) {
        // Prevent 180-degree turns
        if (dx == -velocityX && dy == -velocityY) {
            return;
        }
        velocityX = dx;
        velocityY = dy;
    }

    void reset(Position start, int initialVelocityX, int initialVelocityY) {
        head = start;
        body.clear();
        velocityX = initialVelocityX;
        velocityY = initialVelocityY;
    }
}
