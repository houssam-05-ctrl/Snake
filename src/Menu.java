import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.event.KeyEvent;
import java.util.List;

// Reusable vertical menu: holds a list of item labels, tracks which one is
// selected, and moves that selection with the arrow keys. Any Screen can
// create one of these to get consistent navigation and look (highlighted
// selection, blinking ">" cursor) without repeating the layout code.
public class Menu {
    private static final Color ITEM_COLOR = Color.white;
    private static final Color SELECTED_COLOR = Color.green;
    private static final Font ITEM_FONT = new Font("Monospaced", Font.PLAIN, 22);
    private static final Font SELECTED_FONT = new Font("Monospaced", Font.BOLD, 22);
    private static final String CURSOR = "> ";

    // How many tick()s the ">" cursor stays visible before hiding, and vice versa.
    private static final int BLINK_INTERVAL_TICKS = 6;

    private final List<String> items;
    private int selectedIndex = 0;
    private int blinkTick = 0;

    Menu(List<String> items) {
        this.items = items;
    }

    int selectedIndex() {
        return selectedIndex;
    }

    String selectedItem() {
        return items.get(selectedIndex);
    }

    // Advances the cursor-blink animation; call this once per screen tick.
    void tick() {
        blinkTick++;
    }

    // Moves the selection on UP/DOWN (wrapping past either end).
    // Returns true if ENTER was pressed, meaning the caller should act on
    // whatever selectedItem() currently is.
    boolean handleKeyPress(int keyCode) {
        if (keyCode == KeyEvent.VK_UP) {
            selectedIndex = (selectedIndex - 1 + items.size()) % items.size();
        } else if (keyCode == KeyEvent.VK_DOWN) {
            selectedIndex = (selectedIndex + 1) % items.size();
        }
        return keyCode == KeyEvent.VK_ENTER;
    }

    // Draws the items centered on centerX, stacked downward from startY.
    void render(Graphics g, int centerX, int startY, int lineHeight) {
        boolean showCursor = (blinkTick / BLINK_INTERVAL_TICKS) % 2 == 0;

        for (int i = 0; i < items.size(); i++) {
            boolean selected = i == selectedIndex;
            String label = (selected && showCursor ? CURSOR : "  ") + items.get(i);

            g.setFont(selected ? SELECTED_FONT : ITEM_FONT);
            g.setColor(selected ? SELECTED_COLOR : ITEM_COLOR);
            FontMetrics metrics = g.getFontMetrics();
            g.drawString(label, centerX - metrics.stringWidth(label) / 2, startY + i * lineHeight);
        }
    }
}
