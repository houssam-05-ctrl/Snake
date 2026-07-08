import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;

// The "SNAKE" title rendered as 5x5 block-letter ASCII art, one color per
// row and a size that gently pulses over time. Each letter is defined as
// five 5-character rows so the shapes are easy to read directly in code;
// rows are joined with a 1-space gap between letters.
public class AsciiLogo {
    private static final String[] LETTER_S = {"#####", "#    ", "#####", "    #", "#####"};
    private static final String[] LETTER_N = {"#   #", "##  #", "# # #", "#  ##", "#   #"};
    private static final String[] LETTER_A = {" ### ", "#   #", "#####", "#   #", "#   #"};
    private static final String[] LETTER_K = {"#  # ", "# #  ", "##   ", "# #  ", "#  # "};
    private static final String[] LETTER_E = {"#####", "#    ", "#### ", "#    ", "#####"};

    private static final String[] LINES = buildLines();

    private static final Color[] ROW_COLORS = {
            new Color(0, 255, 100),
            new Color(80, 255, 120),
            Color.yellow,
            new Color(255, 160, 0),
            Color.red
    };

    // Font size oscillates by +/- PULSE_AMPLITUDE around BASE_SIZE, one
    // sine-wave step of PULSE_SPEED radians per tick.
    private static final int BASE_SIZE = 26;
    private static final int PULSE_AMPLITUDE = 4;
    private static final double PULSE_SPEED = 0.08;

    private int pulseTick = 0;

    private static String[] buildLines() {
        String[] lines = new String[5];
        for (int row = 0; row < 5; row++) {
            lines[row] = LETTER_S[row] + " " + LETTER_N[row] + " " + LETTER_A[row] + " "
                    + LETTER_K[row] + " " + LETTER_E[row];
        }
        return lines;
    }

    void tick() {
        pulseTick++;
    }

    // Draws the logo centered on centerX with its top row at topY, returning
    // the y-coordinate just below the last row (handy for laying out content
    // underneath it).
    int render(Graphics g, int centerX, int topY) {
        int size = BASE_SIZE + (int) (PULSE_AMPLITUDE * Math.sin(pulseTick * PULSE_SPEED));
        g.setFont(new Font("Monospaced", Font.BOLD, size));
        FontMetrics metrics = g.getFontMetrics();
        int lineHeight = metrics.getHeight();

        int y = topY;
        for (int row = 0; row < LINES.length; row++) {
            g.setColor(ROW_COLORS[row % ROW_COLORS.length]);
            String line = LINES[row];
            g.drawString(line, centerX - metrics.stringWidth(line) / 2, y);
            y += lineHeight;
        }
        return y;
    }
}
