package io.github.jllm.gui.components;

import io.github.jllm.gui.theme.JLLMTheme;

import javax.swing.*;
import java.awt.*;
import java.awt.geom.RoundRectangle2D;

/**
 * A JPanel subclass that paints a rounded rectangle background with a
 * hairline border, matching the JLLM design system.
 *
 * Usage:
 *   StyledPanel card = new StyledPanel(JLLMTheme.BG_ELEVATED);
 *   card.setLayout(new BorderLayout());
 */
public class StyledPanel extends JPanel {

    private Color background;
    private Color borderColor;
    private int   radius;

    public StyledPanel() {
        this(JLLMTheme.BG_ELEVATED);
    }

    public StyledPanel(Color background) {
        this(background, JLLMTheme.BORDER, JLLMTheme.RADIUS_LG);
    }

    public StyledPanel(Color background, Color borderColor, int radius) {
        this.background  = background;
        this.borderColor = borderColor;
        this.radius      = radius;
        setOpaque(false);
    }

    @Override
    protected void paintComponent(Graphics g) {
        Graphics2D g2 = (Graphics2D) g.create();
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        RoundRectangle2D shape = new RoundRectangle2D.Float(
            0.5f, 0.5f, getWidth() - 1f, getHeight() - 1f, radius, radius);
        g2.setColor(background);
        g2.fill(shape);
        g2.setColor(borderColor);
        g2.setStroke(new BasicStroke(0.8f));
        g2.draw(shape);
        g2.dispose();
        super.paintComponent(g);
    }

    public void setBackground(Color bg) { this.background = bg; repaint(); }
    public void setBorderColor(Color c) { this.borderColor = c; repaint(); }

    /** Highlight border (e.g. on selection / active state). */
    public void setAccentBorder(boolean active) {
        borderColor = active ? JLLMTheme.ACCENT_DIM : JLLMTheme.BORDER;
        repaint();
    }
}
