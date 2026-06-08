package io.github.jllm.gui.theme;

import javax.swing.*;
import javax.swing.border.Border;
import javax.swing.border.EmptyBorder;
import javax.swing.plaf.ColorUIResource;
import javax.swing.plaf.FontUIResource;
import java.awt.*;
import java.awt.geom.RoundRectangle2D;
import java.util.Enumeration;

/**
 * Central design system for the JLLM desktop GUI.
 *
 * Aesthetic direction: industrial terminal meets modern ML dashboard.
 * Charcoal backgrounds, phosphor-green accents, monospaced type for data,
 * geometric sans for labels. High contrast, no gradients, clean grids.
 */
public final class JLLMTheme {

    // ── Palette ───────────────────────────────────────────────────────────────
    public static final Color BG_DEEP      = new Color(0x0D0F0F);
    public static final Color BG_SURFACE   = new Color(0x141719);
    public static final Color BG_ELEVATED  = new Color(0x1C2023);
    public static final Color BG_PANEL     = new Color(0x232829);
    public static final Color BG_HOVER     = new Color(0x2A3135);

    public static final Color ACCENT       = new Color(0x39FF96);   // phosphor green
    public static final Color ACCENT_DIM   = new Color(0x1A7A47);
    public static final Color ACCENT_GLOW  = new Color(0x39FF96, true);

    public static final Color AMBER        = new Color(0xFFB830);   // warning / training
    public static final Color CORAL        = new Color(0xFF5C57);   // error / stop
    public static final Color CYAN         = new Color(0x30D5FF);   // inference / info
    public static final Color VIOLET       = new Color(0xA78BFA);   // model weights

    public static final Color TEXT_PRIMARY  = new Color(0xE8EAE8);
    public static final Color TEXT_SECONDARY= new Color(0x8A9490);
    public static final Color TEXT_MUTED    = new Color(0x4A5550);
    public static final Color TEXT_ACCENT   = ACCENT;
    public static final Color TEXT_CODE     = new Color(0xB8D4C8);

    public static final Color BORDER        = new Color(0x2C3535);
    public static final Color BORDER_ACTIVE = new Color(0x39FF96, true);

    // ── Typography ────────────────────────────────────────────────────────────
    // JetBrains Mono bundled with many JDKs; fall back to Monospaced
    public static final Font FONT_MONO_LG  = resolveFont("JetBrains Mono", Font.PLAIN, 13);
    public static final Font FONT_MONO_MD  = resolveFont("JetBrains Mono", Font.PLAIN, 12);
    public static final Font FONT_MONO_SM  = resolveFont("JetBrains Mono", Font.PLAIN, 11);
    public static final Font FONT_MONO_BOLD= resolveFont("JetBrains Mono", Font.BOLD,  12);

    public static final Font FONT_LABEL    = resolveFont("Segoe UI",       Font.PLAIN, 12);
    public static final Font FONT_LABEL_B  = resolveFont("Segoe UI",       Font.BOLD,  12);
    public static final Font FONT_TITLE    = resolveFont("Segoe UI",       Font.BOLD,  14);
    public static final Font FONT_HEADING  = resolveFont("Segoe UI",       Font.BOLD,  11);

    // ── Geometry ──────────────────────────────────────────────────────────────
    public static final int RADIUS        = 6;
    public static final int RADIUS_LG     = 10;
    public static final int GAP_SM        = 6;
    public static final int GAP_MD        = 12;
    public static final int GAP_LG        = 20;
    public static final int SIDEBAR_W     = 220;

    // ── Borders ───────────────────────────────────────────────────────────────
    public static final Border BORDER_PANEL     = BorderFactory.createLineBorder(BORDER, 1);
    public static final Border BORDER_ACCENT    = BorderFactory.createLineBorder(ACCENT_DIM, 1);
    public static final Border PAD_SM           = new EmptyBorder(6, 10, 6, 10);
    public static final Border PAD_MD           = new EmptyBorder(12, 16, 12, 16);
    public static final Border PAD_LG           = new EmptyBorder(20, 24, 20, 24);

    private JLLMTheme() {}

    // ── Global L&F application ────────────────────────────────────────────────

    public static void apply() {
        try {
            UIManager.setLookAndFeel(UIManager.getCrossPlatformLookAndFeelClassName());
        } catch (Exception ignored) {}

        UIDefaults d = UIManager.getDefaults();

        // Base colors
        d.put("Panel.background",             new ColorUIResource(BG_SURFACE));
        d.put("Frame.background",             new ColorUIResource(BG_DEEP));
        d.put("TextField.background",         new ColorUIResource(BG_ELEVATED));
        d.put("TextField.foreground",         new ColorUIResource(TEXT_PRIMARY));
        d.put("TextField.caretForeground",    new ColorUIResource(ACCENT));
        d.put("TextField.border",             BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER, 1),
            new EmptyBorder(4, 8, 4, 8)));
        d.put("TextArea.background",          new ColorUIResource(BG_ELEVATED));
        d.put("TextArea.foreground",          new ColorUIResource(TEXT_CODE));
        d.put("TextArea.caretForeground",     new ColorUIResource(ACCENT));
        d.put("TextArea.selectionBackground", new ColorUIResource(ACCENT_DIM));
        d.put("ScrollPane.background",        new ColorUIResource(BG_SURFACE));
        d.put("ScrollBar.background",         new ColorUIResource(BG_SURFACE));
        d.put("ScrollBar.thumb",              new ColorUIResource(BG_HOVER));
        d.put("ScrollBar.thumbDarkShadow",    new ColorUIResource(BG_HOVER));
        d.put("ScrollBar.thumbHighlight",     new ColorUIResource(BG_HOVER));
        d.put("ScrollBar.thumbShadow",        new ColorUIResource(BG_HOVER));
        d.put("ScrollBar.track",              new ColorUIResource(BG_ELEVATED));
        d.put("ScrollBar.width",              8);
        d.put("Label.foreground",             new ColorUIResource(TEXT_PRIMARY));
        d.put("ComboBox.background",          new ColorUIResource(BG_ELEVATED));
        d.put("ComboBox.foreground",          new ColorUIResource(TEXT_PRIMARY));
        d.put("ComboBox.selectionBackground", new ColorUIResource(ACCENT_DIM));
        d.put("ComboBox.selectionForeground", new ColorUIResource(TEXT_PRIMARY));
        d.put("ComboBox.border",              BorderFactory.createLineBorder(BORDER, 1));
        d.put("Slider.background",            new ColorUIResource(BG_ELEVATED));
        d.put("Slider.foreground",            new ColorUIResource(ACCENT));
        d.put("Slider.thumbColor",            new ColorUIResource(ACCENT));
        d.put("ProgressBar.background",       new ColorUIResource(BG_ELEVATED));
        d.put("ProgressBar.foreground",       new ColorUIResource(ACCENT));
        d.put("ProgressBar.border",           BorderFactory.createLineBorder(BORDER, 1));
        d.put("SplitPane.background",         new ColorUIResource(BG_DEEP));
        d.put("SplitPane.dividerSize",        4);
        d.put("TabbedPane.background",        new ColorUIResource(BG_SURFACE));
        d.put("TabbedPane.foreground",        new ColorUIResource(TEXT_SECONDARY));
        d.put("TabbedPane.selected",          new ColorUIResource(BG_ELEVATED));
        d.put("TabbedPane.selectedForeground",new ColorUIResource(ACCENT));
        d.put("TabbedPane.tabAreaBackground", new ColorUIResource(BG_SURFACE));
        d.put("TabbedPane.contentBorderInsets",new Insets(0,0,0,0));
        d.put("ToolTip.background",           new ColorUIResource(BG_PANEL));
        d.put("ToolTip.foreground",           new ColorUIResource(TEXT_SECONDARY));
        d.put("ToolTip.border",               BorderFactory.createLineBorder(BORDER, 1));
        d.put("List.background",              new ColorUIResource(BG_ELEVATED));
        d.put("List.foreground",              new ColorUIResource(TEXT_PRIMARY));
        d.put("List.selectionBackground",     new ColorUIResource(ACCENT_DIM));
        d.put("List.selectionForeground",     new ColorUIResource(TEXT_PRIMARY));

        // Global font override
        FontUIResource monoFont = new FontUIResource(FONT_MONO_MD);
        FontUIResource uiFont   = new FontUIResource(FONT_LABEL);
        Enumeration<Object> keys = d.keys();
        while (keys.hasMoreElements()) {
            Object key = keys.nextElement();
            if (key.toString().endsWith(".font")) {
                Object val = d.get(key);
                if (val instanceof FontUIResource) {
                    d.put(key, uiFont);
                }
            }
        }
        d.put("TextArea.font", monoFont);
        d.put("TextField.font", monoFont);
    }

    // ── Helper: create styled button ──────────────────────────────────────────

    public static JButton accentButton(String text) {
        JButton btn = new JButton(text) {
            @Override protected void paintComponent(Graphics g) {
                Graphics2D g2 = (Graphics2D) g.create();
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                if (getModel().isPressed()) {
                    g2.setColor(ACCENT_DIM);
                } else if (getModel().isRollover()) {
                    g2.setColor(ACCENT.darker());
                } else {
                    g2.setColor(new Color(0x1A2E25));
                }
                g2.fill(new RoundRectangle2D.Float(0, 0, getWidth(), getHeight(), RADIUS, RADIUS));
                g2.setColor(getModel().isRollover() ? ACCENT : ACCENT_DIM);
                g2.setStroke(new BasicStroke(1.2f));
                g2.draw(new RoundRectangle2D.Float(0.6f, 0.6f, getWidth()-1.2f, getHeight()-1.2f, RADIUS, RADIUS));
                g2.setColor(getModel().isRollover() ? ACCENT : TEXT_ACCENT);
                g2.setFont(getFont());
                FontMetrics fm = g2.getFontMetrics();
                int tx = (getWidth() - fm.stringWidth(getText())) / 2;
                int ty = (getHeight() + fm.getAscent() - fm.getDescent()) / 2;
                g2.drawString(getText(), tx, ty);
                g2.dispose();
            }
        };
        btn.setFont(FONT_LABEL_B);
        btn.setForeground(TEXT_ACCENT);
        btn.setContentAreaFilled(false);
        btn.setBorderPainted(false);
        btn.setFocusPainted(false);
        btn.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        btn.setPreferredSize(new Dimension(120, 32));
        return btn;
    }

    public static JButton ghostButton(String text) {
        JButton btn = new JButton(text) {
            @Override protected void paintComponent(Graphics g) {
                Graphics2D g2 = (Graphics2D) g.create();
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                if (getModel().isRollover()) {
                    g2.setColor(BG_HOVER);
                    g2.fill(new RoundRectangle2D.Float(0, 0, getWidth(), getHeight(), RADIUS, RADIUS));
                }
                g2.setColor(getModel().isRollover() ? TEXT_PRIMARY : TEXT_SECONDARY);
                g2.setFont(getFont());
                FontMetrics fm = g2.getFontMetrics();
                int tx = (getWidth() - fm.stringWidth(getText())) / 2;
                int ty = (getHeight() + fm.getAscent() - fm.getDescent()) / 2;
                g2.drawString(getText(), tx, ty);
                g2.dispose();
            }
        };
        btn.setFont(FONT_LABEL);
        btn.setContentAreaFilled(false);
        btn.setBorderPainted(false);
        btn.setFocusPainted(false);
        btn.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        btn.setPreferredSize(new Dimension(100, 28));
        return btn;
    }

    public static JLabel sectionLabel(String text) {
        JLabel lbl = new JLabel(text.toUpperCase());
        lbl.setFont(FONT_HEADING);
        lbl.setForeground(TEXT_MUTED);
        lbl.setBorder(new EmptyBorder(0, 0, 4, 0));
        return lbl;
    }

    public static JLabel statLabel(String value, Color color) {
        JLabel lbl = new JLabel(value);
        lbl.setFont(FONT_MONO_LG);
        lbl.setForeground(color);
        return lbl;
    }

    // ── Font resolution ───────────────────────────────────────────────────────

    private static Font resolveFont(String preferred, int style, int size) {
        GraphicsEnvironment ge = GraphicsEnvironment.getLocalGraphicsEnvironment();
        for (String f : ge.getAvailableFontFamilyNames()) {
            if (f.equalsIgnoreCase(preferred)) {
                return new Font(preferred, style, size);
            }
        }
        // fallbacks
        String fallback = preferred.contains("Mono") || preferred.contains("JetBrains")
            ? Font.MONOSPACED : Font.SANS_SERIF;
        return new Font(fallback, style, size);
    }
}
