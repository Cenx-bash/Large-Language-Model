package io.github.jllm.gui.components;

import io.github.jllm.gui.theme.JLLMTheme;

import javax.swing.*;
import javax.swing.text.*;
import java.awt.*;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;

/**
 * Scrolling console output pane for training logs, inference output,
 * and system messages.
 *
 * Supports coloured log levels (INFO, WARN, ERROR, ACCENT) and
 * auto-scrolls to the bottom unless the user has scrolled up.
 */
public class ConsolePane extends JPanel {

    private static final DateTimeFormatter TIME_FMT =
        DateTimeFormatter.ofPattern("HH:mm:ss");

    private final JTextPane     textPane;
    private final StyledDocument doc;
    private final JScrollPane   scroll;

    // Styles
    private final Style INFO_STYLE;
    private final Style WARN_STYLE;
    private final Style ERROR_STYLE;
    private final Style ACCENT_STYLE;
    private final Style DIM_STYLE;
    private final Style HEADER_STYLE;

    public ConsolePane() {
        setLayout(new BorderLayout());
        setOpaque(false);

        textPane = new JTextPane();
        textPane.setEditable(false);
        textPane.setBackground(JLLMTheme.BG_DEEP);
        textPane.setForeground(JLLMTheme.TEXT_CODE);
        textPane.setFont(JLLMTheme.FONT_MONO_SM);
        textPane.setBorder(BorderFactory.createEmptyBorder(10, 12, 10, 12));
        textPane.setCaretColor(JLLMTheme.ACCENT);

        doc = textPane.getStyledDocument();

        // Define styles
        Style base = StyleContext.getDefaultStyleContext()
            .getStyle(StyleContext.DEFAULT_STYLE);
        StyleConstants.setFontFamily(base, JLLMTheme.FONT_MONO_SM.getFamily());
        StyleConstants.setFontSize(base, JLLMTheme.FONT_MONO_SM.getSize());

        INFO_STYLE = doc.addStyle("info", base);
        StyleConstants.setForeground(INFO_STYLE, JLLMTheme.TEXT_CODE);

        WARN_STYLE = doc.addStyle("warn", base);
        StyleConstants.setForeground(WARN_STYLE, JLLMTheme.AMBER);

        ERROR_STYLE = doc.addStyle("error", base);
        StyleConstants.setForeground(ERROR_STYLE, JLLMTheme.CORAL);

        ACCENT_STYLE = doc.addStyle("accent", base);
        StyleConstants.setForeground(ACCENT_STYLE, JLLMTheme.ACCENT);
        StyleConstants.setBold(ACCENT_STYLE, true);

        DIM_STYLE = doc.addStyle("dim", base);
        StyleConstants.setForeground(DIM_STYLE, JLLMTheme.TEXT_MUTED);

        HEADER_STYLE = doc.addStyle("header", base);
        StyleConstants.setForeground(HEADER_STYLE, JLLMTheme.CYAN);
        StyleConstants.setBold(HEADER_STYLE, true);

        scroll = new JScrollPane(textPane);
        scroll.setOpaque(false);
        scroll.getViewport().setOpaque(false);
        scroll.setBorder(BorderFactory.createEmptyBorder());
        scroll.getVerticalScrollBar().setUnitIncrement(16);

        add(scroll, BorderLayout.CENTER);

        // Banner
        appendAccent("JLLM Framework v0.1.0  ──  Java LLM Engine\n");
        appendDim("─".repeat(60) + "\n");
    }

    // ── Public API ────────────────────────────────────────────────────────────

    public void log(String message) {
        appendDim("[" + now() + "] ");
        append(message + "\n", INFO_STYLE);
        scrollToBottom();
    }

    public void logWarn(String message) {
        appendDim("[" + now() + "] ");
        append("⚠ " + message + "\n", WARN_STYLE);
        scrollToBottom();
    }

    public void logError(String message) {
        appendDim("[" + now() + "] ");
        append("✗ " + message + "\n", ERROR_STYLE);
        scrollToBottom();
    }

    public void logAccent(String message) {
        appendDim("[" + now() + "] ");
        appendAccent(message + "\n");
        scrollToBottom();
    }

    public void logHeader(String message) {
        append("\n── " + message + " ──\n", HEADER_STYLE);
        scrollToBottom();
    }

    /** Appends raw model output (cyan, no timestamp). */
    public void appendModelOutput(String text) {
        Style s = doc.getStyle("accent");
        append(text, INFO_STYLE);
        scrollToBottom();
    }

    public void clear() {
        SwingUtilities.invokeLater(() -> {
            try {
                doc.remove(0, doc.getLength());
                appendAccent("JLLM Framework v0.1.0  ──  Java LLM Engine\n");
                appendDim("─".repeat(60) + "\n");
            } catch (BadLocationException ignored) {}
        });
    }

    // ── Internal helpers ──────────────────────────────────────────────────────

    private void append(String text, Style style) {
        SwingUtilities.invokeLater(() -> {
            try {
                doc.insertString(doc.getLength(), text, style);
            } catch (BadLocationException ignored) {}
        });
    }

    private void appendAccent(String text) { append(text, ACCENT_STYLE); }
    private void appendDim(String text)    { append(text, DIM_STYLE); }

    private void scrollToBottom() {
        SwingUtilities.invokeLater(() -> {
            JScrollBar bar = scroll.getVerticalScrollBar();
            // Only auto-scroll if user is near bottom
            int max = bar.getMaximum();
            int val = bar.getValue() + bar.getVisibleAmount();
            if (val >= max - 60) {
                bar.setValue(max);
            }
        });
    }

    private String now() { return LocalTime.now().format(TIME_FMT); }
}
