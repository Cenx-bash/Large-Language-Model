import javax.swing.SwingUtilities;

public class Main {
    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            TensorGUI gui = new TensorGUI();
            gui.setVisible(true);
        });
    }
}