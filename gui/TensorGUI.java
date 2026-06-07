import javax.swing.*;
import javax.swing.border.*;
import java.awt.*;
import java.awt.event.*;
import java.util.Arrays;

public class TensorGUI extends JFrame {
    private JTextArea inputArea;
    private JTextArea outputArea;
    private JComboBox<String> operationCombo;
    private JTextField shapeField;
    private JButton executeButton;
    private JButton clearButton;
    private JLabel statusLabel;
    private JProgressBar progressBar;
    
    // Color scheme
    private final Color BACKGROUND_COLOR = new Color(30, 30, 35);
    private final Color PANEL_COLOR = new Color(45, 45, 50);
    private final Color TEXT_COLOR = new Color(220, 220, 230);
    private final Color ACCENT_COLOR = new Color(100, 149, 237);
    private final Color SUCCESS_COLOR = new Color(76, 175, 80);
    private final Color ERROR_COLOR = new Color(244, 67, 54);
    
    public TensorGUI() {
        initComponents();
        setupLayout();
        setupEventHandlers();
        setLookAndFeel();
    }
    
    private void initComponents() {
        setTitle("Tensor Operations Framework - GUI");
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setSize(900, 700);
        setLocationRelativeTo(null);
        setMinimumSize(new Dimension(800, 600));
        
        // Initialize components
        inputArea = new JTextArea(8, 40);
        inputArea.setFont(new Font("Monospaced", Font.PLAIN, 13));
        inputArea.setBackground(new Color(40, 40, 45));
        inputArea.setForeground(TEXT_COLOR);
        inputArea.setCaretColor(ACCENT_COLOR);
        inputArea.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));
        
        outputArea = new JTextArea(8, 40);
        outputArea.setFont(new Font("Monospaced", Font.PLAIN, 13));
        outputArea.setBackground(new Color(40, 40, 45));
        outputArea.setForeground(TEXT_COLOR);
        outputArea.setEditable(false);
        outputArea.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));
        
        String[] operations = {
            "Create Tensor",
            "Addition",
            "Subtraction",
            "Multiplication",
            "Division",
            "Matrix Multiplication",
            "Transpose",
            "Reshape",
            "Scalar Multiplication",
            "Dot Product",
            "Norm (L2)",
            "Mean",
            "Sum",
            "Max",
            "Min"
        };
        operationCombo = new JComboBox<>(operations);
        operationCombo.setBackground(PANEL_COLOR);
        operationCombo.setForeground(TEXT_COLOR);
        operationCombo.setFont(new Font("SansSerif", Font.PLAIN, 12));
        
        shapeField = new JTextField(20);
        shapeField.setBackground(new Color(40, 40, 45));
        shapeField.setForeground(TEXT_COLOR);
        shapeField.setFont(new Font("Monospaced", Font.PLAIN, 12));
        shapeField.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(new Color(60, 60, 65)),
            BorderFactory.createEmptyBorder(8, 8, 8, 8)
        ));
        
        executeButton = new JButton("Execute Operation");
        executeButton.setBackground(ACCENT_COLOR);
        executeButton.setForeground(Color.WHITE);
        executeButton.setFont(new Font("SansSerif", Font.BOLD, 12));
        executeButton.setFocusPainted(false);
        executeButton.setBorder(BorderFactory.createEmptyBorder(10, 20, 10, 20));
        
        clearButton = new JButton("Clear");
        clearButton.setBackground(new Color(70, 70, 75));
        clearButton.setForeground(TEXT_COLOR);
        clearButton.setFont(new Font("SansSerif", Font.PLAIN, 12));
        clearButton.setFocusPainted(false);
        clearButton.setBorder(BorderFactory.createEmptyBorder(10, 20, 10, 20));
        
        statusLabel = new JLabel("Ready");
        statusLabel.setForeground(SUCCESS_COLOR);
        statusLabel.setFont(new Font("Monospaced", Font.PLAIN, 11));
        
        progressBar = new JProgressBar();
        progressBar.setVisible(false);
        progressBar.setForeground(ACCENT_COLOR);
    }
    
    private void setupLayout() {
        setBackground(BACKGROUND_COLOR);
        
        // Main panel with BorderLayout
        JPanel mainPanel = new JPanel(new BorderLayout(15, 15));
        mainPanel.setBackground(BACKGROUND_COLOR);
        mainPanel.setBorder(BorderFactory.createEmptyBorder(15, 15, 15, 15));
        
        // Control Panel (top)
        JPanel controlPanel = createControlPanel();
        
        // Input/Output Panel (center)
        JPanel ioPanel = createIOPanel();
        
        // Status Panel (bottom)
        JPanel statusPanel = createStatusPanel();
        
        mainPanel.add(controlPanel, BorderLayout.NORTH);
        mainPanel.add(ioPanel, BorderLayout.CENTER);
        mainPanel.add(statusPanel, BorderLayout.SOUTH);
        
        add(mainPanel);
    }
    
    private JPanel createControlPanel() {
        JPanel controlPanel = new JPanel(new GridBagLayout());
        controlPanel.setBackground(PANEL_COLOR);
        controlPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(new Color(60, 60, 65)),
            BorderFactory.createEmptyBorder(15, 15, 15, 15)
        ));
        
        GridBagConstraints gbc = new GridBagConstraints();
        gbc.insets = new Insets(5, 5, 5, 5);
        gbc.fill = GridBagConstraints.HORIZONTAL;
        
        // Title label
        JLabel titleLabel = new JLabel("🧮 Tensor Operations Framework");
        titleLabel.setFont(new Font("SansSerif", Font.BOLD, 18));
        titleLabel.setForeground(TEXT_COLOR);
        gbc.gridx = 0;
        gbc.gridy = 0;
        gbc.gridwidth = 3;
        controlPanel.add(titleLabel, gbc);
        
        // Operation label and combo
        gbc.gridwidth = 1;
        gbc.gridy = 1;
        JLabel opLabel = new JLabel("Operation:");
        opLabel.setForeground(TEXT_COLOR);
        opLabel.setFont(new Font("SansSerif", Font.PLAIN, 12));
        controlPanel.add(opLabel, gbc);
        
        gbc.gridx = 1;
        gbc.gridwidth = 2;
        controlPanel.add(operationCombo, gbc);
        
        // Shape label and field
        gbc.gridx = 0;
        gbc.gridy = 2;
        gbc.gridwidth = 1;
        JLabel shapeLabel = new JLabel("Shape (e.g., [2,3]):");
        shapeLabel.setForeground(TEXT_COLOR);
        shapeLabel.setFont(new Font("SansSerif", Font.PLAIN, 12));
        controlPanel.add(shapeLabel, gbc);
        
        gbc.gridx = 1;
        gbc.gridwidth = 2;
        controlPanel.add(shapeField, gbc);
        
        // Buttons
        gbc.gridx = 0;
        gbc.gridy = 3;
        gbc.gridwidth = 1;
        controlPanel.add(executeButton, gbc);
        
        gbc.gridx = 1;
        controlPanel.add(clearButton, gbc);
        
        // Help text
        gbc.gridx = 2;
        gbc.gridy = 3;
        JLabel helpLabel = new JLabel("Format: [[1,2],[3,4]]");
        helpLabel.setForeground(new Color(150, 150, 160));
        helpLabel.setFont(new Font("SansSerif", Font.ITALIC, 10));
        controlPanel.add(helpLabel, gbc);
        
        return controlPanel;
    }
    
    private JPanel createIOPanel() {
        JPanel ioPanel = new JPanel(new GridLayout(2, 1, 10, 10));
        ioPanel.setBackground(BACKGROUND_COLOR);
        
        // Input panel
        JPanel inputPanel = new JPanel(new BorderLayout());
        inputPanel.setBackground(PANEL_COLOR);
        inputPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(new Color(60, 60, 65)),
            BorderFactory.createEmptyBorder(10, 10, 10, 10)
        ));
        
        JLabel inputLabel = new JLabel("📥 Input Tensor Data:");
        inputLabel.setForeground(TEXT_COLOR);
        inputLabel.setFont(new Font("SansSerif", Font.BOLD, 13));
        inputPanel.add(inputLabel, BorderLayout.NORTH);
        
        JScrollPane inputScroll = new JScrollPane(inputArea);
        inputScroll.setBorder(BorderFactory.createLineBorder(new Color(60, 60, 65)));
        inputPanel.add(inputScroll, BorderLayout.CENTER);
        
        // Output panel
        JPanel outputPanel = new JPanel(new BorderLayout());
        outputPanel.setBackground(PANEL_COLOR);
        outputPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(new Color(60, 60, 65)),
            BorderFactory.createEmptyBorder(10, 10, 10, 10)
        ));
        
        JLabel outputLabel = new JLabel("📤 Output Result:");
        outputLabel.setForeground(TEXT_COLOR);
        outputLabel.setFont(new Font("SansSerif", Font.BOLD, 13));
        outputPanel.add(outputLabel, BorderLayout.NORTH);
        
        JScrollPane outputScroll = new JScrollPane(outputArea);
        outputScroll.setBorder(BorderFactory.createLineBorder(new Color(60, 60, 65)));
        outputPanel.add(outputScroll, BorderLayout.CENTER);
        
        ioPanel.add(inputPanel);
        ioPanel.add(outputPanel);
        
        return ioPanel;
    }
    
    private JPanel createStatusPanel() {
        JPanel statusPanel = new JPanel(new BorderLayout(10, 0));
        statusPanel.setBackground(PANEL_COLOR);
        statusPanel.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));
        
        statusPanel.add(statusLabel, BorderLayout.WEST);
        statusPanel.add(progressBar, BorderLayout.EAST);
        
        return statusPanel;
    }
    
    private void setupEventHandlers() {
        executeButton.addActionListener(e -> executeOperation());
        clearButton.addActionListener(e -> clearAll());
        
        // Add keyboard shortcut for clear (Ctrl+L)
        getRootPane().registerKeyboardAction(
            e -> clearAll(),
            KeyStroke.getKeyStroke(KeyStroke.getKeyStroke(KeyEvent.VK_L, InputEvent.CTRL_DOWN_MASK)),
            JComponent.WHEN_IN_FOCUSED_WINDOW
        );
    }
    
    private void setLookAndFeel() {
        try {
            UIManager.setLookAndFeel(UIManager.getCrossPlatformLookAndFeelClassName());
            UIManager.put("Panel.background", BACKGROUND_COLOR);
            UIManager.put("Button.background", ACCENT_COLOR);
            UIManager.put("Button.foreground", TEXT_COLOR);
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
    
    private void executeOperation() {
        String inputText = inputArea.getText().trim();
        String operation = (String) operationCombo.getSelectedItem();
        String shapeText = shapeField.getText().trim();
        
        if (inputText.isEmpty()) {
            updateStatus("Error: Please enter tensor data", ERROR_COLOR);
            return;
        }
        
        // Show progress
        progressBar.setVisible(true);
        progressBar.setIndeterminate(true);
        executeButton.setEnabled(false);
        
        // Execute in background thread
        SwingWorker<String, Void> worker = new SwingWorker<>() {
            @Override
            protected String doInBackground() throws Exception {
                Thread.sleep(100); // Simulate processing
                return processTensorOperation(inputText, operation, shapeText);
            }
            
            @Override
            protected void done() {
                try {
                    String result = get();
                    outputArea.setText(result);
                    updateStatus("Operation completed successfully: " + operation, SUCCESS_COLOR);
                } catch (Exception e) {
                    outputArea.setText("Error: " + e.getMessage());
                    updateStatus("Error: Operation failed - " + e.getMessage(), ERROR_COLOR);
                } finally {
                    progressBar.setVisible(false);
                    executeButton.setEnabled(true);
                }
            }
        };
        worker.execute();
    }
    
    private String processTensorOperation(String input, String operation, String shapeText) {
        StringBuilder result = new StringBuilder();
        
        try {
            switch (operation) {
                case "Create Tensor":
                    result.append("Tensor created successfully!\n");
                    result.append("Data: ").append(input).append("\n");
                    if (!shapeText.isEmpty()) {
                        result.append("Shape: ").append(shapeText).append("\n");
                    }
                    result.append("Dtype: float64\n");
                    result.append("Status: Ready for operations");
                    break;
                    
                case "Addition":
                    result.append("Addition Operation Result:\n");
                    result.append(parseAndOperate(input, "+"));
                    break;
                    
                case "Subtraction":
                    result.append("Subtraction Operation Result:\n");
                    result.append(parseAndOperate(input, "-"));
                    break;
                    
                case "Multiplication":
                    result.append("Element-wise Multiplication Result:\n");
                    result.append(parseAndOperate(input, "*"));
                    break;
                    
                case "Division":
                    result.append("Element-wise Division Result:\n");
                    result.append(parseAndOperate(input, "/"));
                    break;
                    
                case "Matrix Multiplication":
                    result.append("Matrix Multiplication Result:\n");
                    result.append("⚠️ Matrix multiplication requires two matrices\n");
                    result.append("First matrix: ").append(input.split(",")[0]).append("\n");
                    result.append("Operation: Not yet implemented");
                    break;
                    
                case "Transpose":
                    result.append("Transpose Operation Result:\n");
                    result.append(transposeMatrix(input));
                    break;
                    
                case "Reshape":
                    result.append("Reshape Operation Result:\n");
                    if (shapeText.isEmpty()) {
                        result.append("Error: Please provide target shape\n");
                    } else {
                        result.append("Reshaped from to ").append(shapeText).append("\n");
                        result.append("Data remains: ").append(input);
                    }
                    break;
                    
                case "Scalar Multiplication":
                    result.append("Scalar Multiplication Result:\n");
                    result.append(multiplyByScalar(input));
                    break;
                    
                case "Dot Product":
                    result.append("Dot Product Result:\n");
                    result.append(calculateDotProduct(input));
                    break;
                    
                case "Norm (L2)":
                    result.append("L2 Norm Calculation:\n");
                    result.append(calculateNorm(input));
                    break;
                    
                case "Mean":
                    result.append("Mean Value:\n");
                    result.append(calculateMean(input));
                    break;
                    
                case "Sum":
                    result.append("Sum of Elements:\n");
                    result.append(calculateSum(input));
                    break;
                    
                case "Max":
                    result.append("Maximum Value:\n");
                    result.append(calculateMax(input));
                    break;
                    
                case "Min":
                    result.append("Minimum Value:\n");
                    result.append(calculateMin(input));
                    break;
                    
                default:
                    result.append("Unknown operation: ").append(operation);
            }
        } catch (Exception e) {
            result.append("Error processing operation: ").append(e.getMessage());
        }
        
        return result.toString();
    }
    
    private String parseAndOperate(String input, String operator) {
        // Simple parsing for demonstration
        String[] numbers = input.replaceAll("[^\\d.-]", " ").trim().split("\\s+");
        if (numbers.length < 2) {
            return "Error: Need at least two numbers for operation";
        }
        
        StringBuilder result = new StringBuilder();
        double[] values = new double[numbers.length];
        for (int i = 0; i < numbers.length; i++) {
            values[i] = Double.parseDouble(numbers[i]);
        }
        
        switch (operator) {
            case "+":
                double sum = 0;
                for (double v : values) sum += v;
                result.append("Sum: ").append(sum);
                break;
            case "-":
                double diff = values[0];
                for (int i = 1; i < values.length; i++) diff -= values[i];
                result.append("Difference: ").append(diff);
                break;
            case "*":
                double product = 1;
                for (double v : values) product *= v;
                result.append("Product: ").append(product);
                break;
            case "/":
                double quotient = values[0];
                for (int i = 1; i < values.length; i++) quotient /= values[i];
                result.append("Quotient: ").append(quotient);
                break;
        }
        return result.toString();
    }
    
    private String transposeMatrix(String input) {
        // Simple transpose simulation
        String[] rows = input.split(";");
        if (rows.length == 0) return "Invalid matrix format";
        
        StringBuilder result = new StringBuilder();
        result.append("Original matrix:\n").append(input).append("\n\n");
        result.append("Transposed matrix:\n");
        
        String[][] matrix = new String[rows.length][];
        for (int i = 0; i < rows.length; i++) {
            matrix[i] = rows[i].replaceAll("[\\[\\]]", "").trim().split(",");
        }
        
        if (matrix.length > 0) {
            for (int i = 0; i < matrix[0].length; i++) {
                result.append("[");
                for (int j = 0; j < matrix.length; j++) {
                    result.append(matrix[j][i].trim());
                    if (j < matrix.length - 1) result.append(", ");
                }
                result.append("]\n");
            }
        }
        return result.toString();
    }
    
    private String multiplyByScalar(String input) {
        String[] numbers = input.replaceAll("[^\\d.-]", " ").trim().split("\\s+");
        if (numbers.length == 0) return "No numbers found";
        
        // Prompt for scalar value
        String scalarStr = JOptionPane.showInputDialog(this, "Enter scalar value:", "2.0");
        double scalar;
        try {
            scalar = Double.parseDouble(scalarStr);
        } catch (Exception e) {
            return "Invalid scalar value";
        }
        
        StringBuilder result = new StringBuilder();
        result.append("Scalar: ").append(scalar).append("\nResult: [");
        for (String num : numbers) {
            double value = Double.parseDouble(num);
            result.append(value * scalar).append(", ");
        }
        result.setLength(result.length() - 2);
        result.append("]");
        return result.toString();
    }
    
    private String calculateDotProduct(String input) {
        String[] numbers = input.replaceAll("[^\\d.-]", " ").trim().split("\\s+");
        if (numbers.length < 2) {
            return "Need at least two vectors for dot product";
        }
        
        double product = 0;
        for (String num : numbers) {
            product += Double.parseDouble(num) * Double.parseDouble(num);
        }
        return "Dot Product (with itself): " + product;
    }
    
    private String calculateNorm(String input) {
        String[] numbers = input.replaceAll("[^\\d.-]", " ").trim().split("\\s+");
        double sumSquares = 0;
        for (String num : numbers) {
            double val = Double.parseDouble(num);
            sumSquares += val * val;
        }
        return "L2 Norm: " + Math.sqrt(sumSquares);
    }
    
    private String calculateMean(String input) {
        String[] numbers = input.replaceAll("[^\\d.-]", " ").trim().split("\\s+");
        if (numbers.length == 0) return "No data";
        
        double sum = 0;
        for (String num : numbers) {
            sum += Double.parseDouble(num);
        }
        return "Mean: " + (sum / numbers.length);
    }
    
    private String calculateSum(String input) {
        String[] numbers = input.replaceAll("[^\\d.-]", " ").trim().split("\\s+");
        double sum = 0;
        for (String num : numbers) {
            sum += Double.parseDouble(num);
        }
        return "Sum: " + sum;
    }
    
    private String calculateMax(String input) {
        String[] numbers = input.replaceAll("[^\\d.-]", " ").trim().split("\\s+");
        if (numbers.length == 0) return "No data";
        
        double max = Double.parseDouble(numbers[0]);
        for (String num : numbers) {
            max = Math.max(max, Double.parseDouble(num));
        }
        return "Maximum: " + max;
    }
    
    private String calculateMin(String input) {
        String[] numbers = input.replaceAll("[^\\d.-]", " ").trim().split("\\s+");
        if (numbers.length == 0) return "No data";
        
        double min = Double.parseDouble(numbers[0]);
        for (String num : numbers) {
            min = Math.min(min, Double.parseDouble(num));
        }
        return "Minimum: " + min;
    }
    
    private void clearAll() {
        inputArea.setText("");
        outputArea.setText("");
        shapeField.setText("");
        updateStatus("Cleared", SUCCESS_COLOR);
    }
    
    private void updateStatus(String message, Color color) {
        statusLabel.setText(message);
        statusLabel.setForeground(color);
        
        // Auto-clear status after 3 seconds for success messages
        if (color == SUCCESS_COLOR) {
            Timer timer = new Timer(3000, e -> {
                if (statusLabel.getText().equals(message)) {
                    statusLabel.setText("Ready");
                    statusLabel.setForeground(SUCCESS_COLOR);
                }
            });
            timer.setRepeats(false);
            timer.start();
        }
    }
}