using ArchiAI.ML;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace ArchiAI.Views
{
    // Anomaly removal and PCA on a model page, shown as two separate sections one under the other. On the
    // supervised pages both are fitted on the training rows only; on Clustering (AllRows = true) on all rows.
    public sealed class TrainPrepPanel : StackPanel
    {
        private static readonly Brush Ink = new SolidColorBrush(Color.FromRgb(0x17, 0x2B, 0x45));
        private static readonly Brush Muted = new SolidColorBrush(Color.FromRgb(0x64, 0x74, 0x8B));
        private static readonly Brush Field = new SolidColorBrush(Color.FromRgb(0xF1, 0xF5, 0xF9));
        private static readonly Brush Edge = new SolidColorBrush(Color.FromRgb(0xE2, 0xE7, 0xEF));

        public CheckBox AnomalyCheck { get; }
        public TextBox ThresholdBox { get; }
        public ComboBox PcaCombo { get; }
        public TextBox PcaValueBox { get; }
        private readonly Grid thresholdRow, pcaValueRow;
        private readonly TextBlock pcaValueLabel, anomalyNote, pcaNote;
        private readonly StackPanel anomalySection, pcaSection;
        private readonly TextBlock powerNote;
        private bool _allRows;
        private Dictionary<string, SkewTransformKind> _power = new(StringComparer.OrdinalIgnoreCase);

        public TrainPrepPanel()
        {
            Margin = new Thickness(0, 0, 0, 10);

            // Power transforms chosen on Prepare data → Skewness check (shown only when there are some).
            powerNote = new TextBlock { Foreground = Ink, FontSize = 12, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 10), Visibility = Visibility.Collapsed };
            Children.Add(powerNote);

            // Section 1: anomaly removal
            anomalySection = new StackPanel { Margin = new Thickness(0, 0, 0, 12) };
            anomalySection.Children.Add(Heading("Anomaly removal"));
            AnomalyCheck = new CheckBox { Content = "Remove anomalies (Gaussian, Mahalanobis)", Foreground = Ink, FontSize = 13, Margin = new Thickness(0, 0, 0, 6) };
            anomalySection.Children.Add(AnomalyCheck);
            ThresholdBox = Box("0.001");
            thresholdRow = Row(new TextBlock { Text = "Threshold", Foreground = Ink, FontSize = 13, VerticalAlignment = VerticalAlignment.Center }, ThresholdBox);
            anomalySection.Children.Add(thresholdRow);
            anomalyNote = new TextBlock { Foreground = Muted, FontSize = 11, TextWrapping = TextWrapping.Wrap };
            anomalySection.Children.Add(anomalyNote);
            Children.Add(anomalySection);

            // Section 2: PCA
            pcaSection = new StackPanel();
            pcaSection.Children.Add(Heading("PCA"));

            PcaCombo = new ComboBox { Background = Field, Foreground = Ink, FontSize = 13, Padding = new Thickness(8, 5, 8, 5) };
            foreach (string s in new[] { "Off", "Keep a share of the variance", "Fixed number of components" }) PcaCombo.Items.Add(new ComboBoxItem { Content = s });
            PcaCombo.SelectedIndex = 0;
            pcaSection.Children.Add(Row(new TextBlock { Text = "Mode", Foreground = Ink, FontSize = 13, VerticalAlignment = VerticalAlignment.Center }, PcaCombo));
            PcaValueBox = Box("0.95");
            pcaValueLabel = new TextBlock { Text = "Variance (0-1)", Foreground = Ink, FontSize = 13, VerticalAlignment = VerticalAlignment.Center };
            pcaValueRow = Row(pcaValueLabel, PcaValueBox);
            pcaSection.Children.Add(pcaValueRow);
            pcaNote = new TextBlock { Foreground = Muted, FontSize = 11, TextWrapping = TextWrapping.Wrap };
            pcaSection.Children.Add(pcaNote);
            Children.Add(pcaSection);

            AnomalyCheck.Checked += (_, __) => Refresh();
            AnomalyCheck.Unchecked += (_, __) => Refresh();
            PcaCombo.SelectionChanged += (_, __) =>
            {
                // Sensible value when switching mode: 0.95 of the variance, or 2 components.
                if (PcaCombo.SelectedIndex == 1 && !(double.TryParse(PcaValueBox.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double v) && v > 0 && v <= 1)) PcaValueBox.Text = "0.95";
                if (PcaCombo.SelectedIndex == 2 && !(int.TryParse(PcaValueBox.Text, out int k) && k >= 1)) PcaValueBox.Text = "2";
                Refresh();
            };
            Refresh();
        }

        // Clustering: no test rows, so the steps are fitted on all rows.
        public bool AllRows { get => _allRows; set { _allRows = value; Refresh(); PowerColumns = _power; } }

        // Clustering offers PCA only: removing rows would change the row numbers the results refer to.
        public bool ShowAnomalies
        {
            get => anomalySection.Visibility == Visibility.Visible;
            set { anomalySection.Visibility = value ? Visibility.Visible : Visibility.Collapsed; if (!value) AnomalyCheck.IsChecked = false; Refresh(); }
        }

        public void Set(bool removeAnomalies, PcaChoice pca, double pcaValue = 0.95, double threshold = 0.001)
        {
            AnomalyCheck.IsChecked = removeAnomalies;
            ThresholdBox.Text = threshold.ToString(CultureInfo.InvariantCulture);
            PcaCombo.SelectedIndex = (int)pca;
            PcaValueBox.Text = pcaValue.ToString(CultureInfo.InvariantCulture);
            Refresh();
        }

        private void Refresh()
        {
            thresholdRow.Visibility = AnomalyCheck.IsChecked == true && ShowAnomalies ? Visibility.Visible : Visibility.Collapsed;
            pcaValueRow.Visibility = PcaCombo.SelectedIndex > 0 ? Visibility.Visible : Visibility.Collapsed;
            pcaValueLabel.Text = PcaCombo.SelectedIndex == 2 ? "Components" : "Variance (0-1)";
            anomalyNote.Text = "Looks for unusual rows among the training rows only (each training fold under K-fold) and leaves them out of training. Validation and test rows are never removed.";
            pcaNote.Text = _allRows
                ? "Clustering has no test rows, so PCA is fitted on all rows. It standardizes the columns itself."
                : "Learns its components from the training rows only (after anomaly removal) and projects the validation, test and new rows with them unchanged. In Predict you still enter the original features.";
        }

        // Box-Cox / Yeo-Johnson columns from Prepare data; fitted with each training split of this page.
        public Dictionary<string, SkewTransformKind> PowerColumns
        {
            get => _power;
            set
            {
                _power = new Dictionary<string, SkewTransformKind>(value ?? new Dictionary<string, SkewTransformKind>(), StringComparer.OrdinalIgnoreCase);
                powerNote.Visibility = _power.Count == 0 ? Visibility.Collapsed : Visibility.Visible;
                powerNote.Text = "Power transforms (from Prepare data → Skewness check): " +
                    string.Join(", ", _power.OrderBy(p => p.Key).Select(p => (p.Value == SkewTransformKind.BoxCox ? "Box-Cox " : "Yeo-Johnson ") + p.Key)) +
                    (_allRows ? ". λ is fitted on all rows (clustering has no test rows)."
                              : ". λ is fitted on the training rows only (each training fold under K-fold) and applied unchanged to validation, test and new rows. The target is never power-transformed.");
            }
        }

        public bool TryRead(out TrainPrepOptions options, out string error)
        {
            options = new TrainPrepOptions { PowerColumns = new Dictionary<string, SkewTransformKind>(_power, StringComparer.OrdinalIgnoreCase) }; error = null;
            if (AnomalyCheck.IsChecked == true && ShowAnomalies)
            {
                if (!double.TryParse(ThresholdBox.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double t) || !(t > 0))
                { error = "Anomaly threshold: type a density greater than 0, e.g. 0.001."; return false; }
                options.RemoveAnomalies = true; options.AnomalyThreshold = t;
            }
            options.Pca = PcaCombo.SelectedIndex < 0 ? PcaChoice.Off : (PcaChoice)PcaCombo.SelectedIndex;
            if (options.Pca == PcaChoice.VarianceThreshold)
            {
                if (!double.TryParse(PcaValueBox.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double v) || !(v > 0) || v > 1)
                { error = "PCA variance: type a share between 0 and 1, e.g. 0.95."; return false; }
                options.PcaValue = v;
            }
            else if (options.Pca == PcaChoice.FixedComponents)
            {
                if (!int.TryParse(PcaValueBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int k) || k < 1)
                { error = "PCA components: type a whole number of 1 or more."; return false; }
                options.PcaValue = k;
            }
            return true;
        }

        private static TextBlock Heading(string text) => new TextBlock
        {
            Text = text, Foreground = Ink, FontSize = 13, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 4)
        };

        private static TextBox Box(string text) => new TextBox
        {
            Text = text, FontSize = 13, Background = Field, Foreground = Ink, Padding = new Thickness(8, 5, 8, 5), BorderBrush = Edge
        };

        private static Grid Row(TextBlock label, FrameworkElement input)
        {
            var g = new Grid { Margin = new Thickness(0, 0, 0, 6) };
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(110) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            g.Children.Add(label);
            Grid.SetColumn(input, 1);
            g.Children.Add(input);
            return g;
        }
    }
}
