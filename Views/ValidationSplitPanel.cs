using ArchiAI.ML;
using System;
using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace ArchiAI.Views
{
    public enum ValidationMethod { None = 0, Holdout = 1, KFold = 2 }

    // One data-split block shared by every training panel:
    //   Test %                       held out first, scored once at the end
    //   Validation: None / Holdout % / K-fold
    //     Holdout -> Validation % box (a fixed validation split)
    //     K-fold  -> Folds (k) box (folds over the train rows; no separate validation split)
    // Train % is whatever is left and is shown as text, so the shares can never disagree.
    public sealed class ValidationSplitPanel : StackPanel
    {
        private static readonly Brush Ink = new SolidColorBrush(Color.FromRgb(0x17, 0x2B, 0x45));
        private static readonly Brush Muted = new SolidColorBrush(Color.FromRgb(0x64, 0x74, 0x8B));
        private static readonly Brush Field = new SolidColorBrush(Color.FromRgb(0xF1, 0xF5, 0xF9));
        private static readonly Brush Edge = new SolidColorBrush(Color.FromRgb(0xE2, 0xE7, 0xEF));
        private static readonly Brush Warn = new SolidColorBrush(Color.FromRgb(0xC6, 0x28, 0x28));

        public TextBox TestBox { get; }
        public ComboBox MethodCombo { get; }
        public TextBox ValidationBox { get; }
        public TextBox FoldsBox { get; }
        private readonly Grid validationRow, foldsRow;
        private readonly TextBlock summary;

        public ValidationSplitPanel()
        {
            Margin = new Thickness(0, 0, 0, 10);
            Children.Add(new TextBlock { Text = "Data split", Foreground = Ink, FontSize = 13, FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 0, 0, 4) });

            TestBox = Box("20", "Share of rows held out first and scored once at the end. 0 = no test set.");
            Children.Add(Row("Test %", TestBox));

            MethodCombo = new ComboBox
            {
                Background = Field, Foreground = Ink, FontSize = 13, Padding = new Thickness(8, 5, 8, 5),
                ToolTip = "How the model is validated on the non-test rows.\nNone: no validation.\nHoldout: a fixed validation split (fast; good for large data or slow models).\nK-fold: k folds over the train rows; each row is validated once (default)."
            };
            foreach (string s in new[] { "None", "Holdout %", "K-fold" }) MethodCombo.Items.Add(new ComboBoxItem { Content = s });
            MethodCombo.SelectedIndex = (int)ValidationMethod.KFold;
            Children.Add(Row("Validation", MethodCombo));

            ValidationBox = Box("20", "Share of all rows used as a fixed validation set (taken from the non-test rows).");
            validationRow = Row("Validation %", ValidationBox);
            Children.Add(validationRow);

            FoldsBox = Box("5", "Number of folds (2 to 20). The train rows are split into k parts; each part is validated once by a model trained on the others.");
            foldsRow = Row("Folds (k)", FoldsBox);
            Children.Add(foldsRow);

            summary = new TextBlock { Foreground = Muted, FontSize = 11, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 0) };
            Children.Add(summary);

            MethodCombo.SelectionChanged += (_, __) => Refresh();
            foreach (var b in new[] { TestBox, ValidationBox, FoldsBox }) b.TextChanged += (_, __) => Refresh();
            Refresh();
        }

        public ValidationMethod Method
        {
            get => MethodCombo.SelectedIndex < 0 ? ValidationMethod.KFold : (ValidationMethod)MethodCombo.SelectedIndex;
            set => MethodCombo.SelectedIndex = (int)value;
        }

        public bool UseKFold => Method == ValidationMethod.KFold;

        // Convenience for code and tests: set every box in one call.
        public void Set(ValidationMethod method, double testPercent, double validationPercent = 20, int folds = 5)
        {
            TestBox.Text = testPercent.ToString(CultureInfo.InvariantCulture);
            ValidationBox.Text = validationPercent.ToString(CultureInfo.InvariantCulture);
            FoldsBox.Text = folds.ToString(CultureInfo.InvariantCulture);
            Method = method;
        }

        // Reads the boxes. ratios.Validation is > 0 only for Holdout; kFold/folds describe K-fold.
        public bool TryRead(out SplitRatios ratios, out bool kFold, out int folds, out string error)
        {
            ratios = SplitRatios.Default; error = null;
            kFold = UseKFold;
            folds = ParseFolds(FoldsBox.Text);
            if (!TryPercent(TestBox.Text, out double test) || test >= 100)
            { error = "Test % must be a number from 0 up to (but not including) 100."; return false; }
            double val = 0;
            if (Method == ValidationMethod.Holdout && (!TryPercent(ValidationBox.Text, out val) || val <= 0))
            { error = "Validation % must be a number above 0 when the validation method is Holdout."; return false; }
            double train = 100 - test - val;
            if (train <= 0) { error = $"Test % ({test:0.##}) and Validation % ({val:0.##}) leave no rows to train on."; return false; }
            ratios = new SplitRatios(train / 100, val / 100, test / 100);
            return true;
        }

        private void Refresh()
        {
            validationRow.Visibility = Method == ValidationMethod.Holdout ? Visibility.Visible : Visibility.Collapsed;
            foldsRow.Visibility = Method == ValidationMethod.KFold ? Visibility.Visible : Visibility.Collapsed;
            if (TryRead(out var r, out bool kf, out int k, out string error))
            {
                string P(double v) => (v * 100).ToString("0.#", CultureInfo.CurrentCulture) + "%";
                summary.Foreground = Muted;
                summary.Text = Method switch
                {
                    ValidationMethod.Holdout => $"Train {P(r.Train)} · validation {P(r.Validation)} · test {P(r.Test)}",
                    ValidationMethod.KFold => $"Train {P(r.Train)} in {k} folds (each fold validated once) · test {P(r.Test)}",
                    _ => $"Train {P(r.Train)} · no validation · test {P(r.Test)}"
                };
            }
            else { summary.Foreground = Warn; summary.Text = error; }
        }

        private static int ParseFolds(string s) =>
            int.TryParse(s?.Trim(), out int k) && k >= 2 ? Math.Min(k, 20) : 5;

        private static bool TryPercent(string s, out double v)
        {
            s = (s ?? "").Trim().TrimEnd('%');
            if (s.Length == 0) { v = 0; return true; }
            return (double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out v) ||
                    double.TryParse(s, NumberStyles.Float, CultureInfo.CurrentCulture, out v)) && v >= 0 && double.IsFinite(v);
        }

        private static TextBox Box(string text, string tip) => new TextBox
        {
            Text = text, FontSize = 13, Background = Field, Foreground = Ink, Padding = new Thickness(8, 5, 8, 5),
            BorderBrush = Edge, ToolTip = tip
        };

        private static Grid Row(string label, FrameworkElement input)
        {
            var g = new Grid { Margin = new Thickness(0, 0, 0, 6) };
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(110) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            g.Children.Add(new TextBlock { Text = label, Foreground = Ink, FontSize = 13, VerticalAlignment = VerticalAlignment.Center });
            Grid.SetColumn(input, 1);
            g.Children.Add(input);
            return g;
        }
    }
}
