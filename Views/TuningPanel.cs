using ArchiAI.ML;
using LiveChartsCore.SkiaSharpView.WPF;
using System;
using System.Data;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;

namespace ArchiAI.Views
{
    // "Tune hyperparameters automatically" block shared by Linear, Advanced regression and Classification:
    //   checkbox, "Choose best by", the grid that will be tried, and (while running) a progress bar + Cancel.
    // The search itself runs in the page code; this control only holds the options and the progress.
    public sealed class TuningOptions : StackPanel
    {
        private static readonly Brush Ink = new SolidColorBrush(Color.FromRgb(0x17, 0x2B, 0x45));
        private static readonly Brush Muted = new SolidColorBrush(Color.FromRgb(0x64, 0x74, 0x8B));
        private static readonly Brush Field = new SolidColorBrush(Color.FromRgb(0xF1, 0xF5, 0xF9));
        private static readonly Brush Warn = new SolidColorBrush(Color.FromRgb(0xC6, 0x28, 0x28));
        private static readonly Brush Navy = new SolidColorBrush(Color.FromRgb(0x22, 0x34, 0x5A));

        public CheckBox EnableBox { get; }
        public ComboBox CriterionCombo { get; }
        private readonly StackPanel options, running;
        private readonly TextBlock gridText, warning, status;
        private readonly ProgressBar bar;
        private readonly Button cancelButton;
        private CancellationTokenSource cts;
        private ValidationSplitPanel split;

        public TuningOptions()
        {
            Margin = new Thickness(0, 0, 0, 8);
            EnableBox = new CheckBox
            {
                Content = "Tune hyperparameters automatically", Foreground = Ink, FontSize = 13, Margin = new Thickness(0, 2, 0, 6),
                ToolTip = "Try a small grid of settings, score each on validation rows only (the test set is not used),\nthen write the best settings into the boxes, train that model and score it once on the test set."
            };
            Children.Add(EnableBox);

            options = new StackPanel { Margin = new Thickness(14, 0, 0, 6), Visibility = Visibility.Collapsed };
            options.Children.Add(new TextBlock { Text = "Choose best by", Foreground = Ink, FontSize = 13 });
            CriterionCombo = new ComboBox { Background = Field, Foreground = Ink, FontSize = 13, Padding = new Thickness(8, 5, 8, 5), Margin = new Thickness(0, 3, 0, 6) };
            options.Children.Add(CriterionCombo);
            gridText = new TextBlock { Foreground = Ink, FontSize = 11, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 4) };
            options.Children.Add(gridText);
            options.Children.Add(new TextBlock
            {
                Foreground = Muted, FontSize = 11, TextWrapping = TextWrapping.Wrap,
                Text = "Each combination is scored with the Validation method above (Holdout or K-fold). The test set is used once, for the best combination."
            });
            warning = new TextBlock { Foreground = Warn, FontSize = 11, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 0), Visibility = Visibility.Collapsed,
                Text = "Validation is None: choose Holdout % or K-fold to tune." };
            options.Children.Add(warning);
            Children.Add(options);

            running = new StackPanel { Visibility = Visibility.Collapsed, Margin = new Thickness(0, 4, 0, 6) };
            var row = new Grid();
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            bar = new ProgressBar { Height = 6, Minimum = 0, Maximum = 100, Background = Field, Foreground = Navy, VerticalAlignment = VerticalAlignment.Center };
            cancelButton = new Button { Content = "Cancel", Margin = new Thickness(8, 0, 0, 0), Padding = new Thickness(10, 3, 10, 3), FontSize = 12, Cursor = System.Windows.Input.Cursors.Hand };
            Grid.SetColumn(cancelButton, 1);
            row.Children.Add(bar); row.Children.Add(cancelButton);
            running.Children.Add(row);
            status = new TextBlock { Foreground = Muted, FontSize = 11, Margin = new Thickness(0, 2, 0, 0) };
            running.Children.Add(status);
            Children.Add(running);

            EnableBox.Checked += (_, __) => Refresh();
            EnableBox.Unchecked += (_, __) => Refresh();
            cancelButton.Click += (_, __) => { cts?.Cancel(); status.Text = "Cancelling after the current fit…"; cancelButton.IsEnabled = false; };
        }

        public bool IsOn => EnableBox.IsChecked == true;
        public bool UseB => CriterionCombo.SelectedIndex == 1;
        public bool IsRunning => cts != null;

        public void SetCriteria(string a, string b)
        {
            int keep = Math.Max(0, CriterionCombo.SelectedIndex);
            CriterionCombo.Items.Clear();
            CriterionCombo.Items.Add(new ComboBoxItem { Content = a });
            CriterionCombo.Items.Add(new ComboBoxItem { Content = b });
            CriterionCombo.SelectedIndex = keep;
        }

        public void SetGrid(string text) => gridText.Text = text;

        // Shows a red hint while the page's Validation is None.
        public void Bind(ValidationSplitPanel panel)
        {
            split = panel;
            if (panel != null) panel.MethodCombo.SelectionChanged += (_, __) => Refresh();
            Refresh();
        }

        private void Refresh()
        {
            options.Visibility = IsOn ? Visibility.Visible : Visibility.Collapsed;
            warning.Visibility = IsOn && split != null && split.Method == ValidationMethod.None ? Visibility.Visible : Visibility.Collapsed;
        }

        public CancellationToken Begin()
        {
            cts?.Cancel();
            cts = new CancellationTokenSource();
            bar.Value = 0; status.Text = "Tuning… 0%";
            cancelButton.IsEnabled = true;
            running.Visibility = Visibility.Visible;
            EnableBox.IsEnabled = false;
            return cts.Token;
        }

        public void Report(int percent)
        {
            bar.Value = Math.Max(0, Math.Min(100, percent));
            if (cancelButton.IsEnabled) status.Text = $"Tuning… {percent}%";
        }

        public void End()
        {
            cts?.Dispose(); cts = null;
            running.Visibility = Visibility.Collapsed;
            EnableBox.IsEnabled = true;
        }

        // Stops a running search (page reset, new data).
        public void CancelRun() => cts?.Cancel();
    }

    // Result card: train vs validation score per combination (two charts) and the comparison table.
    public sealed class TuningCard : Border
    {
        public const string BestMark = "★ Best";
        public TextBlock Caption { get; }
        public TextBlock TitleA { get; }
        public TextBlock TitleB { get; }
        public TextBlock SubtitleA { get; }
        public const string DefaultSubtitleA = "Train vs validation per combination (# in the table) · brick marker: chosen";
        public CartesianChart ChartA { get; private set; }
        public CartesianChart ChartB { get; private set; }

        // A LiveCharts chart first laid out while this card was collapsed can stay blank when the card is shown.
        // Call after the card is made visible: both charts are replaced by new controls, which always draw.
        public void FreshCharts()
        {
            ChartA = Replace(ChartA);
            ChartB = Replace(ChartB);
        }

        private static CartesianChart Replace(CartesianChart old)
        {
            if (old?.Parent is not Panel parent) return old;
            int index = parent.Children.IndexOf(old);
            parent.Children.RemoveAt(index);
            var chart = new CartesianChart { Height = old.Height, Margin = old.Margin, MaxWidth = old.MaxWidth };
            parent.Children.Insert(index, chart);
            return chart;
        }
        public DataGrid Grid { get; }
        public TuneResult Result { get; set; }

        public TuningCard()
        {
            var ink = new SolidColorBrush(Color.FromRgb(0x17, 0x2B, 0x45));
            var muted = new SolidColorBrush(Color.FromRgb(0x64, 0x74, 0x8B));
            Visibility = Visibility.Collapsed;
            Background = Brushes.White; CornerRadius = new CornerRadius(10);
            Padding = new Thickness(16); Margin = new Thickness(4, 0, 4, 10);
            var panel = new StackPanel(); Child = panel;
            panel.Children.Add(new TextBlock { Text = "Hyperparameter tuning", Foreground = ink, FontSize = 16, FontWeight = FontWeights.SemiBold });
            Caption = new TextBlock { Foreground = muted, FontSize = 12, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 6, 0, 12) };
            panel.Children.Add(Caption);

            TextBlock firstSub = null;
            var charts = new System.Windows.Controls.Grid();
            charts.ColumnDefinitions.Add(new ColumnDefinition());
            charts.ColumnDefinitions.Add(new ColumnDefinition());
            StackPanel Col(int c, out TextBlock title, out CartesianChart chart, string sub)
            {
                var sp = new StackPanel { Margin = c == 0 ? new Thickness(0, 0, 8, 0) : new Thickness(8, 0, 0, 0) };
                title = new TextBlock { Foreground = ink, FontSize = 14, FontWeight = FontWeights.SemiBold };
                sp.Children.Add(title);
                var subText = new TextBlock { Text = sub, Foreground = muted, FontSize = 11, Margin = new Thickness(0, 4, 0, 8), TextWrapping = TextWrapping.Wrap };
                sp.Children.Add(subText);
                if (c == 0) firstSub = subText;
                chart = new CartesianChart { Height = 240 };
                sp.Children.Add(chart);
                System.Windows.Controls.Grid.SetColumn(sp, c);
                return sp;
            }
            charts.Children.Add(Col(0, out var ta, out var ca, DefaultSubtitleA));
            charts.Children.Add(Col(1, out var tb, out var cb, "A wide train–validation gap means overfitting"));
            TitleA = ta; TitleB = tb; ChartA = ca; ChartB = cb; SubtitleA = firstSub;
            panel.Children.Add(charts);

            Grid = new DataGrid
            {
                Background = Brushes.White, Foreground = ink, Margin = new Thickness(0, 12, 0, 0),
                RowBackground = Brushes.White, AlternatingRowBackground = new SolidColorBrush(Color.FromRgb(0xF1, 0xF5, 0xF9)),
                GridLinesVisibility = DataGridGridLinesVisibility.Horizontal, HorizontalGridLinesBrush = new SolidColorBrush(Color.FromRgb(0xE2, 0xE7, 0xEF)),
                BorderThickness = new Thickness(0), IsReadOnly = true, AutoGenerateColumns = true, CanUserSortColumns = false,
                HeadersVisibility = DataGridHeadersVisibility.Column, CanUserAddRows = false, FontSize = 12, MinRowHeight = 26, MaxHeight = 420
            };
            var header = new Style(typeof(DataGridColumnHeader));
            header.Setters.Add(new Setter(Control.BackgroundProperty, new SolidColorBrush(Color.FromRgb(0xE2, 0xE7, 0xEF))));
            header.Setters.Add(new Setter(Control.ForegroundProperty, new SolidColorBrush(Color.FromRgb(0x22, 0x34, 0x5A))));
            header.Setters.Add(new Setter(Control.PaddingProperty, new Thickness(8, 4, 8, 4)));
            header.Setters.Add(new Setter(Control.FontWeightProperty, FontWeights.Bold));
            Grid.ColumnHeaderStyle = header;
            DataGridColumnPaths.UseExactColumnNames(Grid);
            Grid.LoadingRow += (_, e) =>
            {
                bool best = e.Row.Item is DataRowView row && row.Row.Table.Columns.Contains("Result") && (row["Result"] as string) == BestMark;
                e.Row.FontWeight = best ? FontWeights.Bold : FontWeights.Normal;
                e.Row.Background = best ? new SolidColorBrush(Color.FromRgb(0xF6, 0xE7, 0xE2)) : null;
            };
            panel.Children.Add(Grid);
        }
    }
}
