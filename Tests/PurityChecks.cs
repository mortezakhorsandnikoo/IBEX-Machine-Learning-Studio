using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using ArchiAI;
using ArchiAI.ML;
using ArchiAI.Views;

internal static partial class Smoke
{
    // Purity: a label column removed in Preprocessing is kept aside, follows the rows through later
    // steps, and clustering is scored against it.
    private static async Task CheckClusterPurity(MainWindow window, MLView view)
    {
        // Engine: majority class per cluster, noise never matched, missing labels left out.
        var p = ClusterPurity.Compute(new[] { 0, 0, 0, 1, 1, -1, 1 }, new[] { "a", "a", "b", "b", "b", "a", "NA" }, "t");
        Assert(p.Scored == 6 && p.Matched == 4 && p.Noise == 1 && p.MissingLabels == 1 && Math.Abs(p.Purity - 4.0 / 6) < 1e-12,
            "Purity = majority rows / scored rows (noise unmatched, missing left out)");
        Assert(p.Majority[0] == "a" && p.Majority[1] == "b", "Each cluster is matched with its most common class");

        // Three separated groups; row 10 has a missing x so Remove rows shifts every later row by one.
        var inv = CultureInfo.InvariantCulture;
        var rnd = new Random(7);
        var centers = new[] { (0.0, 0.0, "setosa"), (10.0, 10.0, "versicolor"), (20.0, 0.0, "virginica") };
        var lines = new List<string>();
        for (int i = 0; i < 60; i++)
        {
            var (cx, cy, name) = centers[i % 3];
            string x = i == 10 ? "NA" : (cx + rnd.NextDouble()).ToString("R", inv);
            lines.Add($"{x},{(cy + rnd.NextDouble()).ToString("R", inv)},{name}");
        }
        string path = Path.Combine(output, "purity.csv");
        File.WriteAllText(path, "x,y,species\n" + string.Join("\n", lines));
        view.LoadDataset(path); window.ShowSection(1); await Settle(window);
        Assert(Find<StackPanel>(view, "ClustTruthParams").Visibility == Visibility.Collapsed, "Purity box is hidden until a column is removed");

        var list = Find<ListBox>(view, "LstPrepColumns");
        list.SelectedItems.Clear();
        list.SelectedItems.Add(list.Items.OfType<ListBoxItem>().First(item => (int)item.Tag == 2));
        Click(view, "RemoveColumns_Click");
        Assert(!Field<MLDataset>(view, "_dataset").AllHeaders.Contains("species"), "Removed label is no longer in the prepared data");
        Assert(Find<StackPanel>(view, "ClustTruthParams").Visibility == Visibility.Visible &&
               (Find<ComboBox>(view, "CmbClustTruth").SelectedItem as string) == "species", "Removed label is offered for purity");

        Find<ComboBox>(view, "CmbMissingMethod").SelectedIndex = (int)MissingValueMethod.RemoveRow;
        Click(view, "HandleMissing_Click");
        Assert(Field<MLDataset>(view, "_dataset").RowCount == 59, "Row with a missing value is removed");
        Click(view, "Normalize_Click");

        window.ShowSection(4); await Settle(window);
        Find<ComboBox>(view, "CmbClustAlgo").SelectedIndex = 0;
        Click(view, "ClustElbow_Click");
        var elbowReady = typeof(MLView).GetProperty("ElbowReady", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
        await Until(() => (bool)elbowReady.GetValue(view)!, "Elbow method runs on the prepared data before K-Means");
        await Until(() => Find<FrameworkElement>(view, "ClustKScoresPanel").Visibility == Visibility.Visible &&
                          Find<FrameworkElement>(view, "ClustPurityBorder").Visibility == Visibility.Visible,
            "Silhouette by k and purity by k appear under the elbow chart");
        var kScores = Field<KScore[]>(view, "_kScores");
        Assert(kScores.Where(s => !double.IsNaN(s.Silhouette)).OrderByDescending(s => s.Silhouette).First().K == 3, "Silhouette by k peaks at the three groups");
        Find<TextBox>(view, "TxtClustK").Text = "3";
        Click(view, "ClustRun_Click");
        await Until(() => Field<PurityResult>(view, "_clustPurity") != null, "K-Means reports purity against the removed label");
        var purity = Field<PurityResult>(view, "_clustPurity");
        Assert(purity.Scored == 59 && purity.Purity == 1.0, $"Kept-aside labels follow the rows through Remove rows and Normalize (purity {purity.Purity})");
        Assert(Find<TextBox>(view, "TxtClustResults").Text.Contains("Purity vs \"species\""), "Results text shows purity");
        var rowsView = (System.Data.DataView)Find<DataGrid>(view, "ClustRowsGrid").ItemsSource;
        var fileRows = rowsView.Cast<System.Data.DataRowView>().Select(v => (int)v["Row in file"]).ToList();
        Assert(Find<Border>(view, "ClustRowsBorder").Visibility == Visibility.Visible && rowsView.Count == 59 &&
               !fileRows.Contains(11) && fileRows.Contains(60), "Rows by cluster lists every clustered row with its file row number");
        Assert(rowsView.Cast<System.Data.DataRowView>().GroupBy(v => (string)v["Cluster"]).All(g => g.Select(v => (string)v["species (kept aside)"]).Distinct().Count() == 1),
            "Each cluster's rows share one kept-aside species");
        Assert(((System.Data.DataView)Find<DataGrid>(view, "ClustSummaryGrid").ItemsSource).Count == 3, "Cluster summary has one row per cluster");
        var run = MLRunHistory.Runs.Last();
        Assert(run.Task == "Clustering" && run.Clusters == 3 && run.Target == "species" && run.Purity == 1.0 &&
               Math.Abs(run.ARI - 1) < 1e-9 && Math.Abs(run.NMI - 1) < 1e-9 && run.DaviesBouldin > 0 && run.CalinskiHarabasz > 0,
            "Clustering run is recorded for Compare with internal scores and purity / ARI / NMI");

        Find<ComboBox>(view, "CmbClustTruth").SelectedIndex = 0;   // (none)
        Assert(!Find<TextBox>(view, "TxtClustResults").Text.Contains("Purity") && Field<PurityResult>(view, "_clustPurity") == null,
            "Choosing (none) hides purity");
        Find<ComboBox>(view, "CmbClustTruth").SelectedItem = "species";
        Render(window, "cluster-purity");
    }
}
