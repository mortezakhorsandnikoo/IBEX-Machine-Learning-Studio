using System.IO;
using System.Windows.Controls;
using ArchiAI;
using ArchiAI.Views;

internal static partial class Smoke
{
    // Removing columns or rows one after another keeps ONE working copy (<name>_edited.csv) and
    // never changes the imported file; no "_columns_columns.csv" chain or backup copies.
    private static async Task CheckSingleWorkingCopy(MainWindow window, MLView view)
    {
        string folder = Path.Combine(output, "working-copy");
        if (Directory.Exists(folder)) Directory.Delete(folder, true);
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, "wc.csv");
        string original = "a,b,c,d,y\n1,2,3,4,5\n2,3,4,,6\n3,4,5,6,7\n4,5,6,7,8\n";
        File.WriteAllText(path, original);
        view.LoadDataset(path); window.ShowSection(1); await Settle(window);

        var list = Find<ListBox>(view, "LstPrepColumns");
        foreach (var col in new[] { "a", "b", "c" })
        {
            list.SelectedItems.Clear();
            list.SelectedItems.Add(list.Items.OfType<ListBoxItem>().First(item => ((string)item.Content).Contains("] " + col + "  ")));
            Click(view, "RemoveColumns_Click");
        }
        Find<ComboBox>(view, "CmbMissingMethod").SelectedIndex = (int)ArchiAI.ML.MissingValueMethod.RemoveRow;
        Click(view, "HandleMissing_Click");

        string edited = Path.Combine(folder, "wc_edited.csv");
        var files = Directory.GetFiles(folder).Select(Path.GetFileName).OrderBy(f => f).ToArray();
        Assert(files.SequenceEqual(new[] { "wc.csv", "wc_edited.csv" }), "Three column removals and a row removal leave one working copy (" + string.Join(", ", files) + ")");
        Assert(File.ReadAllText(path) == original, "The imported file is not changed");
        var lines = File.ReadAllLines(edited);
        Assert(lines[0] == "d,y" && lines.Length == 4, "The working copy holds every change so far");
    }
}
