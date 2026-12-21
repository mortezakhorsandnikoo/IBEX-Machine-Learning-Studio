using System.Data;
using System.Windows.Controls;
using System.Collections.Generic;
using ArchiAI;
using ArchiAI.ML;
using ArchiAI.Views;

internal static partial class Smoke
{
    // Prepare data > Duplicate Rows: find repeats of earlier rows (all columns, text included) and remove them.
    private static async Task CheckDuplicateRows(MainWindow window, MLView view)
    {
        // Engine: values, not typed text, are compared; the first copy is kept.
        var rows = new List<string[]>
        {
            new[] { "1", "Graz", "2.5" },
            new[] { "1.0", "Graz", "2.50" },   // same values as row 1
            new[] { "1", "graz", "2.5" },      // differs only in case
            new[] { "2", "Wien", "" },
            new[] { "2", "Wien", "NA" },       // every missing marker is the same missing value
            new[] { "1", "Graz", "2.5" },      // same as row 1 again
            new[] { "3", "Linz", "4" },
        };
        var text = new[] { false, true, false };
        var found = DuplicateRows.Find(rows, text);
        Assert(found.Duplicates.SequenceEqual(new[] { 1, 4, 5 }) && found.FirstCopy.SequenceEqual(new[] { 0, 3, 0 }),
            "Duplicate rows: later copies are found and point to the first copy");
        Assert(found.Groups == 2 && found.UniqueRows == 4, "Duplicate rows: two distinct rows repeat, four rows are unique");
        var noCase = DuplicateRows.Find(rows, text, ignoreCase: true);
        Assert(noCase.Duplicates.SequenceEqual(new[] { 1, 2, 4, 5 }), "Duplicate rows: ignore case also matches 'graz'");
        var kept = DuplicateRows.RemoveDuplicates(rows, found);
        Assert(kept.Count == 4 && kept[0] == rows[0] && kept[1] == rows[2] && kept[3] == rows[6], "Duplicate rows: removal keeps first copies in order");

        // Page: find, then remove; the file on disk keeps its lines exactly, the dataset reloads.
        string path = System.IO.Path.Combine(output, "duplicates.csv");
        System.IO.File.WriteAllText(path, "x,city,y\n1,Graz,2\n2,\"Wien, Innere Stadt\",3\n1,Graz,2\n3,Linz,4\n2,\"Wien, Innere Stadt\",3\n4,Graz,5\n");
        Assert(view.LoadDataset(path), "Duplicate fixture loads");
        window.ShowSection(1); await Settle(window);
        Click(view, "FindDuplicates_Click");
        var grid = Find<DataGrid>(view, "DuplicateGrid");
        var table = ((DataView)grid.ItemsSource).Table;
        Assert(table.Rows.Count == 2 && (int)table.Rows[0]["Row in file"] == 3 && (int)table.Rows[0]["Same as row"] == 1,
            "Find Duplicates lists row 3 as a copy of row 1");
        Assert(Find<TextBlock>(view, "TxtDuplicateReport").Text.Contains("Duplicate Rows:  2"), "Duplicate report counts two rows");
        Click(view, "RemoveDuplicates_Click");
        string clean = System.IO.Path.Combine(output, "duplicates_no_duplicates.csv");
        var lines = System.IO.File.ReadAllLines(clean);
        Assert(lines.Length == 5 && lines[2] == "2,\"Wien, Innere Stadt\",3" && lines[4] == "4,Graz,5", "Remove Duplicates writes the kept lines unchanged");
        Click(view, "FindDuplicates_Click");
        Assert(Find<TextBlock>(view, "TxtDuplicateReport").Text.Contains("NO"), "No duplicates remain after removal");
    }
}
